"""Core neural architectures for Zero-Shot Voice Conversion (Stage 0, 1, 2)."""

from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm


# ---------------------------------------------------------------------------
# Stage 0: Lightweight Attentive-Statistics Mel-to-Speaker Encoder
# ---------------------------------------------------------------------------

class SEBlock1d(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(16, channels // reduction)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=-1)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(w)))).unsqueeze(-1)
        return x * w


class SEResBlock1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)
        self.se = SEBlock1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return F.silu(x + h)


class MelSpeakerEncoder(nn.Module):
    """Maps standardized log-mel [B, 80, T] -> L2-normalized 512-d XTTS speaker space."""

    def __init__(self, n_mels: int = 80, hidden: int = 192, emb_dim: int = 512):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_mels, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            SEResBlock1d(hidden, kernel_size=3, dilation=1),
            SEResBlock1d(hidden, kernel_size=3, dilation=2),
            SEResBlock1d(hidden, kernel_size=3, dilation=3),
            SEResBlock1d(hidden, kernel_size=3, dilation=1),
        )
        self.att = nn.Sequential(
            nn.Conv1d(hidden, 64, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(64, hidden, kernel_size=1),
        )
        self.proj = nn.Sequential(
            nn.BatchNorm1d(hidden * 2),
            nn.Linear(hidden * 2, emb_dim),
        )

    def forward(self, mel_norm: torch.Tensor) -> torch.Tensor:
        # mel_norm: [B, 80, T]
        h = self.blocks(self.stem(mel_norm))  # [B, C, T]
        w = F.softmax(self.att(h), dim=-1)    # [B, C, T]
        mean = (h * w).sum(dim=-1)
        var = ((h - mean.unsqueeze(-1)).pow(2) * w).sum(dim=-1).clamp(min=1e-5)
        std = torch.sqrt(var)
        pooled = torch.cat([mean, std], dim=-1)  # [B, 2C]
        emb = self.proj(pooled)
        return F.normalize(emb, p=2, dim=-1)


# ---------------------------------------------------------------------------
# Stage 1 & 2: Speaker-Invariant Bottleneck + Gated ConvNeXt-AdaIN Generator
# ---------------------------------------------------------------------------

class AdaIN1d(nn.Module):
    """Adaptive Instance Normalization conditioned on speaker embedding."""

    def __init__(self, channels: int, cond_dim: int):
        super().__init__()
        self.norm = nn.InstanceNorm1d(channels, affine=False, eps=1e-5)
        self.proj = nn.Linear(cond_dim, channels * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        style = self.proj(cond).unsqueeze(-1)  # [B, 2C, 1]
        gamma, beta = style.chunk(2, dim=1)
        return (1.0 + gamma) * self.norm(x) + beta


class GatedAdaINBlock(nn.Module):
    """Depthwise-separable dilated ConvNeXt + WaveNet Gated Activation + AdaIN."""

    def __init__(self, channels: int, cond_dim: int, kernel_size: int = 7, dilation: int = 1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.dwconv = nn.Conv1d(
            channels, channels, kernel_size=kernel_size, padding=pad, dilation=dilation, groups=channels
        )
        self.adain = AdaIN1d(channels, cond_dim)
        self.pw_gate = nn.Conv1d(channels, channels * 2, kernel_size=1)
        self.pw_out = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor, spk_cond: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x)
        h = self.adain(h, spk_cond)
        a, b = self.pw_gate(h).chunk(2, dim=1)
        h = torch.tanh(a) * torch.sigmoid(b)
        h = self.pw_out(h)
        return x + h


class VCGenerator(nn.Module):
    """Zero-Shot Voice Conversion Generator with speaker-invariant content bottleneck.

    Inputs:
        content: [B, T, 768] (HuBERT Layer 9)
        speaker: [B, 512]    (XTTS L2-normalized speaker embedding)
        f0:      [B, T, 2]   (col0 = normalized log-F0, col1 = binary v/uv)
    Outputs:
        mel_norm_pred: [B, 80, T] (standardized log-mel)
        vuv_logits:    [B, 1, T]  (auxiliary voicing logits)
    """

    def __init__(
        self,
        content_dim: int = 768,
        bottleneck_dim: int = 128,
        speaker_dim: int = 512,
        hidden_dim: int = 256,
        n_mels: int = 80,
        dilations: Tuple[int, ...] = (1, 2, 4, 1, 1, 2, 4, 1),
    ):
        super().__init__()
        # Speaker-invariant content bottleneck: InstanceNorm(affine=False) removes global speaker stats
        self.content_bn = nn.Sequential(
            nn.Conv1d(content_dim, bottleneck_dim, kernel_size=1),
            nn.InstanceNorm1d(bottleneck_dim, affine=False, eps=1e-5),
            nn.GELU(),
            nn.Conv1d(bottleneck_dim, bottleneck_dim, kernel_size=3, padding=1),
            nn.InstanceNorm1d(bottleneck_dim, affine=False, eps=1e-5),
            nn.GELU(),
        )
        self.f0_enc = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.in_fuse = nn.Conv1d(bottleneck_dim + 64, hidden_dim, kernel_size=1)
        self.spk_mlp = nn.Sequential(
            nn.Linear(speaker_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [GatedAdaINBlock(hidden_dim, hidden_dim, kernel_size=7, dilation=d) for d in dilations]
        )
        self.out_adain = AdaIN1d(hidden_dim, hidden_dim)
        self.mel_head = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, n_mels, kernel_size=1),
        )
        self.vuv_head = nn.Conv1d(hidden_dim, 1, kernel_size=1)

    def forward(
        self, content: torch.Tensor, speaker: torch.Tensor, f0: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        c = self.content_bn(content.transpose(1, 2))  # [B, 128, T]
        p = self.f0_enc(f0.transpose(1, 2))           # [B, 64, T]
        h = self.in_fuse(torch.cat([c, p], dim=1))    # [B, 256, T]
        spk = self.spk_mlp(speaker)                   # [B, 256]
        for blk in self.blocks:
            h = blk(h, spk)
        h_out = self.out_adain(h, spk)
        mel_norm = self.mel_head(h_out)               # [B, 80, T]
        vuv_logits = self.vuv_head(h)                 # [B, 1, T]
        return mel_norm, vuv_logits


# ---------------------------------------------------------------------------
# Stage 1 & 2: Frequency-Aware Multi-Band 1D PatchGAN Discriminator
# ---------------------------------------------------------------------------

class SubBandDiscriminator(nn.Module):
    """Lightweight strided 1D PatchGAN operating on a specific mel frequency band."""

    def __init__(self, in_bins: int, base_ch: int = 96):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    spectral_norm(nn.Conv1d(in_bins, base_ch, kernel_size=7, stride=2, padding=3)),
                    nn.LeakyReLU(0.2, inplace=True),
                ),
                nn.Sequential(
                    spectral_norm(nn.Conv1d(base_ch, base_ch * 2, kernel_size=5, stride=2, padding=2)),
                    nn.LeakyReLU(0.2, inplace=True),
                ),
                nn.Sequential(
                    spectral_norm(nn.Conv1d(base_ch * 2, base_ch * 2, kernel_size=5, stride=2, padding=2)),
                    nn.LeakyReLU(0.2, inplace=True),
                ),
                nn.Sequential(
                    spectral_norm(nn.Conv1d(base_ch * 2, base_ch * 2, kernel_size=3, stride=1, padding=1)),
                    nn.LeakyReLU(0.2, inplace=True),
                ),
            ]
        )
        self.head = spectral_norm(nn.Conv1d(base_ch * 2, 1, kernel_size=3, stride=1, padding=1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        feats = []
        for layer in self.layers:
            x = layer(x)
            feats.append(x)
        return self.head(x), feats


class MultiBandDiscriminator(nn.Module):
    """4-head frequency-aware discriminator: Full (0-80), Low (0-24), Mid (24-56), High (56-80)."""

    def __init__(self, base_ch: int = 96):
        super().__init__()
        self.bands = [(0, 80), (0, 24), (24, 56), (56, 80)]
        self.discs = nn.ModuleList(
            [SubBandDiscriminator(hi - lo, base_ch=base_ch) for lo, hi in self.bands]
        )

    def forward(
        self, mel_norm: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[List[torch.Tensor]]]:
        all_logits = []
        all_feats = []
        for (lo, hi), disc in zip(self.bands, self.discs):
            logits, feats = disc(mel_norm[:, lo:hi, :])
            all_logits.append(logits)
            all_feats.append(feats)
        return all_logits, all_feats


if __name__ == "__main__":
    B, T = 4, 172
    mel = torch.randn(B, 80, T)
    c = torch.randn(B, T, 768)
    s = F.normalize(torch.randn(B, 512), dim=-1)
    f0 = torch.randn(B, T, 2)

    spk_enc = MelSpeakerEncoder()
    gen = VCGenerator()
    disc = MultiBandDiscriminator()

    emb = spk_enc(mel)
    mel_pred, vuv = gen(c, s, f0)
    logits, feats = disc(mel_pred)
    print(f"MelSpeakerEncoder: {sum(p.numel() for p in spk_enc.parameters())/1e6:.2f}M params -> {tuple(emb.shape)}")
    print(f"VCGenerator      : {sum(p.numel() for p in gen.parameters())/1e6:.2f}M params -> mel={tuple(mel_pred.shape)}, vuv={tuple(vuv.shape)}")
    print(f"MultiBandDisc    : {sum(p.numel() for p in disc.parameters())/1e6:.2f}M params -> {[tuple(l.shape) for l in logits]}")
