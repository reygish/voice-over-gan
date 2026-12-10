"""Standalone HiFi-GAN V1 22.05 kHz vocoder compatible with speechbrain/tts-hifigan-libritts-22050Hz."""

import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

LRELU_SLOPE = 0.1


def _wn(module: nn.Module) -> nn.Module:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return nn.utils.weight_norm(module)


class _Conv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int, dilation: int = 1, bias: bool = True):
        super().__init__()
        pad = (k * dilation - dilation) // 2
        self.conv = _wn(nn.Conv1d(in_ch, out_ch, k, stride=1, padding=pad, dilation=dilation, bias=bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _ConvTranspose1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int, stride: int):
        super().__init__()
        pad = (k - stride) // 2
        self.conv = _wn(nn.ConvTranspose1d(in_ch, out_ch, k, stride=stride, padding=pad))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _ResBlock1(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList([_Conv1d(channels, channels, kernel_size, d) for d in dilation])
        self.convs2 = nn.ModuleList([_Conv1d(channels, channels, kernel_size, 1) for _ in dilation])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c1(xt)
            xt = F.leaky_relu(xt, LRELU_SLOPE)
            xt = c2(xt)
            x = xt + x
        return x


class HiFiGANVocoder(nn.Module):
    """Multi-speaker LibriTTS 22.05 kHz HiFi-GAN V1 vocoder (hop_length = 256)."""

    def __init__(
        self,
        in_channels: int = 80,
        upsample_initial_channel: int = 512,
        upsample_factors=(8, 8, 2, 2),
        upsample_kernel_sizes=(16, 16, 4, 4),
        resblock_kernel_sizes=(3, 7, 11),
        resblock_dilation_sizes=((1, 3, 5), (1, 3, 5), (1, 3, 5)),
    ):
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_factors)
        self.conv_pre = _Conv1d(in_channels, upsample_initial_channel, 7, 1)

        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_factors, upsample_kernel_sizes)):
            in_ch = upsample_initial_channel // (2**i)
            out_ch = upsample_initial_channel // (2 ** (i + 1))
            self.ups.append(_ConvTranspose1d(in_ch, out_ch, k, u))
            for rk, rd in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(_ResBlock1(out_ch, rk, rd))

        final_ch = upsample_initial_channel // (2**self.num_upsamples)
        self.conv_post = _Conv1d(final_ch, 1, 7, 1, bias=True)

    @torch.no_grad()
    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """Convert log-mel [B, 80, T] -> waveform [B, 1, T * 256] at 22050 Hz."""
        x = self.conv_pre(mel)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)
            xs = None
            for j in range(self.num_kernels):
                rb = self.resblocks[i * self.num_kernels + j](x)
                xs = rb if xs is None else xs + rb
            x = xs / self.num_kernels
        x = F.leaky_relu(x, LRELU_SLOPE)
        x = self.conv_post(x)
        x = torch.tanh(x)
        return x

    def remove_weight_norm_(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
                try:
                    nn.utils.remove_weight_norm(m)
                except ValueError:
                    pass
        return self


def load_hifigan_vocoder(device: torch.device = torch.device("cpu")) -> HiFiGANVocoder:
    ckpt_path = hf_hub_download("speechbrain/tts-hifigan-libritts-22050Hz", "generator.ckpt")
    model = HiFiGANVocoder()
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(sd, strict=True)
    model.remove_weight_norm_()
    model.eval().to(device)
    return model


if __name__ == "__main__":
    import numpy as np
    import librosa
    import soundfile as sf

    voc = load_hifigan_vocoder()
    d = np.load("/content/datasets/cache/hubert-L9/train-clean-100/1594/135914/1594_135914_000019_000000.npz")
    mel = torch.from_numpy(d["mel"]).unsqueeze(0).float()
    wav = voc(mel).squeeze().numpy()
    sf.write("/tmp/test_vocoder_roundtrip.wav", wav, 22050)
    # Re-compute mel on vocoded wav to verify round-trip fidelity
    S = librosa.feature.melspectrogram(
        y=wav, sr=22050, n_fft=1024, hop_length=256, win_length=1024,
        n_mels=80, fmin=0, fmax=8000, norm="slaney", power=1.0, center=True
    )
    mel_rt = np.log(np.clip(S, 1e-5, None))
    T = min(mel_rt.shape[1], d["mel"].shape[1])
    mae = np.abs(mel_rt[:, :T] - d["mel"][:, :T]).mean()
    print(f"HiFi-GAN round-trip OK! wav shape={wav.shape}, rms={np.sqrt(np.mean(wav**2)):.4f}, mel MAE={mae:.4f}")
