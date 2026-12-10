"""Losses ported unchanged in behaviour from the team's train_vc.py and metrics.py."""

import math

import torch
from torch.nn.functional import l1_loss

N_MELS = 80
BANDS = ((0, 24), (24, 56), (56, 80))


def _dct_matrix(n_mels: int = N_MELS, n_coefficients: int = 14) -> torch.Tensor:
    n = torch.arange(n_mels, dtype=torch.float32)
    k = torch.arange(n_coefficients, dtype=torch.float32).unsqueeze(1)
    dct = torch.cos(math.pi / n_mels * (n + 0.5) * k)
    dct[0] *= math.sqrt(1.0 / n_mels)
    dct[1:] *= math.sqrt(2.0 / n_mels)
    return dct[1:]


_DCT = _dct_matrix()


def ralsgan_d_loss(
    real_logits: list[torch.Tensor], fake_logits: list[torch.Tensor]
) -> tuple[torch.Tensor, float]:
    """Relativistic least-squares discriminator loss over all bands, and the real-fake margin."""
    losses, margins = [], []
    for real, fake in zip(real_logits, fake_logits):
        real_mean, fake_mean = real.mean(), fake.mean()
        losses.append(
            0.5 * (real - fake_mean.detach() - 1.0).pow(2).mean()
            + 0.5 * (fake - real_mean.detach() + 1.0).pow(2).mean()
        )
        margins.append((real_mean - fake_mean).item())
    return torch.stack(losses).mean(), sum(margins) / len(margins)


def ralsgan_g_loss(real_logits: list[torch.Tensor], fake_logits: list[torch.Tensor]) -> torch.Tensor:
    losses = []
    for real, fake in zip(real_logits, fake_logits):
        real = real.detach()
        losses.append(
            0.5 * (real - fake.mean() + 1.0).pow(2).mean() + 0.5 * (fake - real.mean() - 1.0).pow(2).mean()
        )
    return torch.stack(losses).mean()


def feature_matching_loss(
    real_features: list[list[torch.Tensor]], fake_features: list[list[torch.Tensor]]
) -> torch.Tensor:
    losses = [
        l1_loss(fake, real.detach())
        for reals, fakes in zip(real_features, fake_features)
        for real, fake in zip(reals, fakes)
    ]
    return torch.stack(losses).mean()


def weighted_mel_l1(
    predicted: torch.Tensor, target: torch.Tensor, target_raw: torch.Tensor, voiced: torch.Tensor
) -> torch.Tensor:
    """L1 on standardised mel, favouring voiced frames and low bands over silence."""
    silence = target_raw.mean(dim=1) <= -9.5
    frame_weight = torch.where(voiced > 0.5, 1.5, torch.where(silence, 0.3, 1.0)).unsqueeze(1)
    band_weight = torch.ones(N_MELS, device=predicted.device)
    band_weight[:24] = 1.4
    band_weight[24:56] = 1.1
    weight = frame_weight * band_weight.view(1, N_MELS, 1)
    return ((predicted - target).abs() * weight).sum() / (weight.sum() + 1e-8)


def delta_mel_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return l1_loss(predicted[:, :, 1:] - predicted[:, :, :-1], target[:, :, 1:] - target[:, :, :-1])


def band_stats_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Match the mean and spread of the low, mid and high bands."""
    losses = []
    for low, high in BANDS:
        p, t = predicted[:, low:high], target[:, low:high]
        losses.append(l1_loss(p.mean(dim=(1, 2)), t.mean(dim=(1, 2))))
        losses.append(l1_loss(p.std(dim=(1, 2)), t.std(dim=(1, 2))))
    return torch.stack(losses).sum() / len(BANDS)


def cepstral_l1_loss(predicted_raw: torch.Tensor, target_raw: torch.Tensor) -> torch.Tensor:
    dct = _DCT.to(predicted_raw.device)
    return l1_loss(
        torch.einsum("km,bmt->bkt", dct, predicted_raw), torch.einsum("km,bmt->bkt", dct, target_raw)
    )
