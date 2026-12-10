"""Acoustic, cepstral, voicing, spectral band, and speaker similarity metrics."""

import math
from typing import Dict
import numpy as np
import torch
import torch.nn.functional as F

# Precompute orthonormal DCT-II matrix for 80 mel bins -> c1..c13
def _build_dct_matrix(n_mels: int = 80, n_mfcc: int = 14) -> torch.Tensor:
    n = torch.arange(n_mels, dtype=torch.float32)
    k = torch.arange(n_mfcc, dtype=torch.float32).unsqueeze(1)
    dct = torch.cos(math.pi / n_mels * (n + 0.5) * k)
    dct[0] *= math.sqrt(1.0 / n_mels)
    dct[1:] *= math.sqrt(2.0 / n_mels)
    return dct[1:]  # c1..c13 -> [13, 80]


_DCT_13 = _build_dct_matrix(80, 14)


def cepstral_l1_loss(mel_pred_raw: torch.Tensor, mel_target_raw: torch.Tensor) -> torch.Tensor:
    """Differentiable L1 loss on log-mel DCT cepstra c1..c13 (same space as MCD)."""
    dct = _DCT_13.to(mel_pred_raw.device)  # [13, 80]
    c_pred = torch.einsum("km,bmt->bkt", dct, mel_pred_raw)
    c_tgt = torch.einsum("km,bmt->bkt", dct, mel_target_raw)
    return F.l1_loss(c_pred, c_tgt)


def compute_mcd_db(mel_pred_raw: torch.Tensor, mel_target_raw: torch.Tensor) -> float:
    """Mel-Cepstral Distortion (dB) on c1..c13 (matching decision.md–decision7.md scale)."""
    dct = _DCT_13.to(mel_pred_raw.device)
    c_pred = torch.einsum("km,bmt->bkt", dct, mel_pred_raw)
    c_tgt = torch.einsum("km,bmt->bkt", dct, mel_target_raw)
    diff_sq = (c_pred - c_tgt).pow(2).sum(dim=1)  # [B, T]
    mcd = (10.0 * math.sqrt(2.0) / math.log(10.0)) * torch.sqrt(2.0 * diff_sq + 1e-8)
    return float(mcd.mean().item())


def compute_band_energies(mel_raw: torch.Tensor) -> Dict[str, float]:
    """Mean linear mel energy across low (0-24), mid (24-56), and high (56-80) bins."""
    lin = torch.exp(mel_raw.clamp(max=5.0))
    return {
        "band_low": float(lin[:, :24, :].mean().item()),
        "band_mid": float(lin[:, 24:56, :].mean().item()),
        "band_high": float(lin[:, 56:, :].mean().item()),
    }


def compute_wav_voicing_and_f0(wav: np.ndarray, sr: int = 22050) -> Dict[str, float]:
    """Measure voiced fraction and F0 stability on rendered waveform via librosa.pyin/yin."""
    import librosa

    f0, voiced_flag, _ = librosa.pyin(
        wav.astype(np.float32),
        fmin=65.0,
        fmax=500.0,
        sr=sr,
        hop_length=256,
        frame_length=1024,
    )
    voiced = voiced_flag.astype(bool)
    vf = float(voiced.mean()) if len(voiced) > 0 else 0.0
    if voiced.sum() > 2:
        f0_v = f0[voiced]
        f0_mean = float(np.mean(f0_v))
        f0_std_st = float(np.std(12.0 * np.log2(np.clip(f0_v, 50.0, 600.0) / 100.0)))
    else:
        f0_mean = 0.0
        f0_std_st = 0.0
    return {"voiced_fraction": vf, "f0_mean_hz": f0_mean, "f0_std_st": f0_std_st}
