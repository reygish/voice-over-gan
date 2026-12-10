"""The single audio-to-frames path used by training, evaluation and the demo."""

import json
from pathlib import Path

import librosa
import numpy as np
import torch

from vogan.audio import Waveform

SAMPLE_RATE = 22050
HOP_LENGTH = 256
N_FFT = 1024
N_MELS = 80


def compute_mel(wave: Waveform) -> np.ndarray:
    """Log-mel [80, T], the same settings the vocoder was trained on."""
    spectrogram = librosa.feature.melspectrogram(
        y=wave.resample(SAMPLE_RATE).samples,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=N_FFT,
        n_mels=N_MELS,
        fmin=0,
        fmax=8000,
        norm="slaney",
        power=1.0,
        center=True,
    )
    return np.log(np.clip(spectrogram, 1e-5, None)).astype(np.float32)


def normalize_f0_contour(f0: np.ndarray) -> np.ndarray:
    """Remove the speaker's pitch register, keeping intonation and voicing."""
    out = f0.astype(np.float32).copy()
    voiced = out[:, 1] > 0.5
    if voiced.sum() > 2:
        values = out[voiced, 0]
        out[voiced, 0] = np.clip((values - values.mean()) / (values.std() + 1e-4), -3.0, 3.0)
    else:
        out[:, 0] = 0.0
    out[~voiced, 0] = 0.0
    return out


def extract_pitch(wave: Waveform, n_frames: int) -> np.ndarray:
    """[n_frames, 2]: normalised log-F0 and a voiced flag."""
    f0, voiced, _ = librosa.pyin(
        wave.resample(SAMPLE_RATE).samples,
        fmin=65.0,
        fmax=500.0,
        sr=SAMPLE_RATE,
        hop_length=HOP_LENGTH,
        frame_length=N_FFT,
    )
    log_f0 = np.log(np.clip(np.nan_to_num(f0, nan=0.0), 50.0, 600.0))
    raw = np.stack([np.where(voiced, log_f0, 0.0), voiced.astype(np.float32)], axis=-1)[:n_frames]
    if len(raw) < n_frames:
        raw = np.pad(raw, ((0, n_frames - len(raw)), (0, 0)), mode="edge")
    return normalize_f0_contour(raw)


class MelNormalizer:
    """Per-bin standardisation of log-mel spectrograms shaped [..., 80, T]."""

    def __init__(self, stats_path: Path = Path("configs/mel_stats.json")) -> None:
        stats = json.loads(Path(stats_path).read_text())
        self.mean = torch.tensor(stats["mean"], dtype=torch.float32).unsqueeze(-1)
        self.std = torch.tensor(stats["std"], dtype=torch.float32).unsqueeze(-1)

    def normalize(self, mel: torch.Tensor) -> torch.Tensor:
        return (mel - self.mean.to(mel.device)) / self.std.to(mel.device)

    def denormalize(self, mel: torch.Tensor) -> torch.Tensor:
        return mel * self.std.to(mel.device) + self.mean.to(mel.device)
