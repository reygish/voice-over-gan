"""Test helpers and stand-ins for the pretrained models."""

import numpy as np

from vogan.audio import Waveform
from vogan.features import compute_mel


def tone(seconds: float, sample_rate: int = 22050, hz: float = 200.0) -> np.ndarray:
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    return (0.5 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


class FakeContent:
    def __init__(self, dim: int = 8, spec: str = "fake:0") -> None:
        self.dim = dim
        self.spec = spec

    def extract(self, wave: Waveform, n_frames: int) -> np.ndarray:
        mel = compute_mel(wave)
        bands = mel[: 80 // self.dim * self.dim].reshape(self.dim, -1, mel.shape[1]).mean(axis=1)
        positions = np.linspace(0, mel.shape[1] - 1, n_frames).round().astype(int)
        return bands.T[positions].astype(np.float32)


class FakeSpeaker:
    dim = 4

    def embed(self, wave: Waveform) -> np.ndarray:
        x = wave.samples
        crossings = float(np.mean(np.abs(np.diff(np.signbit(x).astype(np.float32)))))
        raw = np.array([np.abs(x).mean(), x.std(), 20 * crossings, 0.1], dtype=np.float32)
        return raw / np.linalg.norm(raw)


class FakeTts:
    def __init__(self, seconds: float = 1.0, by_text: dict[str, float] | None = None) -> None:
        self.seconds = seconds
        self.by_text = by_text or {}

    def synthesize(self, text: str) -> Waveform:
        return Waveform(tone(self.by_text.get(text, self.seconds), 24000, 150.0), 24000)


class FakeVocoder:
    def render(self, mel: np.ndarray) -> Waveform:
        return Waveform(tone(mel.shape[1] * 256 / 22050), 22050)
