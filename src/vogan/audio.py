"""Mono waveforms: loading, resampling and silence trimming."""

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


class AudioError(Exception):
    """A file could not be turned into audio."""


@dataclass(frozen=True)
class Waveform:
    samples: np.ndarray  # mono float32
    sample_rate: int

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate

    def resample(self, sample_rate: int) -> "Waveform":
        if sample_rate == self.sample_rate or not len(self.samples):
            return Waveform(self.samples, sample_rate)
        samples = librosa.resample(self.samples, orig_sr=self.sample_rate, target_sr=sample_rate)
        return Waveform(samples.astype(np.float32), sample_rate)


def load_audio(path: Path) -> Waveform:
    """Read any common audio file as mono float32 at its own sample rate."""
    path = Path(path)
    try:
        try:
            samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
            samples = samples.mean(axis=1)
        except sf.LibsndfileError:
            # m4a and friends need ffmpeg, which librosa reaches through audioread.
            samples, sample_rate = librosa.load(path, sr=None, mono=True)
    except Exception as error:
        raise AudioError(f"{path.name} could not be read as audio") from error
    return Waveform(np.ascontiguousarray(samples, dtype=np.float32), int(sample_rate))


def trim_silence(wave: Waveform, top_db: float = 40.0) -> Waveform:
    """Cut leading and trailing silence. Pure silence becomes an empty waveform."""
    if not len(wave.samples) or np.abs(wave.samples).max() < 1e-4:
        return Waveform(np.zeros(0, np.float32), wave.sample_rate)
    trimmed, _ = librosa.effects.trim(wave.samples, top_db=top_db)
    return Waveform(trimmed, wave.sample_rate)
