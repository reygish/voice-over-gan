"""Protocols for every pretrained model, so the rest of the code never imports one directly."""

from typing import Protocol

import numpy as np

from vogan.audio import Waveform


class TextToSpeech(Protocol):
    def synthesize(self, text: str) -> Waveform: ...


class ContentExtractor(Protocol):
    spec: str
    dim: int

    def extract(self, wave: Waveform, n_frames: int) -> np.ndarray:
        """Return [n_frames, dim] features describing what is said."""
        ...


class SpeakerEncoder(Protocol):
    dim: int

    def embed(self, wave: Waveform) -> np.ndarray:
        """Return a unit-length vector describing whose voice it is."""
        ...


class Vocoder(Protocol):
    def render(self, mel: np.ndarray) -> Waveform:
        """Turn a log-mel [80, T] into audio."""
        ...


class Converter(Protocol):
    def convert(self, source: Waveform, reference: Waveform) -> Waveform:
        """Say what `source` says in the voice of `reference`."""
        ...


class SpeakerVerifier(Protocol):
    def embed(self, wave: Waveform) -> np.ndarray:
        """Independent judge of whose voice it is. Never used in training."""
        ...


class Transcriber(Protocol):
    def transcribe(self, wave: Waveform, language: str) -> str: ...
