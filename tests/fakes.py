"""Test helpers and stand-ins for the pretrained models."""

import numpy as np


def tone(seconds: float, sample_rate: int = 22050, hz: float = 200.0) -> np.ndarray:
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    return (0.5 * np.sin(2 * np.pi * hz * t)).astype(np.float32)
