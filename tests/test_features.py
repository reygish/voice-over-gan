import numpy as np
import torch

from fakes import tone
from vogan.audio import Waveform
from vogan.features import MelNormalizer, compute_mel, extract_pitch


def test_mel_and_pitch_share_the_frame_grid() -> None:
    wave = Waveform(tone(1, 22050), 22050)
    mel = compute_mel(wave)
    f0 = extract_pitch(wave, mel.shape[1])
    assert mel.shape[0] == 80 and f0.shape == (mel.shape[1], 2)
    assert set(np.unique(f0[:, 1])) <= {0.0, 1.0} and np.abs(f0[:, 0]).max() <= 3.0


def test_mel_resamples_other_rates_to_the_same_grid() -> None:
    assert compute_mel(Waveform(tone(1, 48000), 48000)).shape == compute_mel(Waveform(tone(1), 22050)).shape


def test_normalizer_round_trip() -> None:
    normalizer = MelNormalizer()
    mel = torch.randn(1, 80, 10)
    assert torch.allclose(normalizer.denormalize(normalizer.normalize(mel)), mel, atol=1e-5)
