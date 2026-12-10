from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from fakes import tone
from vogan.audio import AudioError, Waveform, load_audio, trim_silence


def test_load_downmixes_stereo(tmp_path: Path) -> None:
    sf.write(tmp_path / "s.wav", np.stack([tone(1, 48000)] * 2, axis=1), 48000)
    wave = load_audio(tmp_path / "s.wav")
    assert wave.samples.ndim == 1 and wave.sample_rate == 48000
    assert wave.resample(16000).samples.shape[0] == 16000


@pytest.mark.filterwarnings("ignore")  # librosa warns while falling back to audioread
def test_load_broken_file_raises_readable_error(tmp_path: Path) -> None:
    (tmp_path / "x.m4a").write_bytes(b"not audio")
    with pytest.raises(AudioError, match="could not be read"):
        load_audio(tmp_path / "x.m4a")


def test_trim_silence_of_silence_is_empty() -> None:
    assert trim_silence(Waveform(np.zeros(22050, np.float32), 22050)).duration == 0
