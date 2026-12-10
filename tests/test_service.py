from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from fakes import FakeTts, tone
from vogan.audio import Waveform
from vogan.converters import IdentityConverter
from vogan.service import InputError, VoiceOverService, prepare_reference, validate_sentence


@pytest.mark.parametrize("samples", [np.zeros(22050 * 5, np.float32), tone(2), np.zeros(0, np.float32)])
def test_short_or_silent_sample_is_refused(samples: np.ndarray) -> None:
    with pytest.raises(InputError, match="at least 3 seconds"):
        prepare_reference(Waveform(samples, 22050))


def test_long_sample_is_cut_to_30_seconds() -> None:
    assert prepare_reference(Waveform(tone(45), 22050)).duration == pytest.approx(30, abs=0.05)


@pytest.mark.parametrize(
    "text,language", [("   ", "en"), ("?!", "en"), ("a" * 301, "en"), ("Saya punya 3 kucing", "id")]
)
def test_bad_sentence_is_refused(text: str, language: str) -> None:
    with pytest.raises(InputError):
        validate_sentence(text, language)


def test_digits_are_fine_in_english() -> None:
    assert validate_sentence(" Room 12 is open. ", "en") == "Room 12 is open."


def test_service_speaks_with_the_chosen_language(tmp_path: Path) -> None:
    sf.write(tmp_path / "me.wav", tone(4), 22050)
    service = VoiceOverService({"en": FakeTts(seconds=1.5)}, IdentityConverter())
    assert service.speak("Hello there.", tmp_path / "me.wav", "en").duration == pytest.approx(1.5, abs=0.05)
    with pytest.raises(InputError, match="language"):
        service.speak("Halo.", tmp_path / "me.wav", "id")


@pytest.mark.filterwarnings("ignore")
def test_unreadable_sample_becomes_an_input_error(tmp_path: Path) -> None:
    (tmp_path / "x.m4a").write_bytes(b"nope")
    service = VoiceOverService({"en": FakeTts()}, IdentityConverter())
    with pytest.raises(InputError, match="could not be read"):
        service.speak("Hello.", tmp_path / "x.m4a", "en")
