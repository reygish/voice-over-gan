import gradio as gr
import pytest
import soundfile as sf

from fakes import FakeTts, tone
from vogan.app import build_app, make_handler
from vogan.converters import IdentityConverter
from vogan.service import VoiceOverService


def test_app_shows_the_permission_notice() -> None:
    app = build_app(VoiceOverService({"en": FakeTts()}, IdentityConverter()), ["en"])
    assert "permission" in str(app.config)


def test_handler_returns_audio_or_a_readable_error(tmp_path) -> None:
    handler = make_handler(VoiceOverService({"en": FakeTts()}, IdentityConverter()))
    sf.write(tmp_path / "me.wav", tone(4), 22050)
    rate, samples = handler(str(tmp_path / "me.wav"), "Hello.", "en")
    assert rate == 24000 and len(samples) > 0
    with pytest.raises(gr.Error, match="sample"):
        handler(None, "Hello.", "en")
