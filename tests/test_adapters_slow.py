"""Real pretrained models. Downloads several GB, so it runs in Colab: pytest -m slow."""

from pathlib import Path

import numpy as np
import pytest
import torch

from fakes import tone
from vogan.audio import Waveform

pytestmark = pytest.mark.slow
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SPEECH_LIKE = Waveform(tone(2, 16000), 16000)


@pytest.mark.parametrize("spec,dim", [("xlsr:12", 1024), ("hubert:9", 768)])
def test_content_extractor_shape(spec: str, dim: int) -> None:
    from vogan.adapters.content import make_content_extractor

    assert make_content_extractor(spec, DEVICE).extract(SPEECH_LIKE, 100).shape == (100, dim)


def test_ecapa_embedding_is_unit_length() -> None:
    from vogan.adapters.speaker import EcapaEncoder

    embedding = EcapaEncoder(DEVICE).embed(SPEECH_LIKE)
    assert embedding.shape == (192,) and np.linalg.norm(embedding) == pytest.approx(1, abs=1e-4)


def test_tts_voices_speak(tmp_path: Path) -> None:
    from vogan.adapters.tts import KokoroTts, MmsTts

    for tts, sentences in ((KokoroTts(tmp_path), "en"), (MmsTts(DEVICE), "id")):
        sentence = Path(f"configs/sentences_{sentences}.txt").read_text().splitlines()[0]
        assert tts.synthesize(sentence).duration > 1


def test_vocoder_renders_a_mel() -> None:
    from vogan.adapters.vocoding import HifiGanVocoder

    wave = HifiGanVocoder(DEVICE).render(np.full((80, 50), -5.0, np.float32))
    assert wave.sample_rate == 22050 and len(wave.samples) == 50 * 256
