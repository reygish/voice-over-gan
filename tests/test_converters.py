from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import BuiltCache
from fakes import FakeContent, FakeSpeaker, FakeVocoder, tone
from vogan.audio import Waveform
from vogan.converters import GanConverter, LegacyConverter
from vogan.train import TrainConfig, train
from vogan.vendor.models import MelSpeakerEncoder, VCGenerator

SOURCE = Waveform(tone(1, hz=150), 22050)
REFERENCE = Waveform(tone(4, hz=300), 22050)


@pytest.fixture
def tiny_checkpoint(cache: BuiltCache, tmp_path: Path) -> Path:
    config = TrainConfig(
        content="fake:0", pair_fraction=0.0, use_gan=False, steps=1, batch_size=2,
        segment_frames=32, hidden_dim=16, disc_ch=8,
    )
    return train(config, cache.corpus.utt_ids, cache.root, tmp_path / "run", "cpu")


def test_gan_converter_returns_audio(tiny_checkpoint: Path) -> None:
    converter = GanConverter(tiny_checkpoint, FakeContent(), FakeSpeaker(), FakeVocoder(), "cpu")
    out = converter.convert(SOURCE, REFERENCE)
    assert out.sample_rate == 22050 and out.duration == pytest.approx(1, abs=0.1)


def test_gan_converter_rejects_other_content_model(tiny_checkpoint: Path) -> None:
    with pytest.raises(ValueError, match="content"):
        GanConverter(tiny_checkpoint, FakeContent(spec="other:1"), FakeSpeaker(), FakeVocoder(), "cpu")


def test_legacy_converter_loads_team_checkpoint_layout(tmp_path: Path) -> None:
    generator = VCGenerator(content_dim=8, hidden_dim=16)
    torch.save(
        {"gen": generator.state_dict(), "model_cfg": {"hidden_dim": 16}, "val": {"val_mcd": 2.9}},
        tmp_path / "best.pt",
    )
    torch.save(
        {"model": MelSpeakerEncoder().state_dict(), "val_metrics": {"cos_xtts": np.float64(0.66)}},
        tmp_path / "spk.pt",
    )
    converter = LegacyConverter(tmp_path / "best.pt", tmp_path / "spk.pt", FakeVocoder(), "cpu", FakeContent())
    assert converter.convert(SOURCE, REFERENCE).duration > 0.5
