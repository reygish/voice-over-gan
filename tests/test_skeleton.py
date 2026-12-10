import json
from pathlib import Path

import torch

from vogan.vendor.models import VCGenerator


def test_splits_are_speaker_disjoint() -> None:
    splits = json.loads(Path("configs/splits.json").read_text())
    speakers = {k: {u.split("/")[0] for u in splits[k]} for k in ("train", "val", "test")}
    assert len(speakers["val"]) == 13 and len(speakers["test"]) == 13
    assert not speakers["train"] & speakers["val"]
    assert not speakers["train"] & speakers["test"]
    assert not speakers["val"] & speakers["test"]


def test_mel_stats_have_80_bins() -> None:
    stats = json.loads(Path("configs/mel_stats.json").read_text())
    assert len(stats["mean"]) == len(stats["std"]) == 80 and min(stats["std"]) > 0


def test_generator_accepts_new_input_sizes() -> None:
    generator = VCGenerator(content_dim=1024, speaker_dim=192, hidden_dim=192)
    mel, vuv = generator(torch.randn(2, 64, 1024), torch.randn(2, 192), torch.randn(2, 64, 2))
    assert mel.shape == (2, 80, 64) and vuv.shape == (2, 1, 64)
