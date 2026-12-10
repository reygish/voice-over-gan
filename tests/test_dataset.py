import numpy as np
import torch

from conftest import BuiltCache
from fakes import FakeContent, FakeTts
from vogan.alignment import build_pairs
from vogan.dataset import VcDataset
from vogan.features import MelNormalizer


def make(cache: BuiltCache, pair_fraction: float, segment_frames: int = 32) -> VcDataset:
    build_pairs(cache.corpus.utt_ids, cache.corpus.root, cache.root, FakeTts(), FakeContent(), drop_quantile=1.0)
    return VcDataset(
        cache.corpus.utt_ids,
        cache.root,
        "fake:0",
        MelNormalizer(),
        segment_frames=segment_frames,
        pair_fraction=pair_fraction,
        seed=42,
    )


def test_pair_items_change_only_the_content(cache: BuiltCache) -> None:
    real, paired = make(cache, 0.0)[0], make(cache, 1.0)[0]
    assert paired["used_pair"] and not real["used_pair"]
    assert torch.equal(real["mel_raw"], paired["mel_raw"]) and torch.equal(real["f0"], paired["f0"])
    assert torch.equal(real["speaker"], paired["speaker"])
    assert not torch.equal(real["content"], paired["content"])


def test_speaker_comes_from_another_recording(cache: BuiltCache) -> None:
    item = make(cache, 0.0)[0]
    own = torch.from_numpy(np.load(cache.first_path)["speaker"])
    assert not torch.equal(item["speaker"], own)


def test_short_recordings_are_padded(cache: BuiltCache) -> None:
    item = make(cache, 0.0, segment_frames=200)[0]
    assert item["content"].shape == (200, 8) and item["f0"].shape == (200, 2)
    assert item["mel_norm"].shape == (80, 200)


def test_crops_change_between_epochs(cache: BuiltCache) -> None:
    dataset = make(cache, 0.0)
    first = dataset[0]["mel_raw"]
    crops = []
    for epoch in range(1, 5):
        dataset.set_epoch(epoch)
        crops.append(dataset[0]["mel_raw"])
    assert any(not torch.equal(first, crop) for crop in crops)
