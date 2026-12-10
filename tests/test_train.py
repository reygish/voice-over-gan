from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from conftest import BuiltCache
from vogan.train import TrainConfig, preset, train
from vogan.vendor.models import MultiBandDiscriminator, VCGenerator


def tiny(**changes: Any) -> TrainConfig:
    base = TrainConfig(
        content="fake:0", pair_fraction=0.0, use_gan=True, steps=4, batch_size=2,
        segment_frames=32, hidden_dim=16, disc_ch=8, save_every=2,
    )
    return replace(base, **changes)


def run(cache: BuiltCache, out: Path, config: TrainConfig) -> dict[str, Any]:
    final = train(config, cache.corpus.utt_ids, cache.root, out, "cpu")
    return torch.load(final, weights_only=True)


def fresh_discriminator() -> dict[str, torch.Tensor]:
    torch.manual_seed(42)
    VCGenerator(content_dim=8, speaker_dim=4, hidden_dim=16)
    return MultiBandDiscriminator(base_ch=8).state_dict()


def test_presets_differ_in_one_thing_each() -> None:
    step2, step3, step4 = (preset(name, "xlsr:12") for name in ("step2", "step3", "step4"))
    assert (step2.pair_fraction, step2.use_gan, step2.steps) == (0.0, True, 30000)
    assert step3 == replace(step2, pair_fraction=0.5)
    assert step4 == replace(step3, use_gan=False)


def test_gan_off_leaves_discriminator_untouched(cache: BuiltCache, tmp_path: Path) -> None:
    saved = run(cache, tmp_path / "off", tiny(use_gan=False))["disc"]
    assert all(torch.equal(saved[k], v) for k, v in fresh_discriminator().items())


def test_gan_on_trains_discriminator(cache: BuiltCache, tmp_path: Path) -> None:
    saved = run(cache, tmp_path / "on", tiny())["disc"]
    assert any(not torch.equal(saved[k], v) for k, v in fresh_discriminator().items())


def test_resume_continues_from_saved_step(cache: BuiltCache, tmp_path: Path) -> None:
    run(cache, tmp_path, tiny(steps=2))
    (tmp_path / "final.pt").unlink()
    assert run(cache, tmp_path, tiny(steps=4))["step"] == 4


def test_resume_refuses_a_different_experiment(cache: BuiltCache, tmp_path: Path) -> None:
    run(cache, tmp_path, tiny(steps=2))
    with pytest.raises(ValueError, match="different settings"):
        run(cache, tmp_path, tiny(pair_fraction=0.5))
