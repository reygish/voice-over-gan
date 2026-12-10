from typing import Any

import numpy as np

from conftest import BuiltCache
from fakes import FakeContent, FakeTts
from vogan.alignment import build_pairs, dtw_align, warp_to_target
from vogan.cache import cache_path


def pairs_args(cache: BuiltCache, tts: Any) -> tuple[Any, ...]:
    return (cache.corpus.utt_ids, cache.corpus.root, cache.root, tts, FakeContent())


def test_warp_recovers_a_time_stretched_signal() -> None:
    target = np.eye(6, dtype=np.float32)
    source = np.repeat(target, 2, axis=0)
    path, cost = dtw_align(source, target)
    assert cost < 1e-6
    assert np.allclose(warp_to_target(source, path, len(target)), target)


def test_build_pairs_drops_bad_duration_ratio(cache: BuiltCache) -> None:
    tts = FakeTts(by_text={"sentence s0 u0": 3.0})
    report = build_pairs(*pairs_args(cache, tts), drop_quantile=1.0)
    assert (report.total, report.kept) == (4, 3)
    assert not np.load(cache.first_path)["pair_ok"]


def test_build_pairs_drops_the_worst_alignment_costs(cache: BuiltCache) -> None:
    build_pairs(*pairs_args(cache, FakeTts()), drop_quantile=0.5)
    data = [np.load(cache_path(cache.root, "fake:0", u)) for u in cache.corpus.utt_ids]
    kept = [float(d["align_cost"]) for d in data if d["pair_ok"]]
    dropped = [float(d["align_cost"]) for d in data if not d["pair_ok"]]
    assert dropped and max(kept) < min(dropped)


def test_build_pairs_resumes_without_synthesising_again(cache: BuiltCache) -> None:
    first = build_pairs(*pairs_args(cache, FakeTts()))

    class NoTts:
        def synthesize(self, text: str) -> None:
            raise AssertionError("should not synthesise again")

    assert build_pairs(*pairs_args(cache, NoTts())) == first
    data = np.load(cache.first_path)
    assert data["tts_content"].shape == data["content"].shape
