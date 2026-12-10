from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import Corpus
from fakes import FakeContent, FakeSpeaker
from vogan.cache import build_cache, cache_path, write_npz_atomic


def test_build_cache_writes_and_then_skips(tmp_path: Path, corpus: Corpus) -> None:
    args = (corpus.utt_ids, corpus.root, tmp_path / "cache", FakeContent(), FakeSpeaker())
    assert build_cache(*args) == 4
    assert build_cache(*args) == 0
    data = np.load(cache_path(tmp_path / "cache", "fake:0", corpus.utt_ids[0]))
    assert data["content"].shape[0] == data["mel"].shape[1] == data["f0"].shape[0]
    assert data["content"].dtype == np.float16 and data["speaker"].shape == (4,)


def test_interrupted_write_leaves_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(path: Path, **_: Any) -> None:
        Path(path).write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(np, "savez", boom)
    with pytest.raises(KeyboardInterrupt):
        write_npz_atomic(tmp_path / "a.npz", {"x": np.zeros(3)})
    assert list(tmp_path.iterdir()) == []
