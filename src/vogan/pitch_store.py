import os
from collections import defaultdict
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from vogan.audio import load_audio
from vogan.features import compute_mel, extract_pitch


def _shard(store_dir: Path, speaker: str) -> Path:
    return Path(store_dir) / f"{speaker}.npz"


def _key(utt_id: str) -> str:
    return utt_id.replace("/", "__")


def pitch_for(path: Path) -> np.ndarray:
    from vogan.cache import prepare_wave

    prepared = prepare_wave(load_audio(path))
    return extract_pitch(prepared, compute_mel(prepared).shape[1]).astype(np.float32)


def build_pitch_store(utt_ids: list[str], corpus_root: Path, store_dir: Path, workers: int | None = None) -> int:
    store_dir = Path(store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)
    by_speaker: dict[str, list[str]] = defaultdict(list)
    for utt_id in utt_ids:
        by_speaker[utt_id.split("/")[0]].append(utt_id)
    todo = [s for s in sorted(by_speaker) if not _shard(store_dir, s).exists()]
    workers = workers or os.cpu_count() or 1
    print(f"pitch: {len(by_speaker) - len(todo)} speakers already saved, {len(todo)} to do, {workers} workers", flush=True)
    with get_context("fork").Pool(workers) as pool:
        for done, speaker in enumerate(todo, start=1):
            ids = by_speaker[speaker]
            tracks = pool.map(pitch_for, [Path(corpus_root) / f"{u}.wav" for u in ids])
            partial = store_dir / f"{speaker}.tmp.npz"
            np.savez(partial, **{_key(u): t for u, t in zip(ids, tracks)})
            os.replace(partial, _shard(store_dir, speaker))
            print(f"pitch: {done}/{len(todo)} speakers", flush=True)
    return len(todo)


@lru_cache(maxsize=4)
def _load_shard(path: str) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def saved_pitch(store_dir: Path | None, utt_id: str, n_frames: int) -> np.ndarray | None:
    if store_dir is None:
        return None
    shard = _shard(store_dir, utt_id.split("/")[0])
    if not shard.exists():
        return None
    track = _load_shard(str(shard)).get(_key(utt_id))
    return track if track is not None and len(track) == n_frames else None
