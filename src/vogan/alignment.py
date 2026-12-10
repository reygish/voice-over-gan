"""Matched pairs: the TTS voice saying what a real speaker said, on the speaker's timeline."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from librosa.sequence import dtw

from vogan.audio import Waveform, load_audio
from vogan.cache import cache_path, extract_content, prepare_wave, write_npz_atomic
from vogan.features import compute_mel
from vogan.ports import ContentExtractor, TextToSpeech


@dataclass(frozen=True)
class PairReport:
    total: int
    kept: int


def _unit(frames: np.ndarray) -> np.ndarray:
    frames = np.asarray(frames, dtype=np.float32)
    return frames / (np.linalg.norm(frames, axis=1, keepdims=True) + 1e-8)


def dtw_align(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the (source, target) frame path and its mean cosine distance."""
    # NumPy on Apple Accelerate raises false matmul warnings here; inputs and result are finite.
    with np.errstate(all="ignore"):
        similarity = _unit(source) @ _unit(target).T
    distance = np.clip(1.0 - similarity, 0.0, 2.0)
    _, path = dtw(C=distance)
    path = path[::-1]
    return path, float(distance[path[:, 0], path[:, 1]].mean())


def warp_to_target(source: np.ndarray, path: np.ndarray, target_len: int) -> np.ndarray:
    """Average the source frames matched to each target frame."""
    warped = np.zeros((target_len, source.shape[1]), dtype=np.float32)
    counts = np.zeros(target_len, dtype=np.float32)
    np.add.at(warped, path[:, 1], source[path[:, 0]].astype(np.float32))
    np.add.at(counts, path[:, 1], 1.0)
    return warped / np.maximum(counts, 1.0)[:, None]


def _read(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def _add_pair(path: Path, text: str, tts: TextToSpeech, content: ContentExtractor) -> None:
    arrays = _read(path)
    spoken = extract_content(tts.synthesize(text), content)
    real = arrays["content"].astype(np.float32)
    route, cost = dtw_align(spoken, real)
    arrays["tts_content"] = warp_to_target(spoken, route, len(real)).astype(np.float16)
    arrays["align_cost"] = np.float32(cost)
    arrays["duration_ratio"] = np.float32(len(spoken) / len(real))
    arrays["pair_ok"] = np.bool_(False)
    write_npz_atomic(path, arrays)


def preview_pair(
    utt_id: str, corpus_root: Path, tts: TextToSpeech, content: ContentExtractor
) -> tuple[Waveform, np.ndarray]:
    """The real recording, and the TTS mel moved onto its timing so alignment can be heard."""
    real = load_audio(Path(corpus_root) / f"{utt_id}.wav")
    spoken = tts.synthesize((Path(corpus_root) / f"{utt_id}.normalized.txt").read_text().strip())
    real_content = extract_content(real, content)
    route, _ = dtw_align(extract_content(spoken, content), real_content)
    mel = compute_mel(prepare_wave(spoken)).T
    return prepare_wave(real), warp_to_target(mel, route, len(real_content)).T


def build_pairs(
    utt_ids: list[str],
    corpus_root: Path,
    root: Path,
    tts: TextToSpeech,
    content: ContentExtractor,
    max_ratio: float = 1.5,
    drop_quantile: float = 0.95,
) -> PairReport:
    """Add warped TTS content to each cached utterance, then mark the usable pairs."""
    paths = [cache_path(root, content.spec, utt_id) for utt_id in utt_ids]
    stats: list[tuple[float, float]] = []
    for index, (utt_id, path) in enumerate(zip(utt_ids, paths), start=1):
        with np.load(path) as data:
            done = "tts_content" in data.files
        if not done:
            text = (Path(corpus_root) / f"{utt_id}.normalized.txt").read_text().strip()
            _add_pair(path, text, tts, content)
        with np.load(path) as data:
            stats.append((float(data["align_cost"]), float(data["duration_ratio"])))
        if index % 200 == 0:
            print(f"paired {index}/{len(utt_ids)}", flush=True)

    well_timed = [1.0 / max_ratio <= ratio <= max_ratio for _, ratio in stats]
    costs = [cost for (cost, _), ok in zip(stats, well_timed) if ok]
    threshold = float(np.quantile(costs, drop_quantile)) if costs else 0.0
    kept = 0
    for path, (cost, _), ok in zip(paths, stats, well_timed):
        usable = ok and cost <= threshold
        kept += usable
        arrays = _read(path)
        if bool(arrays["pair_ok"]) != usable:
            arrays["pair_ok"] = np.bool_(usable)
            write_npz_atomic(path, arrays)
    return PairReport(total=len(utt_ids), kept=int(kept))
