"""Per-utterance feature files on disk."""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vogan.audio import Waveform, load_audio, trim_silence
from vogan.features import SAMPLE_RATE, compute_mel, extract_pitch
from vogan.ports import ContentExtractor, SpeakerEncoder
from vogan.pitch_store import saved_pitch


@dataclass(frozen=True)
class FrameFeatures:
    content: np.ndarray  # [T, dim]
    f0: np.ndarray  # [T, 2]
    mel: np.ndarray  # [80, T]


def prepare_wave(wave: Waveform) -> Waveform:
    """Trim silence and bring audio to the model's sample rate."""
    trimmed = trim_silence(wave).resample(SAMPLE_RATE)
    if not len(trimmed.samples):
        raise ValueError("The audio is silent")
    return trimmed


def extract_content(wave: Waveform, content: ContentExtractor) -> np.ndarray:
    """Content features only, on the same frame grid as `extract_features`."""
    prepared = prepare_wave(wave)
    return content.extract(prepared, compute_mel(prepared).shape[1])


def extract_features(wave: Waveform, content: ContentExtractor, f0: np.ndarray | None = None) -> FrameFeatures:
    prepared = prepare_wave(wave)
    mel = compute_mel(prepared)
    n_frames = mel.shape[1]
    if f0 is None or len(f0) != n_frames:
        f0 = extract_pitch(prepared, n_frames)
    return FrameFeatures(content.extract(prepared, n_frames), f0, mel)


def cache_dir(root: Path, spec: str) -> Path:
    return Path(root) / spec.replace(":", "-")


def cache_path(root: Path, spec: str, utt_id: str) -> Path:
    return cache_dir(root, spec) / f"{utt_id}.npz"


def write_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """A file at `path` is always complete, even if the run is killed while writing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.stem}.tmp.npz")
    try:
        np.savez(partial, **arrays)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def build_cache(
    utt_ids: list[str],
    corpus_root: Path,
    root: Path,
    content: ContentExtractor,
    speaker: SpeakerEncoder,
    pitch_dir: Path | None = None,
) -> int:
    """Extract features for every utterance not cached yet. Returns how many were written."""
    written = 0
    for index, utt_id in enumerate(utt_ids, start=1):
        target = cache_path(root, content.spec, utt_id)
        if target.exists():
            continue
        wave = load_audio(Path(corpus_root) / f"{utt_id}.wav")
        n_frames = compute_mel(prepare_wave(wave)).shape[1] if pitch_dir else 0
        features = extract_features(wave, content, saved_pitch(pitch_dir, utt_id, n_frames))
        write_npz_atomic(
            target,
            {
                "content": features.content.astype(np.float16),
                "f0": features.f0.astype(np.float32),
                "mel": features.mel.astype(np.float32),
                "speaker": speaker.embed(prepare_wave(wave)).astype(np.float32),
            },
        )
        written += 1
        if index % 200 == 0:
            print(f"cached {index}/{len(utt_ids)}", flush=True)
    return written
