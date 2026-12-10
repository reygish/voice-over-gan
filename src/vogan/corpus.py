"""Getting LibriTTS, and choosing the content layer."""

import random
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

from vogan.alignment import dtw_align
from vogan.audio import load_audio
from vogan.cache import extract_content
from vogan.ports import ContentExtractor, TextToSpeech

SUBSET = "train-clean-100"
MIRROR = "DiggerBicker/voice-clone"
OFFICIAL = f"https://www.openslr.org/resources/60/{SUBSET}.tar.gz"
Fetcher = Callable[[Path], None]


def _extract(archive: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xzf", str(archive), "--strip-components=1", "-C", str(target)], check=True)
    archive.unlink()


def fetch_from_mirror(target: Path) -> None:
    from huggingface_hub import hf_hub_download

    archive = hf_hub_download(
        MIRROR, f"libritts_{SUBSET}.tar.gz", repo_type="dataset", local_dir=str(target / "download")
    )
    _extract(Path(archive), target)


def fetch_official(target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    archive = target / f"{SUBSET}.tar.gz"
    urlretrieve(OFFICIAL, archive)
    _extract(archive, target)


def missing_files(root: Path, utt_ids: list[str]) -> list[str]:
    """Utterances lacking audio or a transcript."""
    return [
        utt_id
        for utt_id in utt_ids
        if not ((Path(root) / f"{utt_id}.wav").exists() and (Path(root) / f"{utt_id}.normalized.txt").exists())
    ]


def ensure_corpus(
    data_dir: Path, utt_ids: list[str], fetchers: Sequence[Fetcher] = (fetch_from_mirror, fetch_official)
) -> Path:
    """Return the corpus folder, downloading from each source until every utterance is present."""
    target = Path(data_dir) / "libritts"
    root = target / SUBSET
    marker = target / ".done"
    if marker.exists():
        return root
    for fetch in fetchers:
        fetch(target)
        missing = missing_files(root, utt_ids)
        if not missing:
            marker.touch()
            return root
    raise FileNotFoundError(f"{len(missing)} utterances are missing, for example {missing[0]}")


def pick_layer(
    layers: list[int],
    utt_ids: list[str],
    corpus_root: Path,
    tts: TextToSpeech,
    device: str,
    make: Callable[[str, str], ContentExtractor],
    n_utterances: int = 50,
    seed: int = 0,
) -> int:
    """Pick the XLS-R layer where the same sentence aligns far better than a different one."""
    chosen = random.Random(seed).sample(sorted(utt_ids), min(n_utterances, len(utt_ids)))
    texts = [(Path(corpus_root) / f"{u}.normalized.txt").read_text().strip() for u in chosen]
    spoken = [tts.synthesize(text) for text in texts]
    scores: dict[int, float] = {}
    for layer in layers:
        content = make(f"xlsr:{layer}", device)
        said = [extract_content(wave, content) for wave in spoken]
        same, different = [], []
        for index, utt_id in enumerate(chosen):
            real = extract_content(load_audio(Path(corpus_root) / f"{utt_id}.wav"), content)
            same.append(dtw_align(said[index], real)[1])
            different.append(dtw_align(said[(index + 1) % len(chosen)], real)[1])
        scores[layer] = float(np.mean(different) / (np.mean(same) + 1e-8))
        print(f"layer {layer}: different/same cost ratio {scores[layer]:.3f}", flush=True)
    return max(scores, key=scores.__getitem__)
