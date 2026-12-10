from dataclasses import dataclass
from pathlib import Path

import pytest
import soundfile as sf

from fakes import FakeContent, FakeSpeaker, tone
from vogan.cache import build_cache, cache_path


@dataclass
class Corpus:
    root: Path
    utt_ids: list[str]
    n_speakers: int


def make_corpus(root: Path, clips: dict[str, float], speakers: tuple[str, ...]) -> Corpus:
    """Write `<speaker>/c/<name>.wav` plus transcripts. `clips` maps name to seconds."""
    utt_ids: list[str] = []
    for s, speaker in enumerate(speakers):
        for u, (name, seconds) in enumerate(clips.items()):
            utt_id = f"{speaker}/c/{name}"
            path = root / f"{utt_id}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            wave = tone(seconds, 24000, 120.0 + 90 * s + 40 * u) * (0.4 + 0.2 * u)
            sf.write(path, wave, 24000)
            (root / f"{utt_id}.normalized.txt").write_text(f"sentence {speaker} {name}")
            utt_ids.append(utt_id)
    return Corpus(root, utt_ids, len(speakers))


@pytest.fixture
def corpus(tmp_path: Path) -> Corpus:
    return make_corpus(tmp_path / "corpus", {"u0": 1.0, "u1": 1.0}, ("s0", "s1"))


@dataclass
class BuiltCache:
    corpus: Corpus
    root: Path

    @property
    def first_path(self) -> Path:
        return cache_path(self.root, "fake:0", self.corpus.utt_ids[0])


@pytest.fixture
def cache(tmp_path: Path, corpus: Corpus) -> BuiltCache:
    root = tmp_path / "cache"
    build_cache(corpus.utt_ids, corpus.root, root, FakeContent(), FakeSpeaker())
    return BuiltCache(corpus, root)
