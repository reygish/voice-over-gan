from pathlib import Path

import pytest

from conftest import Corpus, make_corpus
from fakes import FakeContent, FakeTts
from vogan.corpus import ensure_corpus, missing_files, pick_layer


def test_missing_transcript_is_reported(corpus: Corpus) -> None:
    (corpus.root / f"{corpus.utt_ids[0]}.normalized.txt").unlink()
    assert missing_files(corpus.root, corpus.utt_ids) == [corpus.utt_ids[0]]


def test_official_release_is_used_when_the_mirror_lacks_transcripts(tmp_path: Path) -> None:
    calls: list[str] = []

    def mirror(target: Path) -> None:
        calls.append("mirror")
        corpus = make_corpus(target / "train-clean-100", {"u0": 1.0}, ("s0",))
        (corpus.root / "s0/c/u0.normalized.txt").unlink()

    def official(target: Path) -> None:
        calls.append("official")
        make_corpus(target / "train-clean-100", {"u0": 1.0}, ("s0",))

    args = (tmp_path, ["s0/c/u0"], (mirror, official))
    root = ensure_corpus(*args)
    assert root == tmp_path / "libritts" / "train-clean-100" and calls == ["mirror", "official"]
    ensure_corpus(*args)
    assert calls == ["mirror", "official"]


def test_failed_download_is_not_marked_done(tmp_path: Path) -> None:
    def broken(target: Path) -> None:
        raise OSError("network")

    with pytest.raises(OSError):
        ensure_corpus(tmp_path, ["s0/c/u0"], (broken,))
    assert not list(tmp_path.rglob(".done"))


def test_pick_layer_prefers_features_that_tell_sentences_apart(corpus: Corpus) -> None:
    class Blind(FakeContent):
        def extract(self, wave, n_frames):  # same output whatever is said
            return super().extract(wave, n_frames) * 0 + 1

    made: list[str] = []

    def make(spec: str, device: str) -> FakeContent:
        made.append(spec)
        return Blind(spec=spec) if spec == "xlsr:6" else FakeContent(spec=spec)

    tts = FakeTts(by_text={f"sentence {u.split('/')[0]} {u.split('/')[2]}": 1.0 for u in corpus.utt_ids})
    assert pick_layer([6, 9], corpus.utt_ids, corpus.root, tts, "cpu", make) == 9
    assert made == ["xlsr:6", "xlsr:9"]
