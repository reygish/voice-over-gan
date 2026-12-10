from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from conftest import Corpus, make_corpus
from fakes import FakeTts
from vogan.audio import Waveform
from vogan.converters import IdentityConverter
from vogan.evaluation import (
    TrialResult,
    assert_unseen,
    build_trials,
    evaluate,
    load_results,
    paired_difference,
    summarize,
    word_error_rate,
)


def test_trials_use_different_clips_and_cover_all_sentences(corpus: Corpus) -> None:
    trials = build_trials(corpus.utt_ids, corpus.root, ["a", "b", "c"])
    assert len(trials) == 3 * corpus.n_speakers
    assert all(t.reference != t.scoring for t in trials)


def test_medium_length_clips_are_preferred(tmp_path: Path) -> None:
    clips = {"long": 12.0, "mid_a": 6.0, "mid_b": 7.0, "short": 1.0}
    corpus = make_corpus(tmp_path, clips, ("s0",))
    trial = build_trials(corpus.utt_ids, corpus.root, ["a"])[0]
    assert {trial.reference.stem, trial.scoring.stem} == {"mid_a", "mid_b"}


def test_speaker_without_medium_clip_uses_two_longest(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path, {"utt_1s": 1.0, "utt_2s": 2.0, "utt_3s": 3.0}, ("s0",))
    trial = build_trials(corpus.utt_ids, corpus.root, ["a"])[0]
    assert {trial.reference.stem, trial.scoring.stem} == {"utt_2s", "utt_3s"}


def test_seen_sentence_is_rejected() -> None:
    with pytest.raises(ValueError):
        assert_unseen(["Hello there."], ["well, hello there friend"])
    assert_unseen(["Hello there."], ["goodbye"])


def test_wer_ignores_case_and_punctuation() -> None:
    assert word_error_rate("Hello, there!", "hello there") == 0.0
    assert word_error_rate("hello there", "") == 1.0


def make_results() -> list[TrialResult]:
    return [TrialResult(s, i, 0.5, 0.4, 0.0) for s in "abc" for i in range(3)]


def test_paired_difference_of_constant_gain() -> None:
    a = make_results()
    b = [replace(r, sim_target=r.sim_target + 0.1) for r in a]
    assert paired_difference(a, b, "sim_target") == pytest.approx((0.1, 0.1, 0.1))


def test_paired_difference_needs_the_same_trials() -> None:
    with pytest.raises(ValueError):
        paired_difference(make_results(), make_results()[:-1], "wer")


def test_interval_reflects_differences_between_speakers() -> None:
    results = [TrialResult(s, i, v, 0.0, 0.0) for s, v in (("a", 0.2), ("b", 0.8)) for i in range(50)]
    mean, low, high = summarize(results)["sim_target"]
    # 100 outputs but only 2 speakers: the interval must stay wide.
    assert mean == pytest.approx(0.5) and low == pytest.approx(0.2) and high == pytest.approx(0.8)
    assert summarize(results)["win_rate"][0] == 1.0


class LoudnessVerifier:
    def embed(self, wave: Waveform) -> np.ndarray:
        return np.array([np.abs(wave.samples).mean(), 0.1], dtype=np.float32)


class EchoTranscriber:
    def transcribe(self, wave: Waveform, language: str) -> str:
        return "a"


def test_evaluate_writes_audio_and_results(tmp_path: Path, corpus: Corpus) -> None:
    trials = build_trials(corpus.utt_ids, corpus.root, ["a", "b"])
    results = evaluate(
        trials, IdentityConverter(), FakeTts(), LoudnessVerifier(), EchoTranscriber(), "en", tmp_path / "out"
    )
    assert len(results) == len(trials) == len(list((tmp_path / "out").glob("*.wav")))
    assert all(r.sim_tts == pytest.approx(1.0) for r in results)
    assert [r.wer for r in results if r.sentence_id == 1] == [1.0, 1.0]
    assert load_results(tmp_path / "out" / "results.csv") == results
