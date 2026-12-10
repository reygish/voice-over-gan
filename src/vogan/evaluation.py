"""The test set, the scores, and statistics that respect that speakers, not outputs, are samples."""

import csv
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from jiwer import wer

from vogan.audio import load_audio
from vogan.ports import Converter, SpeakerVerifier, TextToSpeech, Transcriber

CLIP_SECONDS = (5.0, 10.0)
METRICS = ("sim_target", "sim_tts", "margin", "win_rate", "wer")


@dataclass(frozen=True)
class Trial:
    speaker: str
    reference: Path
    scoring: Path
    sentence_id: int
    sentence: str


@dataclass(frozen=True)
class TrialResult:
    speaker: str
    sentence_id: int
    sim_target: float
    sim_tts: float
    wer: float

    @property
    def margin(self) -> float:
        return self.sim_target - self.sim_tts

    @property
    def win_rate(self) -> float:
        return float(self.margin > 0)


def build_trials(utt_ids: list[str], corpus_root: Path, sentences: list[str], seed: int = 1234) -> list[Trial]:
    """One input clip and a different scoring clip per speaker, for every sentence."""
    by_speaker: dict[str, list[Path]] = defaultdict(list)
    for utt_id in sorted(utt_ids):
        by_speaker[utt_id.split("/")[0]].append(Path(corpus_root) / f"{utt_id}.wav")
    rng = random.Random(seed)
    trials: list[Trial] = []
    for speaker, clips in sorted(by_speaker.items()):
        if len(clips) < 2:
            raise ValueError(f"Speaker {speaker} needs two different recordings")
        seconds = {clip: sf.info(clip).duration for clip in clips}
        medium = [c for c in clips if CLIP_SECONDS[0] <= seconds[c] <= CLIP_SECONDS[1]]
        if len(medium) >= 2:
            reference, scoring = rng.sample(medium, 2)
        else:
            reference, scoring = sorted(clips, key=seconds.__getitem__, reverse=True)[:2]
        trials.extend(Trial(speaker, reference, scoring, i, s) for i, s in enumerate(sentences))
    return trials


def normalize_text(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s']", " ", text.lower()).split())


def assert_unseen(sentences: list[str], train_transcripts: list[str]) -> None:
    seen = [f" {normalize_text(t)} " for t in train_transcripts]
    for sentence in sentences:
        needle = f" {normalize_text(sentence)} "
        if any(needle in transcript for transcript in seen):
            raise ValueError(f"Test sentence appears in the training data: {sentence}")


def word_error_rate(expected: str, heard: str) -> float:
    return float(wer(normalize_text(expected), normalize_text(heard)))


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / (np.linalg.norm(vector) + 1e-8)


def evaluate(
    trials: list[Trial],
    converter: Converter,
    tts: TextToSpeech,
    verifier: SpeakerVerifier,
    transcriber: Transcriber,
    language: str,
    out_dir: Path,
) -> list[TrialResult]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spoken = {t.sentence_id: tts.synthesize(t.sentence) for t in trials}
    spoken_voice = {i: _unit(verifier.embed(w)) for i, w in spoken.items()}
    results: list[TrialResult] = []
    for trial in trials:
        converted = converter.convert(spoken[trial.sentence_id], load_audio(trial.reference))
        sf.write(out_dir / f"{trial.speaker}_{trial.sentence_id:02d}.wav", converted.samples, converted.sample_rate)
        voice = _unit(verifier.embed(converted))
        target = _unit(verifier.embed(load_audio(trial.scoring)))
        results.append(
            TrialResult(
                speaker=trial.speaker,
                sentence_id=trial.sentence_id,
                sim_target=float(voice @ target),
                sim_tts=float(voice @ spoken_voice[trial.sentence_id]),
                wer=word_error_rate(trial.sentence, transcriber.transcribe(converted, language)),
            )
        )
    with open(out_dir / "results.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(results[0])))
        writer.writeheader()
        writer.writerows(asdict(r) for r in results)
    return results


def load_results(path: Path) -> list[TrialResult]:
    with open(path, newline="") as handle:
        return [
            TrialResult(
                row["speaker"],
                int(row["sentence_id"]),
                float(row["sim_target"]),
                float(row["sim_tts"]),
                float(row["wer"]),
            )
            for row in csv.DictReader(handle)
        ]


def ceiling_similarity(trials: list[Trial], verifier: SpeakerVerifier) -> float:
    """How alike two real recordings of one person score: the best a conversion can hope for."""
    pairs = {t.speaker: (t.reference, t.scoring) for t in trials}
    scores = [
        float(_unit(verifier.embed(load_audio(a))) @ _unit(verifier.embed(load_audio(b))))
        for a, b in pairs.values()
    ]
    return float(np.mean(scores))


def _speaker_bootstrap(
    speakers: list[str], values: list[float], n_boot: int, seed: int
) -> tuple[float, float, float]:
    """Mean and 95% interval, resampling whole speakers."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for speaker, value in zip(speakers, values):
        grouped[speaker].append(value)
    sums = np.array([sum(v) for v in grouped.values()])
    counts = np.array([len(v) for v in grouped.values()])
    picks = np.random.default_rng(seed).integers(0, len(sums), size=(n_boot, len(sums)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(np.mean(values)), float(low), float(high)


def summarize(results: list[TrialResult], n_boot: int = 10000, seed: int = 0) -> dict[str, tuple[float, float, float]]:
    speakers = [r.speaker for r in results]
    return {m: _speaker_bootstrap(speakers, [getattr(r, m) for r in results], n_boot, seed) for m in METRICS}


def paired_difference(
    a: list[TrialResult], b: list[TrialResult], metric: str, n_boot: int = 10000, seed: int = 0
) -> tuple[float, float, float]:
    """`b` minus `a` on the same speaker and sentence."""
    first = {(r.speaker, r.sentence_id): getattr(r, metric) for r in a}
    second = {(r.speaker, r.sentence_id): getattr(r, metric) for r in b}
    if first.keys() != second.keys() or not first:
        raise ValueError("The two runs do not cover the same trials")
    keys = sorted(first)
    return _speaker_bootstrap([k[0] for k in keys], [second[k] - first[k] for k in keys], n_boot, seed)
