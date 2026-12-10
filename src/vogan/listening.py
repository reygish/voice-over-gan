"""A blinded listening test: listeners never see which system made a clip."""

import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

from vogan.evaluation import Trial

QUESTIONS = ("likeness", "naturalness")


def export_listening_set(
    runs: dict[str, Path], trials: list[Trial], out_dir: Path, n_trials: int = 10, seed: int = 0
) -> None:
    """Write `for_listeners/` (clips and a blank sheet) and, outside it, `key.csv`."""
    rng = random.Random(seed)
    chosen = rng.sample(trials, min(n_trials, len(trials)))
    items = [(run, trial) for run in sorted(runs) for trial in chosen]
    rng.shuffle(items)
    out_dir = Path(out_dir)
    shared = out_dir / "for_listeners"
    shared.mkdir(parents=True, exist_ok=True)
    names = [f"clip_{i:03d}" for i in range(1, len(items) + 1)]
    for name, (run, trial) in zip(names, items):
        source = Path(runs[run]) / f"{trial.speaker}_{trial.sentence_id:02d}.wav"
        shutil.copyfile(source, shared / f"{name}.wav")
        shutil.copyfile(trial.scoring, shared / f"{name}_target.wav")
    with open(shared / "sheet.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["clip", *QUESTIONS])
        writer.writerows([name, "", ""] for name in names)
    with open(out_dir / "key.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["clip", "run"])
        writer.writerows([name, run] for name, (run, _) in zip(names, items))


def summarize_ratings(sheets: list[Path], key: Path) -> dict[str, dict[str, float]]:
    """Average each question per run over all filled-in sheets."""
    with open(key, newline="") as handle:
        run_of = {row["clip"]: row["run"] for row in csv.DictReader(handle)}
    scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for sheet in sheets:
        with open(sheet, newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                for question in QUESTIONS:
                    answer = (row.get(question) or "").strip()
                    if not answer:
                        continue
                    value = float(answer)
                    if not 1 <= value <= 5:
                        raise ValueError(f"{Path(sheet).name} {row['clip']}: ratings go from 1 to 5")
                    scores[run_of[row["clip"]]][question].append(value)
    return {
        run: {question: sum(values) / len(values) for question, values in answers.items()}
        for run, answers in scores.items()
    }
