import csv
from pathlib import Path

import pytest
import soundfile as sf

from conftest import Corpus
from fakes import tone
from vogan.evaluation import Trial, build_trials
from vogan.listening import export_listening_set, summarize_ratings


def make_runs(root: Path, trials: list[Trial]) -> dict[str, Path]:
    runs = {name: root / name for name in ("step2", "step3")}
    for folder in runs.values():
        folder.mkdir(parents=True)
        for trial in trials:
            sf.write(folder / f"{trial.speaker}_{trial.sentence_id:02d}.wav", tone(0.2), 22050)
    return runs


def test_listening_set_hides_the_run(tmp_path: Path, corpus: Corpus) -> None:
    trials = build_trials(corpus.utt_ids, corpus.root, ["a", "b"])
    export_listening_set(make_runs(tmp_path / "runs", trials), trials, tmp_path / "set", n_trials=2)
    shared = tmp_path / "set" / "for_listeners"
    names = [p.name for p in shared.iterdir()]
    assert len([n for n in names if n.endswith(".wav")]) == 8
    assert not any("step" in n for n in names) and "key.csv" not in names
    assert "step" not in (shared / "sheet.csv").read_text()
    assert (tmp_path / "set" / "key.csv").exists()


def test_ratings_are_averaged_per_run(tmp_path: Path) -> None:
    (tmp_path / "key.csv").write_text("clip,run\nclip_001,step2\nclip_002,step3\n")
    for name, likeness in (("ann.csv", 2), ("bo.csv", 4)):
        with open(tmp_path / name, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerows([["clip", "likeness", "naturalness"], ["clip_001", likeness, 3], ["clip_002", 5, ""]])
    summary = summarize_ratings([tmp_path / "ann.csv", tmp_path / "bo.csv"], tmp_path / "key.csv")
    assert summary["step2"] == {"likeness": 3.0, "naturalness": 3.0}
    assert summary["step3"] == {"likeness": 5.0}


def test_rating_outside_scale_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "key.csv").write_text("clip,run\nclip_001,step2\n")
    (tmp_path / "a.csv").write_text("clip,likeness,naturalness\nclip_001,9,3\n")
    with pytest.raises(ValueError, match="1 to 5"):
        summarize_ratings([tmp_path / "a.csv"], tmp_path / "key.csv")
