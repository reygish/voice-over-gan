import json
from pathlib import Path

import numpy as np
import pytest

from conftest import make_corpus
from fakes import FakeContent, FakeSpeaker, FakeTts, FakeVocoder
from vogan import cli


def test_cli_rejects_unknown_step() -> None:
    with pytest.raises(SystemExit):
        cli.main(["train", "--step", "step9", "--content", "xlsr:12"])


def test_cli_help_lists_stages(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = capsys.readouterr().out
    assert all(c in out for c in ("prepare-data", "build-pairs", "train", "evaluate", "demo"))


class Verifier:
    def embed(self, wave):
        return np.array([np.abs(wave.samples).mean(), 0.1], dtype=np.float32)


class Transcriber:
    def transcribe(self, wave, language):
        return "hello"


def test_whole_experiment_runs_with_stand_in_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data, run, configs = tmp_path / "data", tmp_path / "run", tmp_path / "configs"
    corpus = make_corpus(data / "libritts" / "train-clean-100", {"u0": 1.0, "u1": 1.2}, ("tr", "va", "te"))
    configs.mkdir()
    splits = {k: [u for u in corpus.utt_ids if u.startswith(s)] for k, s in (("train", "tr"), ("val", "va"), ("test", "te"))}
    (configs / "splits.json").write_text(json.dumps(splits))
    (configs / "sentences_en.txt").write_text("hello\nfine day\n")
    monkeypatch.setattr(cli, "make_content", lambda spec, device: FakeContent(spec=spec))
    monkeypatch.setattr(cli, "make_speaker", lambda device: FakeSpeaker())
    monkeypatch.setattr(cli, "make_tts", lambda language, data_dir, device: FakeTts())
    monkeypatch.setattr(cli, "make_vocoder", lambda device: FakeVocoder())
    monkeypatch.setattr(cli, "make_scorers", lambda device: (Verifier(), Transcriber()))

    common = ["--data-dir", str(data), "--run-dir", str(run), "--configs", str(configs)]
    content = ["--content", "fake:0"]
    assert cli.main([*common, "check", *content]) == 0
    assert "all models ran" in capsys.readouterr().out
    assert cli.main([*common, "build-cache", *content]) == 0
    assert cli.main([*common, "build-pairs", *content]) == 0
    assert cli.main([*common, "preview-pairs", *content, "--count", "1"]) == 0
    assert sorted(p.name for p in (run / "preview").iterdir()) == ["1_real.wav", "1_tts_on_real_timing.wav"]
    for step in ("step2", "step3"):
        assert cli.main([*common, "train", "--step", step, *content, "--steps", "1"]) == 0
        assert cli.main([*common, "evaluate", "--system", step, *content, "--split", "test"]) == 0
    assert cli.main([*common, "evaluate", "--system", "tts", "--split", "test"]) == 0
    assert cli.main([*common, "compare", "--a", "step2-fake-0", "--b", "step3-fake-0"]) == 0
    assert cli.main([*common, "listening-set", "--systems", "step2-fake-0", "step3-fake-0"]) == 0

    summary = json.loads((run / "eval/test-en/step3-fake-0/summary.json").read_text())
    assert summary["trials"] == 2 and 0 <= summary["ceiling_similarity"] <= 1.0001
    assert "margin" in capsys.readouterr().out
    assert (run / "listening/key.csv").exists()
