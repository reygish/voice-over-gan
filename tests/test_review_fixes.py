import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

import vogan.train as training
from conftest import BuiltCache, make_corpus
from fakes import FakeContent, FakeSpeaker, FakeTts, FakeVocoder, tone
from test_cli import Transcriber, Verifier
from test_train import tiny
from vogan import cli
from vogan.audio import Waveform


def test_finished_training_does_not_need_its_cache(cache: BuiltCache, tmp_path: Path) -> None:
    final = training.train(tiny(), cache.corpus.utt_ids, cache.root, tmp_path / "run", "cpu")
    again = training.train(tiny(), cache.corpus.utt_ids, tmp_path / "gone", tmp_path / "run", "cpu")
    assert again == final


def test_run_with_another_step_count_is_refused(cache: BuiltCache, tmp_path: Path) -> None:
    training.train(tiny(steps=2), cache.corpus.utt_ids, cache.root, tmp_path / "run", "cpu")
    with pytest.raises(ValueError, match="steps"):
        training.train(tiny(steps=4), cache.corpus.utt_ids, cache.root, tmp_path / "run", "cpu")


def test_interrupted_training_resumes(
    cache: BuiltCache, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_step, calls = training._train_step, []

    def dies_on_third(*args: Any) -> dict[str, float]:
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real_step(*args)

    monkeypatch.setattr(training, "_train_step", dies_on_third)
    with pytest.raises(KeyboardInterrupt):
        training.train(tiny(), cache.corpus.utt_ids, cache.root, tmp_path / "run", "cpu")
    final = training.train(tiny(), cache.corpus.utt_ids, cache.root, tmp_path / "run", "cpu")
    assert torch.load(final, weights_only=True)["step"] == 4 and len(calls) == 5


def test_rerunning_commands_skips_finished_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data, run, configs = tmp_path / "data", tmp_path / "run", tmp_path / "configs"
    corpus = make_corpus(data / "libritts" / "train-clean-100", {"u0": 1.0, "u1": 1.2}, ("tr", "va", "te"))
    configs.mkdir()
    splits = {
        k: [u for u in corpus.utt_ids if u.startswith(s)]
        for k, s in (("train", "tr"), ("val", "va"), ("test", "te"))
    }
    (configs / "splits.json").write_text(json.dumps(splits))
    (configs / "sentences_en.txt").write_text("hello\n")
    monkeypatch.setattr(cli, "make_content", lambda spec, device: FakeContent(spec=spec))
    monkeypatch.setattr(cli, "make_speaker", lambda device: FakeSpeaker())
    monkeypatch.setattr(cli, "make_tts", lambda *a: FakeTts())
    monkeypatch.setattr(cli, "make_vocoder", lambda device: FakeVocoder())
    monkeypatch.setattr(cli, "make_scorers", lambda device: (Verifier(), Transcriber()))
    common = ["--data-dir", str(data), "--run-dir", str(run), "--configs", str(configs)]
    content = ["--content", "fake:0"]
    commands = [
        ["build-cache", *content, "--unless-trained", "step2"],
        ["train", "--step", "step2", *content, "--steps", "1"],
        ["evaluate", "--system", "step2", *content],
        ["preview-pairs", *content, "--count", "1"],
    ]
    for command in commands:
        assert cli.main([*common, *command]) == 0
    run.mkdir(exist_ok=True)
    (run / "layer.txt").write_text("9")

    def no_models(*_: Any) -> None:
        raise AssertionError("finished work must not load models again")

    for name in ("make_content", "make_speaker", "make_tts", "make_vocoder", "make_scorers"):
        monkeypatch.setattr(cli, name, no_models)
    for command in (commands[0], commands[2], commands[3], ["pick-layer"]):
        assert cli.main([*common, *command]) == 0


def test_knnvc_gets_tensors_not_files(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []

    class Model:
        def get_features(self, audio: Any) -> Any:
            seen.append(audio)
            return audio

        def get_matching_set(self, audios: list[Any]) -> Any:
            seen.extend(audios)
            return audios

        def match(self, query: Any, matching: Any, topk: int) -> torch.Tensor:
            return torch.zeros(16000)

    monkeypatch.setattr(torch.hub, "load", lambda *a, **k: Model())
    from vogan.converters import KnnVcConverter

    out = KnnVcConverter("cpu").convert(Waveform(tone(1), 22050), Waveform(tone(2), 22050))
    assert out.sample_rate == 16000
    assert all(isinstance(a, torch.Tensor) for a in seen)
    assert [a.shape for a in seen] == [(1, 16000), (1, 32000)]


def test_whisper_uses_the_feature_extractor_directly() -> None:
    from vogan.adapters.scoring import WhisperTranscriber

    transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
    transcriber.device = "cpu"
    transcriber.processor = SimpleNamespace(
        feature_extractor=lambda samples, **_: SimpleNamespace(input_features=torch.zeros(1, 80, 10)),
        batch_decode=lambda ids, **_: ["hello"],
    )
    transcriber.model = SimpleNamespace(generate=lambda features, **_: np.zeros((1, 1)))
    assert transcriber.transcribe(Waveform(tone(1), 16000), "en") == "hello"
