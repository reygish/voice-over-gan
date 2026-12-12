"""One command per stage: python -m vogan.cli [common options] <command>."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import soundfile as sf
import torch

from vogan.alignment import build_pairs, preview_pair
from vogan.cache import build_cache
from vogan.corpus import SUBSET, ensure_corpus, pick_layer
from vogan.evaluation import (
    Trial,
    assert_unseen,
    build_trials,
    ceiling_similarity,
    evaluate,
    load_results,
    paired_difference,
    summarize,
)
from vogan.pitch_store import build_pitch_store
from vogan.listening import export_listening_set, summarize_ratings
from vogan.train import preset, train

STEPS = ("step2", "step3", "step3b", "step4")
SYSTEMS = ("step1", *STEPS, "knnvc", "tts")
TRAIN_CLIPS_PER_SPEAKER = 15


# Heavy models are imported only when a command needs them.
def make_content(spec: str, device: str) -> Any:
    from vogan.adapters.content import make_content_extractor

    return make_content_extractor(spec, device)


def make_speaker(device: str) -> Any:
    from vogan.adapters.speaker import EcapaEncoder

    return EcapaEncoder(device)


def make_tts(language: str, data_dir: Path, device: str) -> Any:
    from vogan.adapters.tts import KokoroTts, MmsTts

    return KokoroTts(data_dir / "kokoro") if language == "en" else MmsTts(device)


def make_vocoder(device: str) -> Any:
    from vogan.adapters.vocoding import HifiGanVocoder

    return HifiGanVocoder(device)


def make_scorers(device: str) -> tuple[Any, Any]:
    from vogan.adapters.scoring import WavLmVerifier, WhisperTranscriber

    return WavLmVerifier(device), WhisperTranscriber(device)


def _splits(args: argparse.Namespace) -> dict[str, list[str]]:
    splits = json.loads((args.configs / "splits.json").read_text())
    by_speaker: dict[str, list[str]] = defaultdict(list)
    for utt_id in splits["train"]:
        by_speaker[utt_id.split("/")[0]].append(utt_id)
    keep = set()
    for speaker, ids in by_speaker.items():
        limit = args.clips_per_speaker or len(ids)
        keep.update(random.Random(speaker).sample(ids, min(len(ids), limit)))
    splits["train"] = [utt_id for utt_id in splits["train"] if utt_id in keep]
    return splits


def _corpus(args: argparse.Namespace) -> Path:
    return args.data_dir / "libritts" / SUBSET


def _sentences(args: argparse.Namespace, language: str) -> list[str]:
    text = (args.configs / f"sentences_{language}.txt").read_text()
    return [line.strip() for line in text.splitlines() if line.strip()]


def _model_path(args: argparse.Namespace, step: str, content: str) -> Path:
    return args.run_dir / "train" / content.replace(":", "-") / step


def _eval_dir(args: argparse.Namespace, system: str) -> Path:
    return args.run_dir / "eval" / f"{args.split}-{args.language}" / system


def _trials(args: argparse.Namespace) -> list[Trial]:
    return build_trials(_splits(args)[args.split], _corpus(args), _sentences(args, args.language))


def _converter(args: argparse.Namespace, system: str, device: str) -> Any:
    from vogan.converters import GanConverter, IdentityConverter, KnnVcConverter, LegacyConverter

    if system == "tts":
        return IdentityConverter()
    if system == "knnvc":
        return KnnVcConverter(device)
    if system == "step1":
        return LegacyConverter(
            args.legacy_dir / "stage2" / "best.pt",
            args.legacy_dir / "mel_speaker_encoder.pt",
            make_vocoder(device),
            device,
        )
    if not args.content:
        raise SystemExit(f"--content is required for {system}")
    return GanConverter(
        _model_path(args, system, args.content) / "final.pt",
        make_content(args.content, device),
        make_speaker(device),
        make_vocoder(device),
        device,
    )


def prepare_data(args: argparse.Namespace, device: str) -> None:
    utt_ids = [u for ids in _splits(args).values() for u in ids]
    print(ensure_corpus(args.data_dir, utt_ids))


def _already_trained(args: argparse.Namespace) -> bool:
    """True when every training that needs this cache has finished, so it need not be rebuilt."""
    steps = args.unless_trained or []
    done = bool(steps) and all((_model_path(args, s, args.content) / "final.pt").exists() for s in steps)
    if done:
        print(f"skipped: {', '.join(steps)} already trained with {args.content}")
    return done


def choose_layer(args: argparse.Namespace, device: str) -> None:
    chosen = args.run_dir / "layer.txt"
    if chosen.exists():
        print(f"chosen layer: {chosen.read_text()} (delete {chosen} to choose again)")
        return
    tts = make_tts("en", args.data_dir, device)
    layer = pick_layer(args.layers, _splits(args)["val"], _corpus(args), tts, device, make_content)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "layer.txt").write_text(str(layer))
    print(f"chosen layer: {layer}")


def cache(args: argparse.Namespace, device: str) -> None:
    if _already_trained(args):
        return
    written = build_cache(
        _splits(args)["train"],
        _corpus(args),
        args.data_dir / "cache",
        make_content(args.content, device),
        make_speaker(device),
        pitch_dir=args.run_dir / "pitch",
    )
    print(f"cached {written} new utterances")


def pitch(args: argparse.Namespace, device: str) -> None:
    written = build_pitch_store(_splits(args)["train"], _corpus(args), args.run_dir / "pitch", args.workers)
    print(f"pitch saved for {written} new speakers in {args.run_dir / 'pitch'}")


def pairs(args: argparse.Namespace, device: str) -> None:
    if _already_trained(args):
        return
    report = build_pairs(
        _splits(args)["train"],
        _corpus(args),
        args.data_dir / "cache",
        make_tts("en", args.data_dir, device),
        make_content(args.content, device),
    )
    print(f"kept {report.kept} of {report.total} pairs, dropped {report.total - report.kept}")


def preview(args: argparse.Namespace, device: str) -> None:
    out_dir = args.run_dir / "preview"
    if (out_dir / f"{args.count}_tts_on_real_timing.wav").exists():
        print(f"Listen to the pairs in {out_dir}")
        return
    tts = make_tts("en", args.data_dir, device)
    content, vocoder = make_content(args.content, device), make_vocoder(device)
    out_dir.mkdir(parents=True, exist_ok=True)
    for number, utt_id in enumerate(_splits(args)["train"][: args.count], start=1):
        real, warped_mel = preview_pair(utt_id, _corpus(args), tts, content)
        warped = vocoder.render(warped_mel)
        sf.write(out_dir / f"{number}_real.wav", real.samples, real.sample_rate)
        sf.write(out_dir / f"{number}_tts_on_real_timing.wav", warped.samples, warped.sample_rate)
    print(f"Listen to the pairs in {out_dir}")


def check(args: argparse.Namespace, device: str) -> None:
    """Run every real model once, so a broken install shows up before hours of work."""
    from vogan.cache import extract_features

    wave = make_tts("en", args.data_dir, device).synthesize("This is a quick check.")
    print(f"English voice: {wave.duration:.1f} s")
    print(f"Indonesian voice: {make_tts('id', args.data_dir, device).synthesize('Ini hanya percobaan.').duration:.1f} s")
    content = make_content(args.content, device)
    features = extract_features(wave, content)
    print(f"content {features.content.shape}, speaker {make_speaker(device).embed(wave).shape}")
    print(f"vocoder: {make_vocoder(device).render(features.mel).duration:.1f} s")
    verifier, transcriber = make_scorers(device)
    print(f"verifier {verifier.embed(wave).shape}, heard: {transcriber.transcribe(wave, 'en')!r}")
    print("all models ran")


def run_training(args: argparse.Namespace, device: str) -> None:
    from dataclasses import replace

    config = preset(args.step, args.content)
    if args.steps:
        config = replace(config, steps=args.steps)
    out_dir = _model_path(args, args.step, args.content)
    print(train(config, _splits(args)["train"], args.data_dir / "cache", out_dir, device))


def score(args: argparse.Namespace, device: str) -> None:
    name = f"{args.system}-{args.content.replace(':', '-')}" if args.system in STEPS and args.content else args.system
    out_dir = _eval_dir(args, name)
    if (out_dir / "summary.json").exists():  # written last, so its presence means the run finished
        print(name, (out_dir / "summary.json").read_text())
        print(f"already scored; delete {out_dir} to score again")
        return
    corpus = _corpus(args)
    transcripts = [(corpus / f"{u}.normalized.txt").read_text() for u in _splits(args)["train"]]
    assert_unseen(_sentences(args, args.language), transcripts)
    converter = _converter(args, args.system, device)
    verifier, transcriber = make_scorers(device)
    trials = _trials(args)
    results = evaluate(
        trials,
        converter,
        make_tts(args.language, args.data_dir, device),
        verifier,
        transcriber,
        args.language,
        out_dir,
    )
    summary = {
        "trials": len(results),
        "ceiling_similarity": ceiling_similarity(trials, verifier),
        **{metric: dict(zip(("mean", "low", "high"), values)) for metric, values in summarize(results).items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(name, json.dumps(summary, indent=2))


def compare(args: argparse.Namespace, device: str) -> None:
    a, b = (load_results(_eval_dir(args, name) / "results.csv") for name in (args.a, args.b))
    print(f"{args.b} minus {args.a} (95% interval over speakers)")
    for metric in ("margin", "win_rate", "sim_target", "wer"):
        mean, low, high = paired_difference(a, b, metric)
        verdict = "no clear difference" if low <= 0 <= high else "clear difference"
        print(f"  {metric:11} {mean:+.3f} [{low:+.3f}, {high:+.3f}]  {verdict}")


def listening(args: argparse.Namespace, device: str) -> None:
    runs = {name: _eval_dir(args, name) for name in args.systems}
    export_listening_set(runs, _trials(args), args.run_dir / "listening")
    print(f"Give listeners the folder {args.run_dir / 'listening' / 'for_listeners'}; keep key.csv to yourself.")


def ratings(args: argparse.Namespace, device: str) -> None:
    print(json.dumps(summarize_ratings(args.sheets, args.run_dir / "listening" / "key.csv"), indent=2))


def demo(args: argparse.Namespace, device: str) -> None:
    from vogan.app import build_app
    from vogan.service import VoiceOverService

    languages = ["en", "id"] if args.indonesian else ["en"]
    tts = {code: make_tts(code, args.data_dir, device) for code in languages}
    service = VoiceOverService(tts, _converter(args, args.step, device))
    build_app(service, languages).launch(share=args.share)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vogan", description="Voice-over GAN experiment")
    parser.add_argument("--data-dir", type=Path, default=Path("/content/vogan_data"))
    parser.add_argument("--run-dir", type=Path, default=Path("/content/drive/MyDrive/vogan_run"))
    parser.add_argument("--legacy-dir", type=Path, default=Path("/content/drive/MyDrive/vc_fix_run"))
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument(
        "--clips-per-speaker",
        type=int,
        default=TRAIN_CLIPS_PER_SPEAKER,
        help="training clips kept per speaker (0 keeps all)",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, handler: Any, help_text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_text)
        sub.set_defaults(handler=handler)
        return sub

    def add_split(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--split", choices=("val", "test"), default="test")
        sub.add_argument("--language", choices=("en", "id"), default="en")

    add("prepare-data", prepare_data, "download LibriTTS")
    sub = add("pick-layer", choose_layer, "choose the XLS-R layer on validation speakers")
    sub.add_argument("--layers", type=int, nargs="+", default=[6, 9, 12, 15])
    for name, handler, help_text in (
        ("build-cache", cache, "extract training features"),
        ("build-pairs", pairs, "make matched pairs"),
    ):
        sub = add(name, handler, help_text)
        sub.add_argument("--content", required=True)
        sub.add_argument("--unless-trained", nargs="+", choices=STEPS, help="skip if these are trained")
    sub = add("build-pitch", pitch, "compute pitch once and keep it on Drive")
    sub.add_argument("--workers", type=int, help="processes (default: every CPU)")
    sub = add("preview-pairs", preview, "write a few matched pairs to listen to")
    sub.add_argument("--content", required=True)
    sub.add_argument("--count", type=int, default=5)
    add("check", check, "run every model once").add_argument("--content", default="xlsr:12")
    sub = add("train", run_training, "train step 2, 3, 3b or 4")
    sub.add_argument("--step", choices=STEPS, required=True)
    sub.add_argument("--content", required=True)
    sub.add_argument("--steps", type=int, help="override the 30,000 steps (for a quick trial run)")
    sub = add("evaluate", score, "score one system on the test set")
    sub.add_argument("--system", choices=SYSTEMS, required=True)
    sub.add_argument("--content")
    add_split(sub)
    sub = add("compare", compare, "paired difference between two scored systems")
    sub.add_argument("--a", required=True)
    sub.add_argument("--b", required=True)
    add_split(sub)
    sub = add("listening-set", listening, "export the blinded listening test")
    sub.add_argument("--systems", nargs="+", required=True)
    add_split(sub)
    add("ratings", ratings, "average filled-in listening sheets").add_argument("sheets", type=Path, nargs="+")
    sub = add("demo", demo, "launch the demo page")
    sub.add_argument("--step", choices=STEPS, default="step3")
    sub.add_argument("--content", required=True)
    sub.add_argument("--indonesian", action="store_true")
    sub.add_argument("--share", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    args.handler(args, "cuda" if torch.cuda.is_available() else "cpu")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
