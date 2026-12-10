"""One-off conversion of the team's splits.json and mel_stats.pt into small committed configs."""

import json
import sys
from pathlib import Path

import torch


def utterance_id(cache_path: str) -> str:
    """Turn '.../<speaker>/<chapter>/<utterance>.npz' into '<speaker>/<chapter>/<utterance>'."""
    speaker, chapter, name = Path(cache_path).parts[-3:]
    return f"{speaker}/{chapter}/{Path(name).stem}"


def main(source_dir: Path, out_dir: Path) -> None:
    splits = json.loads((source_dir / "splits.json").read_text())
    compact = {k: [utterance_id(p) for p in splits[f"{k}_files"]] for k in ("train", "val", "test")}
    stats = torch.load(source_dir / "mel_stats.pt", map_location="cpu", weights_only=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "splits.json").write_text(json.dumps(compact, indent=0) + "\n")
    (out_dir / "mel_stats.json").write_text(
        json.dumps({"mean": stats["mel_mean"].tolist(), "std": stats["mel_std"].tolist()}) + "\n"
    )
    print({k: len(v) for k, v in compact.items()})


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
