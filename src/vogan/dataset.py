"""Training items. Real and matched-pair items differ only in where the content comes from."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from vogan.cache import cache_path
from vogan.features import MelNormalizer


class VcDataset(Dataset):
    def __init__(
        self,
        utt_ids: list[str],
        root: Path,
        spec: str,
        normalizer: MelNormalizer,
        pair_fraction: float,
        seed: int,
        segment_frames: int = 172,
    ) -> None:
        self.utt_ids = list(utt_ids)
        self.paths = [cache_path(root, spec, utt_id) for utt_id in self.utt_ids]
        self.normalizer = normalizer
        self.pair_fraction = pair_fraction
        self.seed = seed
        self.segment_frames = segment_frames
        self.epoch = 0
        self.by_speaker: dict[str, list[int]] = defaultdict(list)
        for index, utt_id in enumerate(self.utt_ids):
            self.by_speaker[utt_id.split("/")[0]].append(index)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.utt_ids)

    def _random(self, index: int, stream: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, self.epoch, index, stream])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | bool]:
        crop = self._random(index, 0)
        others = [i for i in self.by_speaker[self.utt_ids[index].split("/")[0]] if i != index]
        reference = int(crop.choice(others)) if others else index
        with np.load(self.paths[reference]) as data:
            speaker = data["speaker"].astype(np.float32)

        with np.load(self.paths[index]) as data:
            use_pair = (
                self.pair_fraction > 0
                and "pair_ok" in data.files
                and bool(data["pair_ok"])
                and self._random(index, 1).random() < self.pair_fraction
            )
            content = data["tts_content" if use_pair else "content"].astype(np.float32)
            f0 = data["f0"].astype(np.float32)
            mel = data["mel"].astype(np.float32)

        length, segment = mel.shape[1], self.segment_frames
        start = int(crop.integers(0, length - segment + 1)) if length > segment else 0
        content, f0 = content[start : start + segment], f0[start : start + segment]
        mel = mel[:, start : start + segment]
        pad = segment - mel.shape[1]
        if pad > 0:
            content = np.pad(content, ((0, pad), (0, 0)), mode="edge")
            f0 = np.pad(f0, ((0, pad), (0, 0)), mode="edge")
            mel = np.pad(mel, ((0, 0), (0, pad)), mode="edge")

        mel_raw = torch.from_numpy(mel)
        return {
            "content": torch.from_numpy(content),
            "f0": torch.from_numpy(f0),
            "mel_raw": mel_raw,
            "mel_norm": self.normalizer.normalize(mel_raw),
            "speaker": torch.from_numpy(speaker),
            "used_pair": bool(use_pair),
        }
