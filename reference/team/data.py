"""Datasets and mel normalization helpers for cached LibriTTS HuBERT-L9 features."""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import torch
from torch.utils.data import Dataset


class MelNormalizer:
    """Per-bin standardization for 80-bin log-mel spectrograms."""

    def __init__(self, stats_path: str = "/content/vc_project/mel_stats.pt"):
        stats = torch.load(stats_path, map_location="cpu", weights_only=False)
        self.mean = stats["mel_mean"].float()  # [80]
        self.std = stats["mel_std"].float()    # [80]
        self.band_ref = stats["band_energy_ref"].float()

    def normalize(self, mel: torch.Tensor) -> torch.Tensor:
        # mel: [..., 80, T]
        mean = self.mean.to(mel.device).view(*([1] * (mel.ndim - 2)), 80, 1)
        std = self.std.to(mel.device).view(*([1] * (mel.ndim - 2)), 80, 1)
        return (mel - mean) / std

    def denormalize(self, mel_norm: torch.Tensor) -> torch.Tensor:
        mean = self.mean.to(mel_norm.device).view(*([1] * (mel_norm.ndim - 2)), 80, 1)
        std = self.std.to(mel_norm.device).view(*([1] * (mel_norm.ndim - 2)), 80, 1)
        return mel_norm * std + mean


def load_splits(splits_path: str = "/content/vc_project/splits.json") -> dict:
    with open(splits_path, "r") as f:
        return json.load(f)


def normalize_f0_contour(f0: np.ndarray) -> np.ndarray:
    """Strip source-speaker absolute pitch register; keep pure relative intonation contour + v/uv."""
    out = f0.astype(np.float32).copy()
    v = out[:, 1] > 0.5
    if v.sum() > 2:
        vf = out[v, 0]
        out[v, 0] = np.clip((vf - vf.mean()) / (vf.std() + 1e-4), -3.0, 3.0)
    else:
        out[:, 0] = 0.0
    out[~v, 0] = 0.0
    return out


class CachedVCDataset(Dataset):
    """Loads cached .npz utterances with random fixed-length crops for Stage 1 & 2 training."""

    def __init__(
        self,
        file_list: List[str],
        normalizer: MelNormalizer,
        segment_frames: int = 172,
        random_crop: bool = True,
    ):
        self.files = file_list
        self.normalizer = normalizer
        self.segment_frames = segment_frames
        self.random_crop = random_crop
        self.spk_to_idx = {}
        self.spk_ids = []
        for p in self.files:
            spk = Path(p).parts[-3]
            if spk not in self.spk_to_idx:
                self.spk_to_idx[spk] = len(self.spk_to_idx)
            self.spk_ids.append(self.spk_to_idx[spk])

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        d = np.load(self.files[idx])
        mel = d["mel"].astype(np.float32)          # [80, T]
        content = d["content"].astype(np.float32)  # [T, 768]
        f0 = normalize_f0_contour(d["f0"])         # [T, 2] speaker-independent contour + v/uv
        speaker = d["speaker"].astype(np.float32)  # [512]

        T = mel.shape[1]
        seg = self.segment_frames
        if T >= seg:
            start = random.randint(0, T - seg) if self.random_crop else (T - seg) // 2
            mel = mel[:, start : start + seg]
            content = content[start : start + seg]
            f0 = f0[start : start + seg]
        else:
            pad = seg - T
            mel = np.pad(mel, ((0, 0), (0, pad)), mode="edge")
            content = np.pad(content, ((0, pad), (0, 0)), mode="edge")
            f0 = np.pad(f0, ((0, pad), (0, 0)), mode="edge")

        mel_t = torch.from_numpy(mel)
        mel_norm = self.normalizer.normalize(mel_t)
        return {
            "mel_raw": mel_t,
            "mel_norm": mel_norm,
            "content": torch.from_numpy(content),
            "f0": torch.from_numpy(f0),
            "speaker": torch.from_numpy(speaker),
            "spk_idx": torch.tensor(self.spk_ids[idx], dtype=torch.long),
        }


class PreloadedMelSpeakerDataset(Dataset):
    """RAM-cached mel + speaker dataset for ultra-fast Stage 0 speaker encoder training."""

    def __init__(
        self,
        file_list: List[str],
        normalizer: MelNormalizer,
        segment_frames: int = 172,
        max_store_frames: int = 344,
        random_crop: bool = True,
    ):
        self.normalizer = normalizer
        self.segment_frames = segment_frames
        self.random_crop = random_crop
        self.mels: List[np.ndarray] = []
        self.speakers: List[np.ndarray] = []
        self.spk_ids: List[int] = []
        spk_map: Dict[str, int] = {}

        for p in file_list:
            d = np.load(p)
            m = d["mel"]  # [80, T]
            if m.shape[1] > max_store_frames:
                s0 = (m.shape[1] - max_store_frames) // 2
                m = m[:, s0 : s0 + max_store_frames]
            self.mels.append(m.astype(np.float16))
            self.speakers.append(d["speaker"].astype(np.float32))
            spk = Path(p).parts[-3]
            if spk not in spk_map:
                spk_map[spk] = len(spk_map)
            self.spk_ids.append(spk_map[spk])

    def __len__(self) -> int:
        return len(self.mels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        mel = self.mels[idx].astype(np.float32)
        T = mel.shape[1]
        seg = self.segment_frames
        if T >= seg:
            start = random.randint(0, T - seg) if self.random_crop else (T - seg) // 2
            mel = mel[:, start : start + seg]
        else:
            mel = np.pad(mel, ((0, 0), (0, seg - T)), mode="edge")
        mel_norm = self.normalizer.normalize(torch.from_numpy(mel))
        return {
            "mel_norm": mel_norm,
            "speaker": torch.from_numpy(self.speakers[idx]),
            "spk_idx": torch.tensor(self.spk_ids[idx], dtype=torch.long),
        }
