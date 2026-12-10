"""ECAPA-TDNN speaker embeddings."""

from pathlib import Path

import numpy as np
import torch
from speechbrain.inference.speaker import EncoderClassifier

from vogan.audio import Waveform

SOURCE = "speechbrain/spkrec-ecapa-voxceleb"


class EcapaEncoder:
    dim = 192

    def __init__(self, device: str) -> None:
        self.model = EncoderClassifier.from_hparams(
            source=SOURCE,
            savedir=str(Path.home() / ".cache" / "vogan" / "ecapa"),
            run_opts={"device": device},
        )

    @torch.no_grad()
    def embed(self, wave: Waveform) -> np.ndarray:
        samples = torch.from_numpy(wave.resample(16000).samples).unsqueeze(0)
        embedding = self.model.encode_batch(samples)[0, 0]
        return torch.nn.functional.normalize(embedding, dim=0).float().cpu().numpy()
