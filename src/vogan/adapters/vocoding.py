"""The team's pretrained HiFi-GAN vocoder."""

import numpy as np
import torch

from vogan.audio import Waveform
from vogan.features import SAMPLE_RATE
from vogan.vendor.vocoder import load_hifigan_vocoder


class HifiGanVocoder:
    def __init__(self, device: str) -> None:
        self.device = device
        self.model = load_hifigan_vocoder(torch.device(device))

    def render(self, mel: np.ndarray) -> Waveform:
        batch = torch.from_numpy(np.asarray(mel, dtype=np.float32)).unsqueeze(0).to(self.device)
        return Waveform(self.model(batch)[0, 0].cpu().numpy(), SAMPLE_RATE)
