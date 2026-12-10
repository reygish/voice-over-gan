"""The fixed text-to-speech voices."""

import os
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch

from vogan.audio import Waveform

KOKORO_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
KOKORO_FILES = ("kokoro-v1.0.onnx", "voices-v1.0.bin")
INDONESIAN_MODEL = "facebook/mms-tts-ind"


def _download(name: str, directory: Path) -> Path:
    target = directory / name
    if not target.exists():
        directory.mkdir(parents=True, exist_ok=True)
        partial = directory / f"{name}.part"
        urlretrieve(f"{KOKORO_RELEASE}/{name}", partial)
        os.replace(partial, target)
    return target


class KokoroTts:
    """English. The voice must stay the same for all data and all inference."""

    def __init__(self, model_dir: Path, voice: str = "af_heart") -> None:
        from kokoro_onnx import Kokoro

        model, voices = (_download(name, Path(model_dir)) for name in KOKORO_FILES)
        self.engine = Kokoro(str(model), str(voices))
        self.voice = voice

    def synthesize(self, text: str) -> Waveform:
        samples, sample_rate = self.engine.create(text, voice=self.voice, speed=1.0, lang="en-us")
        return Waveform(np.asarray(samples, dtype=np.float32), int(sample_rate))


class MmsTts:
    """Indonesian (non-commercial licence). Seeded, because the model is stochastic."""

    def __init__(self, device: str, seed: int = 42) -> None:
        from transformers import AutoTokenizer, VitsModel

        self.tokenizer = AutoTokenizer.from_pretrained(INDONESIAN_MODEL)
        self.model = VitsModel.from_pretrained(INDONESIAN_MODEL).eval().to(device)
        self.device = device
        self.seed = seed

    @torch.no_grad()
    def synthesize(self, text: str) -> Waveform:
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        with torch.random.fork_rng():
            torch.manual_seed(self.seed)
            waveform = self.model(**inputs).waveform[0]
        return Waveform(waveform.float().cpu().numpy(), int(self.model.config.sampling_rate))
