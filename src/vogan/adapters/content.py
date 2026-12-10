"""Content features from a self-supervised speech model."""

import numpy as np
import torch
from torch.nn.functional import interpolate
from transformers import AutoModel, Wav2Vec2FeatureExtractor

from vogan.audio import Waveform

MODELS = {"xlsr": "facebook/wav2vec2-xls-r-300m", "hubert": "facebook/hubert-base-ls960"}
INPUT_RATE = 16000
MIN_SAMPLES = 1600


class HiddenStateExtractor:
    def __init__(self, spec: str, model_id: str, layer: int, device: str) -> None:
        self.spec = spec
        self.layer = layer
        self.device = device
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).eval().to(device)
        self.dim = int(self.model.config.hidden_size)

    @torch.no_grad()
    def extract(self, wave: Waveform, n_frames: int) -> np.ndarray:
        samples = wave.resample(INPUT_RATE).samples
        if len(samples) < MIN_SAMPLES:
            samples = np.pad(samples, (0, MIN_SAMPLES - len(samples)))
        inputs = self.processor(samples, sampling_rate=INPUT_RATE, return_tensors="pt")
        output = self.model(inputs.input_values.to(self.device), output_hidden_states=True)
        features = output.hidden_states[self.layer].transpose(1, 2)
        resized = interpolate(features, size=n_frames, mode="linear", align_corners=False)
        return resized.transpose(1, 2)[0].float().cpu().numpy()


def parse_spec(spec: str) -> tuple[str, int]:
    name, _, layer = spec.partition(":")
    if name not in MODELS or not layer.isdigit():
        raise ValueError(f"Unknown content spec {spec!r}; use xlsr:<layer> or hubert:9")
    return name, int(layer)


def make_content_extractor(spec: str, device: str) -> HiddenStateExtractor:
    name, layer = parse_spec(spec)
    return HiddenStateExtractor(spec, MODELS[name], layer, device)
