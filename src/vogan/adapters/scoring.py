"""Models used only to score results."""

import numpy as np
import torch
from transformers import (
    AutoFeatureExtractor,
    WavLMForXVector,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from vogan.audio import Waveform

VERIFIER = "microsoft/wavlm-base-plus-sv"
RECOGNISER = "openai/whisper-small"


class WavLmVerifier:
    def __init__(self, device: str) -> None:
        self.processor = AutoFeatureExtractor.from_pretrained(VERIFIER)
        self.model = WavLMForXVector.from_pretrained(VERIFIER).eval().to(device)
        self.device = device

    @torch.no_grad()
    def embed(self, wave: Waveform) -> np.ndarray:
        inputs = self.processor(wave.resample(16000).samples, sampling_rate=16000, return_tensors="pt")
        embedding = self.model(**inputs.to(self.device)).embeddings[0]
        return torch.nn.functional.normalize(embedding, dim=0).cpu().numpy()


class WhisperTranscriber:
    def __init__(self, device: str) -> None:
        self.processor = WhisperProcessor.from_pretrained(RECOGNISER)
        self.model = WhisperForConditionalGeneration.from_pretrained(RECOGNISER).eval().to(device)
        self.device = device

    @torch.no_grad()
    def transcribe(self, wave: Waveform, language: str) -> str:
        # The feature extractor directly: processor signatures differ between transformers versions.
        inputs = self.processor.feature_extractor(
            wave.resample(16000).samples, sampling_rate=16000, return_tensors="pt"
        )
        ids = self.model.generate(inputs.input_features.to(self.device), language=language, task="transcribe")
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0]
