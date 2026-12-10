"""Every system that is compared: ours, the team's current model, and the reference points."""

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from vogan.audio import Waveform
from vogan.cache import extract_features, prepare_wave
from vogan.features import MelNormalizer, compute_mel
from vogan.ports import ContentExtractor, SpeakerEncoder, Vocoder
from vogan.vendor.models import MelSpeakerEncoder, VCGenerator


def load_checkpoint(path: Path, device: str) -> dict[str, Any]:
    """Load without running arbitrary pickled code; only NumPy scalars are additionally allowed."""
    numpy_core = getattr(np, "_core", None) or np.core
    numpy_scalars = [numpy_core.multiarray.scalar, np.dtype, type(np.dtype("float64")), type(np.dtype("float32"))]
    with torch.serialization.safe_globals(numpy_scalars):
        return torch.load(path, map_location=device, weights_only=True)


def _convert(
    generator: VCGenerator,
    source: Waveform,
    embedding: torch.Tensor,
    content: ContentExtractor,
    vocoder: Vocoder,
    normalizer: MelNormalizer,
    device: str,
) -> Waveform:
    features = extract_features(source, content)
    with torch.no_grad():
        mel, _ = generator(
            torch.from_numpy(features.content.astype(np.float32)).unsqueeze(0).to(device),
            embedding,
            torch.from_numpy(features.f0).unsqueeze(0).to(device),
        )
    return vocoder.render(normalizer.denormalize(mel)[0].cpu().numpy())


class GanConverter:
    def __init__(
        self,
        checkpoint: Path,
        content: ContentExtractor,
        speaker: SpeakerEncoder,
        vocoder: Vocoder,
        device: str,
    ) -> None:
        saved = load_checkpoint(checkpoint, device)
        trained_on = saved["config"]["content"]
        if trained_on != content.spec:
            raise ValueError(f"Checkpoint was trained on content {trained_on}, not {content.spec}")
        self.generator = VCGenerator(
            content_dim=content.dim, speaker_dim=speaker.dim, hidden_dim=saved["config"]["hidden_dim"]
        ).to(device)
        self.generator.load_state_dict(saved["gen"])
        self.generator.eval()
        self.content, self.speaker, self.vocoder, self.device = content, speaker, vocoder, device
        self.normalizer = MelNormalizer()

    def convert(self, source: Waveform, reference: Waveform) -> Waveform:
        voice = self.speaker.embed(prepare_wave(reference))
        embedding = torch.from_numpy(voice.astype(np.float32)).unsqueeze(0).to(self.device)
        return _convert(
            self.generator, source, embedding, self.content, self.vocoder, self.normalizer, self.device
        )


class LegacyConverter:
    """Step 1: the team's current stage 2 model with the pitch-scale fix."""

    def __init__(
        self,
        checkpoint: Path,
        speaker_checkpoint: Path,
        vocoder: Vocoder,
        device: str,
        content: ContentExtractor | None = None,
    ) -> None:
        if content is None:
            from vogan.adapters.content import make_content_extractor

            content = make_content_extractor("hubert:9", device)
        saved = load_checkpoint(checkpoint, device)
        hidden_dim = saved.get("model_cfg", {}).get("hidden_dim", 192)
        self.generator = VCGenerator(content_dim=content.dim, hidden_dim=hidden_dim).to(device)
        self.generator.load_state_dict(saved["gen"])
        self.generator.eval()
        self.speaker = MelSpeakerEncoder().to(device)
        self.speaker.load_state_dict(load_checkpoint(speaker_checkpoint, device)["model"])
        self.speaker.eval()
        self.content, self.vocoder, self.device = content, vocoder, device
        self.normalizer = MelNormalizer()

    def convert(self, source: Waveform, reference: Waveform) -> Waveform:
        mel = torch.from_numpy(compute_mel(prepare_wave(reference))).unsqueeze(0).to(self.device)
        with torch.no_grad():
            embedding = self.speaker(self.normalizer.normalize(mel))
        return _convert(
            self.generator, source, embedding, self.content, self.vocoder, self.normalizer, self.device
        )


class IdentityConverter:
    """The unchanged TTS voice."""

    def convert(self, source: Waveform, reference: Waveform) -> Waveform:
        return source


class KnnVcConverter:
    """kNN-VC, a published method that needs no training. Runs code from github.com/bshall/knn-vc."""

    def __init__(self, device: str) -> None:
        self.model = torch.hub.load(
            "bshall/knn-vc", "knn_vc", prematched=True, trust_repo=True, pretrained=True, device=device
        )

    def convert(self, source: Waveform, reference: Waveform) -> Waveform:
        with tempfile.TemporaryDirectory() as folder:
            paths = {name: str(Path(folder) / f"{name}.wav") for name in ("source", "reference")}
            for name, wave in (("source", source), ("reference", reference)):
                sf.write(paths[name], wave.resample(16000).samples, 16000)
            query = self.model.get_features(paths["source"])
            matching = self.model.get_matching_set([paths["reference"]])
            out = self.model.match(query, matching, topk=4)
        return Waveform(out.cpu().numpy().astype(np.float32), 16000)
