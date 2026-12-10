"""Zero-shot voice conversion inference on arbitrary source.wav and target.wav files."""

import argparse
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import AutoModel, Wav2Vec2FeatureExtractor

from data import MelNormalizer
from models import MelSpeakerEncoder, VCGenerator
from vocoder import load_hifigan_vocoder


def compute_mel_22k(wav_22k: np.ndarray) -> np.ndarray:
    S = librosa.feature.melspectrogram(
        y=wav_22k.astype(np.float32),
        sr=22050,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=80,
        fmin=0,
        fmax=8000,
        norm="slaney",
        power=1.0,
        center=True,
    )
    return np.log(np.clip(S, 1e-5, None)).astype(np.float32)


def extract_f0_vuv(wav_22k: np.ndarray, n_frames: int) -> np.ndarray:
    f0, voiced_flag, _ = librosa.pyin(
        wav_22k.astype(np.float32),
        fmin=65.0,
        fmax=500.0,
        sr=22050,
        hop_length=256,
        frame_length=1024,
    )
    vuv = voiced_flag.astype(np.float32)
    f0_clean = np.nan_to_num(f0, nan=0.0).astype(np.float32)
    log_f0 = np.zeros_like(f0_clean)
    voiced_idx = vuv > 0.5
    if voiced_idx.sum() > 1:
        lf = np.log(np.clip(f0_clean[voiced_idx], 50.0, 600.0))
        log_f0[voiced_idx] = (lf - lf.mean()) / (lf.std() + 1e-5) * 0.3
    out = np.stack([log_f0, vuv], axis=-1)  # [T, 2]
    if out.shape[0] >= n_frames:
        return out[:n_frames]
    pad = n_frames - out.shape[0]
    return np.pad(out, ((0, pad), (0, 0)), mode="edge")


@torch.no_grad()
def extract_hubert_l9(wav_16k: np.ndarray, n_frames: int, device: torch.device) -> torch.Tensor:
    model_id = "facebook/hubert-base-ls960"
    fe = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
    hubert = AutoModel.from_pretrained(model_id).eval().to(device)
    inputs = fe(wav_16k.astype(np.float32), sampling_rate=16000, return_tensors="pt")
    out = hubert(inputs.input_values.to(device), output_hidden_states=True)
    feat = out.hidden_states[9]  # [1, T_hubert, 768]
    # Resample temporal axis to match 22.05 kHz / hop 256 mel frame count
    feat_t = F.interpolate(
        feat.transpose(1, 2), size=n_frames, mode="linear", align_corners=False
    ).transpose(1, 2)
    return feat_t  # [1, n_frames, 768]


def main():
    parser = argparse.ArgumentParser(description="Zero-shot Voice Conversion inference")
    parser.add_argument("--source", type=str, required=True, help="Source speech wav (content + prosody)")
    parser.add_argument("--target", type=str, required=True, help="Target speaker reference wav (timbre)")
    parser.add_argument("--out", type=str, required=True, help="Output cloned wav path")
    parser.add_argument("--checkpoint", type=str, default="/content/vc_project/checkpoints/stage2/best.pt")
    parser.add_argument("--spk-encoder", type=str, default="/content/vc_project/checkpoints/mel_speaker_encoder.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    normalizer = MelNormalizer()

    src_wav, sr_s = sf.read(args.source)
    tgt_wav, sr_t = sf.read(args.target)
    if src_wav.ndim > 1:
        src_wav = src_wav.mean(axis=1)
    if tgt_wav.ndim > 1:
        tgt_wav = tgt_wav.mean(axis=1)

    src_22k = librosa.resample(src_wav.astype(np.float32), orig_sr=sr_s, target_sr=22050)
    src_16k = librosa.resample(src_wav.astype(np.float32), orig_sr=sr_s, target_sr=16000)
    tgt_22k = librosa.resample(tgt_wav.astype(np.float32), orig_sr=sr_t, target_sr=22050)

    src_mel = compute_mel_22k(src_22k)
    tgt_mel = compute_mel_22k(tgt_22k)
    n_frames = src_mel.shape[1]

    print(f"Extracting HuBERT-L9 & F0 for {args.source} ({n_frames} frames)...", flush=True)
    content = extract_hubert_l9(src_16k, n_frames, device)
    f0 = torch.from_numpy(extract_f0_vuv(src_22k, n_frames)).unsqueeze(0).to(device)

    spk_enc = MelSpeakerEncoder().to(device)
    spk_enc.load_state_dict(torch.load(args.spk_encoder, map_location=device, weights_only=False)["model"])
    spk_enc.eval()
    with torch.no_grad():
        tgt_mel_norm = normalizer.normalize(torch.from_numpy(tgt_mel).unsqueeze(0).to(device))
        spk_emb = spk_enc(tgt_mel_norm)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    hidden_dim = ckpt.get("model_cfg", {}).get("hidden_dim", 256)
    gen = VCGenerator(hidden_dim=hidden_dim).to(device)
    gen.load_state_dict(ckpt["gen"])
    gen.eval()
    vocoder = load_hifigan_vocoder(device)

    with torch.no_grad():
        mel_pred_norm, _ = gen(content, spk_emb, f0)
        mel_pred_raw = normalizer.denormalize(mel_pred_norm)
        wav_out = vocoder(mel_pred_raw).squeeze().cpu().numpy()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out, wav_out, 22050)
    print(f"Saved cloned voice to {args.out} ({len(wav_out)/22050:.2f}s @ 22050 Hz)", flush=True)


if __name__ == "__main__":
    main()
