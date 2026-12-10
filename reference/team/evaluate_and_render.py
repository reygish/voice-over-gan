"""Comprehensive unseen-speaker evaluation + HiFi-GAN rendering + independent WavLM-SV SECS."""

import argparse
import csv
import json
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from data import MelNormalizer, load_splits, normalize_f0_contour
from metrics import compute_band_energies, compute_mcd_db, compute_wav_voicing_and_f0
from models import MelSpeakerEncoder, VCGenerator
from vocoder import load_hifigan_vocoder


def load_wavlm_sv(device: torch.device):
    """Independent pretrained speaker verification model (microsoft/wavlm-base-plus-sv)."""
    from transformers import AutoFeatureExtractor, WavLMForXVector

    model_id = "microsoft/wavlm-base-plus-sv"
    fe = AutoFeatureExtractor.from_pretrained(model_id)
    model = WavLMForXVector.from_pretrained(model_id).eval().to(device)
    return fe, model


@torch.no_grad()
def wavlm_embed(fe, model, wav_22k: np.ndarray, device: torch.device) -> torch.Tensor:
    wav_16k = librosa.resample(wav_22k.astype(np.float32), orig_sr=22050, target_sr=16000)
    inputs = fe(wav_16k, sampling_rate=16000, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    emb = model(**inputs).embeddings
    return F.normalize(emb, p=2, dim=-1).squeeze(0).cpu()


def npz_to_wav_path(npz_path: str) -> str:
    # /content/datasets/cache/hubert-L9/train-clean-100/<spk>/<chap>/<utt>.npz
    p = Path(npz_path)
    spk, chap, utt = p.parts[-3], p.parts[-2], p.stem
    return f"/content/datasets/libritts/train-clean-100/{spk}/{chap}/{utt}.wav"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="/content/vc_project/eval_out")
    parser.add_argument("--num-pairs", type=int, default=20)
    parser.add_argument("--max-frames", type=int, default=430)
    parser.add_argument("--spk-encoder", type=str, default="/content/vc_project/checkpoints/mel_speaker_encoder.pt")
    parser.add_argument("--use-wavlm", action="store_true", help="Compute independent WavLM-SV SECS on rendered wavs")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    normalizer = MelNormalizer()
    splits = load_splits()
    pairs = splits["test_pairs"][: args.num_pairs]

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    hidden_dim = ckpt.get("model_cfg", {}).get("hidden_dim", 256)
    gen = VCGenerator(hidden_dim=hidden_dim).to(device)
    gen.load_state_dict(ckpt["gen"])
    gen.eval()

    spk_enc = MelSpeakerEncoder().to(device)
    spk_enc.load_state_dict(torch.load(args.spk_encoder, map_location=device, weights_only=False)["model"])
    spk_enc.eval()

    vocoder = load_hifigan_vocoder(device)

    fe_wlm, mod_wlm = (None, None)
    if args.use_wavlm:
        print("Loading independent speaker verifier: microsoft/wavlm-base-plus-sv ...", flush=True)
        fe_wlm, mod_wlm = load_wavlm_sv(device)

    rows = []
    for i, pair in enumerate(pairs):
        ds = np.load(pair["source"])
        dt = np.load(pair["target"])

        src_id = Path(pair["source"]).stem
        tgt_id = Path(pair["target"]).stem
        src_spk = Path(pair["source"]).parts[-3]
        tgt_spk = Path(pair["target"]).parts[-3]

        mel_src_raw = torch.from_numpy(ds["mel"][:, : args.max_frames].astype(np.float32)).unsqueeze(0).to(device)
        content = torch.from_numpy(ds["content"][: args.max_frames].astype(np.float32)).unsqueeze(0).to(device)
        f0 = torch.from_numpy(normalize_f0_contour(ds["f0"])[: args.max_frames]).unsqueeze(0).to(device)
        spk_a = torch.from_numpy(ds["speaker"].astype(np.float32)).unsqueeze(0).to(device)
        spk_b = torch.from_numpy(dt["speaker"].astype(np.float32)).unsqueeze(0).to(device)

        with torch.no_grad():
            # Self-reconstruction (A -> A)
            mel_aa_norm, _ = gen(content, spk_a, f0)
            mel_aa_raw = normalizer.denormalize(mel_aa_norm)

            # Cross-speaker conversion (A -> B)
            mel_ab_norm, _ = gen(content, spk_b, f0)
            mel_ab_raw = normalizer.denormalize(mel_ab_norm)

            # MelSpeakerEncoder SECS on converted mel
            emb_ab = spk_enc(mel_ab_norm)
            mel_secs_tgt = float((emb_ab * spk_b).sum(dim=-1).item())
            mel_secs_src = float((emb_ab * spk_a).sum(dim=-1).item())

            # Render waveforms via real HiFi-GAN 22.05 kHz vocoder
            wav_aa = vocoder(mel_aa_raw).squeeze().cpu().numpy()
            wav_ab = vocoder(mel_ab_raw).squeeze().cpu().numpy()

        # Load ground-truth source & target wavs (resampled to 22.05 kHz)
        src_wav_raw, sr_s = sf.read(npz_to_wav_path(pair["source"]))
        tgt_wav_raw, sr_t = sf.read(npz_to_wav_path(pair["target"]))
        src_wav_22 = librosa.resample(src_wav_raw.astype(np.float32), orig_sr=sr_s, target_sr=22050)[: len(wav_ab)]
        tgt_wav_22 = librosa.resample(tgt_wav_raw.astype(np.float32), orig_sr=sr_t, target_sr=22050)

        # Save audio files
        prefix = f"{i:02d}_{src_spk}_to_{tgt_spk}"
        sf.write(out_dir / f"{prefix}_source.wav", src_wav_22, 22050)
        sf.write(out_dir / f"{prefix}_target.wav", tgt_wav_22, 22050)
        sf.write(out_dir / f"{prefix}_converted.wav", wav_ab, 22050)
        sf.write(out_dir / f"{prefix}_recon.wav", wav_aa, 22050)

        # Acoustic metrics
        mcd_recon = compute_mcd_db(mel_aa_raw, mel_src_raw)
        mel_l1_recon = float(F.l1_loss(mel_aa_raw, mel_src_raw).item())
        bp = compute_band_energies(mel_aa_raw)
        br = compute_band_energies(mel_src_raw)
        v_conv = compute_wav_voicing_and_f0(wav_ab, sr=22050)
        v_real = compute_wav_voicing_and_f0(src_wav_22, sr=22050)

        # Independent WavLM-SV SECS on rendered .wav files!
        wlm_tgt, wlm_src = 0.0, 0.0
        if fe_wlm is not None:
            e_conv = wavlm_embed(fe_wlm, mod_wlm, wav_ab, device)
            e_tgt = wavlm_embed(fe_wlm, mod_wlm, tgt_wav_22, device)
            e_src = wavlm_embed(fe_wlm, mod_wlm, src_wav_22, device)
            wlm_tgt = float((e_conv * e_tgt).sum().item())
            wlm_src = float((e_conv * e_src).sum().item())

        row = {
            "pair": prefix,
            "src_utt": src_id,
            "tgt_utt": tgt_id,
            "mcd_recon_db": round(mcd_recon, 3),
            "mel_l1_recon": round(mel_l1_recon, 4),
            "band_high_ratio": round(bp["band_high"] / (br["band_high"] + 1e-9), 3),
            "voiced_conv": round(v_conv["voiced_fraction"], 4),
            "voiced_real": round(v_real["voiced_fraction"], 4),
            "f0_mean_conv": round(v_conv["f0_mean_hz"], 1),
            "f0_std_conv": round(v_conv["f0_std_st"], 2),
            "mel_secs_tgt": round(mel_secs_tgt, 4),
            "mel_secs_src": round(mel_secs_src, 4),
            "mel_secs_margin": round(mel_secs_tgt - mel_secs_src, 4),
            "wavlm_secs_tgt": round(wlm_tgt, 4),
            "wavlm_secs_src": round(wlm_src, 4),
            "wavlm_secs_margin": round(wlm_tgt - wlm_src, 4),
        }
        rows.append(row)
        print(
            f"[{i+1:02d}/{len(pairs):02d}] {prefix} | MCD={row['mcd_recon_db']:.2f} dB | "
            f"voiced={row['voiced_conv']:.2f} (real {row['voiced_real']:.2f}) | "
            f"melSECS={row['mel_secs_tgt']:.3f} vs {row['mel_secs_src']:.3f} ({row['mel_secs_margin']:+.3f}) | "
            f"WavLM={row['wavlm_secs_tgt']:.3f} vs {row['wavlm_secs_src']:.3f} ({row['wavlm_secs_margin']:+.3f})",
            flush=True,
        )

    # Save CSV + JSON summary
    with open(out_dir / "report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {}
    for k in rows[0].keys():
        if isinstance(rows[0][k], (int, float)):
            vals = [r[k] for r in rows]
            summary[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== UNSEEN TEST SUMMARY ===", flush=True)
    for k, v in summary.items():
        print(f"  {k:20s}: {v['mean']:.4f} ± {v['std']:.4f}", flush=True)


if __name__ == "__main__":
    main()
