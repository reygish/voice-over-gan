"""Stage 1 (Acoustic + Multi-Band RaLSGAN) & Stage 2 (Dual-Path Cross-Speaker) VC Trainer."""

import argparse
import json
import os
import time
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import CachedVCDataset, MelNormalizer, load_splits, normalize_f0_contour
from metrics import cepstral_l1_loss, compute_band_energies, compute_mcd_db
from models import MelSpeakerEncoder, MultiBandDiscriminator, VCGenerator


def multiband_ralsgan_d_loss(
    real_logits_list: List[torch.Tensor], fake_logits_list: List[torch.Tensor]
) -> Tuple[torch.Tensor, float]:
    total = torch.tensor(0.0, device=real_logits_list[0].device)
    margins = []
    for rl, fl in zip(real_logits_list, fake_logits_list):
        rm = rl.mean()
        fm = fl.mean()
        loss_d = 0.5 * (rl - fm.detach() - 1.0).pow(2).mean() + 0.5 * (fl - rm.detach() + 1.0).pow(2).mean()
        total = total + loss_d
        margins.append(float((rm - fm).item()))
    return total / len(real_logits_list), float(np.mean(margins))


def multiband_ralsgan_g_loss(
    real_logits_list: List[torch.Tensor], fake_logits_list: List[torch.Tensor]
) -> torch.Tensor:
    total = torch.tensor(0.0, device=fake_logits_list[0].device)
    for rl, fl in zip(real_logits_list, fake_logits_list):
        r = rl.detach()
        fm = fl.mean()
        loss_g = 0.5 * (r - fm + 1.0).pow(2).mean() + 0.5 * (fl - r.mean() - 1.0).pow(2).mean()
        total = total + loss_g
    return total / len(fake_logits_list)


def multiband_fm_loss(
    real_feats_list: List[List[torch.Tensor]], fake_feats_list: List[List[torch.Tensor]]
) -> torch.Tensor:
    total = torch.tensor(0.0, device=fake_feats_list[0][0].device)
    count = 0
    for rfs, ffs in zip(real_feats_list, fake_feats_list):
        for rf, ff in zip(rfs, ffs):
            total = total + F.l1_loss(ff, rf.detach())
            count += 1
    return total / max(count, 1)


def weighted_mel_l1_loss(
    mel_norm_pred: torch.Tensor,
    mel_norm_tgt: torch.Tensor,
    mel_raw_tgt: torch.Tensor,
    vuv: torch.Tensor,
) -> torch.Tensor:
    """Voiced- & low-band-weighted L1 on standardized mel (suppresses silence dominance)."""
    # Frame weights: voiced=1.5, unvoiced speech=1.0, silence=0.3
    is_voiced = (vuv > 0.5).float()                                # [B, T]
    is_silence = (mel_raw_tgt.mean(dim=1) <= -9.5).float()         # [B, T]
    frame_w = torch.where(is_voiced > 0.5, 1.5, torch.where(is_silence > 0.5, 0.3, 1.0)).unsqueeze(1)  # [B, 1, T]

    # Frequency weights: low (0:24)=1.4, mid (24:56)=1.1, high (56:80)=1.0
    freq_w = torch.ones(80, device=mel_norm_pred.device)
    freq_w[:24] = 1.4
    freq_w[24:56] = 1.1
    freq_w = freq_w.view(1, 80, 1)

    w = frame_w * freq_w
    err = (mel_norm_pred - mel_norm_tgt).abs() * w
    return err.sum() / (w.sum() + 1e-8)


def delta_mel_loss(mel_pred: torch.Tensor, mel_tgt: torch.Tensor) -> torch.Tensor:
    dp = mel_pred[:, :, 1:] - mel_pred[:, :, :-1]
    dt = mel_tgt[:, :, 1:] - mel_tgt[:, :, :-1]
    return F.l1_loss(dp, dt)


def band_stats_loss(mel_pred: torch.Tensor, mel_tgt: torch.Tensor) -> torch.Tensor:
    """Match per-band mean and std across Low (0-24), Mid (24-56), High (56-80)."""
    loss = torch.tensor(0.0, device=mel_pred.device)
    for lo, hi in [(0, 24), (24, 56), (56, 80)]:
        p = mel_pred[:, lo:hi, :]
        t = mel_tgt[:, lo:hi, :]
        loss = loss + F.l1_loss(p.mean(dim=(1, 2)), t.mean(dim=(1, 2)))
        loss = loss + F.l1_loss(p.std(dim=(1, 2)), t.std(dim=(1, 2)))
    return loss / 3.0


def frame_energy_contour_loss(mel_ab_norm: torch.Tensor, mel_a_norm: torch.Tensor) -> torch.Tensor:
    """Preserve utterance-normalized temporal energy contour during A->B conversion."""
    e_ab = mel_ab_norm.mean(dim=1)  # [B, T]
    e_a = mel_a_norm.mean(dim=1)    # [B, T]
    e_ab_n = (e_ab - e_ab.mean(dim=1, keepdim=True)) / (e_ab.std(dim=1, keepdim=True) + 1e-5)
    e_a_n = (e_a - e_a.mean(dim=1, keepdim=True)) / (e_a.std(dim=1, keepdim=True) + 1e-5)
    return F.l1_loss(e_ab_n, e_a_n)


def pick_cross_speakers(speaker: torch.Tensor, spk_idx: torch.Tensor) -> torch.Tensor:
    """Return a target speaker tensor guaranteed to differ from source speaker within the batch."""
    B = speaker.shape[0]
    perm = []
    for i in range(B):
        chosen = (i + 1) % B
        for shift in range(1, B):
            j = (i + shift) % B
            if spk_idx[j].item() != spk_idx[i].item():
                chosen = j
                break
        perm.append(chosen)
    idx_t = torch.tensor(perm, device=speaker.device, dtype=torch.long)
    return speaker[idx_t]


@torch.no_grad()
def validate(
    gen: VCGenerator,
    spk_enc: Optional[MelSpeakerEncoder],
    normalizer: MelNormalizer,
    val_fixed: List[str],
    val_pairs: List[dict],
    device: torch.device,
    max_frames: int = 344,
):
    gen.eval()
    mcds, mel_l1s = [], []
    b_pred_low, b_pred_mid, b_pred_high = [], [], []
    b_real_low, b_real_mid, b_real_high = [], [], []

    # 1. Self-reconstruction on 40 unseen-speaker utterances
    for p in val_fixed:
        d = np.load(p)
        mel_raw = torch.from_numpy(d["mel"][:, :max_frames].astype(np.float32)).unsqueeze(0).to(device)
        content = torch.from_numpy(d["content"][:max_frames].astype(np.float32)).unsqueeze(0).to(device)
        f0 = torch.from_numpy(normalize_f0_contour(d["f0"])[:max_frames]).unsqueeze(0).to(device)
        spk = torch.from_numpy(d["speaker"].astype(np.float32)).unsqueeze(0).to(device)

        mel_norm_pred, _ = gen(content, spk, f0)
        mel_raw_pred = normalizer.denormalize(mel_norm_pred)

        mcds.append(compute_mcd_db(mel_raw_pred, mel_raw))
        mel_l1s.append(float(F.l1_loss(mel_raw_pred, mel_raw).item()))

        bp = compute_band_energies(mel_raw_pred)
        br = compute_band_energies(mel_raw)
        b_pred_low.append(bp["band_low"])
        b_pred_mid.append(bp["band_mid"])
        b_pred_high.append(bp["band_high"])
        b_real_low.append(br["band_low"])
        b_real_mid.append(br["band_mid"])
        b_real_high.append(br["band_high"])

    # 2. Cross-speaker SECS on 40 unseen-speaker pairs
    secs_tgt, secs_src = [], []
    if spk_enc is not None:
        spk_enc.eval()
        for pair in val_pairs:
            ds = np.load(pair["source"])
            dt = np.load(pair["target"])
            content = torch.from_numpy(ds["content"][:max_frames].astype(np.float32)).unsqueeze(0).to(device)
            f0 = torch.from_numpy(normalize_f0_contour(ds["f0"])[:max_frames]).unsqueeze(0).to(device)
            spk_a = torch.from_numpy(ds["speaker"].astype(np.float32)).unsqueeze(0).to(device)
            spk_b = torch.from_numpy(dt["speaker"].astype(np.float32)).unsqueeze(0).to(device)

            mel_ab_norm, _ = gen(content, spk_b, f0)
            emb_ab = spk_enc(mel_ab_norm)
            secs_tgt.append(float((emb_ab * spk_b).sum(dim=-1).item()))
            secs_src.append(float((emb_ab * spk_a).sum(dim=-1).item()))

    res = {
        "val_mcd": float(np.mean(mcds)),
        "val_mel_l1": float(np.mean(mel_l1s)),
        "ratio_low": float(np.mean(b_pred_low) / (np.mean(b_real_low) + 1e-9)),
        "ratio_mid": float(np.mean(b_pred_mid) / (np.mean(b_real_mid) + 1e-9)),
        "ratio_high": float(np.mean(b_pred_high) / (np.mean(b_real_high) + 1e-9)),
        "secs_target": float(np.mean(secs_tgt)) if secs_tgt else 0.0,
        "secs_source": float(np.mean(secs_src)) if secs_src else 0.0,
    }
    res["secs_margin"] = res["secs_target"] - res["secs_source"]
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=1, choices=[1, 2])
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--max-steps-per-epoch", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--segment-frames", type=int, default=172)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--disc-ch", type=int, default=64)
    parser.add_argument("--lr-g", type=float, default=4e-4)
    parser.add_argument("--lr-d", type=float, default=2e-4)
    parser.add_argument("--lambda-mel", type=float, default=10.0)
    parser.add_argument("--lambda-cep", type=float, default=5.0)
    parser.add_argument("--lambda-delta", type=float, default=2.0)
    parser.add_argument("--lambda-band", type=float, default=1.0)
    parser.add_argument("--lambda-vuv", type=float, default=0.5)
    parser.add_argument("--lambda-adv", type=float, default=0.125)
    parser.add_argument("--lambda-fm", type=float, default=2.0)
    parser.add_argument("--lambda-spk", type=float, default=3.0)
    parser.add_argument("--lambda-contour", type=float, default=1.5)
    parser.add_argument("--d-noise", type=float, default=0.05)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--spk-encoder", type=str, default="/content/vc_project/checkpoints/mel_speaker_encoder.pt")
    parser.add_argument("--save-dir", type=str, default="/content/vc_project/checkpoints/stage1")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    normalizer = MelNormalizer()
    splits = load_splits()
    train_ds = CachedVCDataset(
        splits["train_files"], normalizer, segment_frames=args.segment_frames, random_crop=True
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=2 if torch.cuda.is_available() else 0,
    )

    model_cfg = {"hidden_dim": args.hidden_dim, "disc_ch": args.disc_ch}
    gen = VCGenerator(hidden_dim=args.hidden_dim).to(device)
    disc = MultiBandDiscriminator(base_ch=args.disc_ch).to(device)

    # Load frozen MelSpeakerEncoder (always loaded for validation SECS; used in Stage 2 training loss)
    spk_enc: Optional[MelSpeakerEncoder] = None
    if Path(args.spk_encoder).exists():
        spk_enc = MelSpeakerEncoder().to(device)
        sd_spk = torch.load(args.spk_encoder, map_location=device, weights_only=False)
        spk_enc.load_state_dict(sd_spk["model"])
        spk_enc.eval()
        for p in spk_enc.parameters():
            p.requires_grad = False
        print(f"Loaded FROZEN MelSpeakerEncoder from {args.spk_encoder} (val_cos={sd_spk['val_metrics']['cos_xtts']:.4f})", flush=True)
    elif args.stage == 2:
        raise FileNotFoundError(f"Stage 2 requires frozen MelSpeakerEncoder at {args.spk_encoder}")

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        gen.load_state_dict(ckpt["gen"])
        if "disc" in ckpt:
            disc.load_state_dict(ckpt["disc"])
        print(f"Resumed generator+discriminator from {args.resume}", flush=True)

    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr_g, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.8, 0.99))
    total_steps = args.epochs * min(len(train_loader), args.max_steps_per_epoch)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(total_steps, 1), eta_min=2e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(total_steps, 1), eta_min=2e-5)

    print(
        f"[Stage {args.stage}] device={device} | epochs={args.epochs} | steps/ep={min(len(train_loader), args.max_steps_per_epoch)} "
        f"| bs={args.batch_size} | seg={args.segment_frames} | λ_adv={args.lambda_adv} | λ_spk={args.lambda_spk if args.stage==2 else 0}",
        flush=True,
    )

    best_score = float("inf")
    history = []

    for ep in range(1, args.epochs + 1):
        gen.train()
        disc.train()
        t_ep = time.time()
        acc = {"d": 0.0, "margin": 0.0, "g": 0.0, "mel": 0.0, "cep": 0.0, "adv": 0.0, "spk": 0.0}
        n_steps = 0

        for step, batch in enumerate(train_loader, start=1):
            if step > args.max_steps_per_epoch:
                break

            mel_raw = batch["mel_raw"].to(device)
            mel_norm = batch["mel_norm"].to(device)
            content = batch["content"].to(device)
            f0 = batch["f0"].to(device)
            spk_a = batch["speaker"].to(device)
            spk_idx = batch["spk_idx"].to(device)
            vuv_tgt = f0[:, :, 1]  # [B, T]

            # ---------------- 1. Discriminator Update ----------------
            opt_d.zero_grad(set_to_none=True)
            with torch.no_grad():
                mel_aa_det, _ = gen(content, spk_a, f0)
                if args.stage == 2:
                    spk_b = pick_cross_speakers(spk_a, spk_idx)
                    mel_ab_det, _ = gen(content, spk_b, f0)
                    # Mix 50% recon + 50% cross-speaker fake so D polices both!
                    half = mel_aa_det.shape[0] // 2
                    mel_fake_d = torch.cat([mel_aa_det[:half], mel_ab_det[half:]], dim=0)
                else:
                    mel_fake_d = mel_aa_det

            noise_r = args.d_noise * torch.randn_like(mel_norm) if args.d_noise > 0 else 0.0
            noise_f = args.d_noise * torch.randn_like(mel_fake_d) if args.d_noise > 0 else 0.0
            real_logits_d, _ = disc(mel_norm + noise_r)
            fake_logits_d, _ = disc(mel_fake_d + noise_f)
            d_loss, margin = multiband_ralsgan_d_loss(real_logits_d, fake_logits_d)
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 5.0)
            opt_d.step()
            sched_d.step()

            # ---------------- 2. Generator Update ----------------
            opt_g.zero_grad(set_to_none=True)
            mel_aa_norm, vuv_aa = gen(content, spk_a, f0)
            mel_aa_raw = normalizer.denormalize(mel_aa_norm)

            loss_mel = weighted_mel_l1_loss(mel_aa_norm, mel_norm, mel_raw, vuv_tgt)
            loss_cep = cepstral_l1_loss(mel_aa_raw, mel_raw)
            loss_delta = delta_mel_loss(mel_aa_norm, mel_norm)
            loss_band = band_stats_loss(mel_aa_norm, mel_norm)
            loss_vuv = F.binary_cross_entropy_with_logits(vuv_aa.squeeze(1), vuv_tgt)

            with torch.no_grad():
                real_logits_g, real_feats_g = disc(mel_norm)
            fake_logits_aa, fake_feats_aa = disc(mel_aa_norm)
            loss_adv = multiband_ralsgan_g_loss(real_logits_g, fake_logits_aa)
            loss_fm = multiband_fm_loss(real_feats_g, fake_feats_aa)

            g_loss = (
                args.lambda_mel * loss_mel
                + args.lambda_cep * loss_cep
                + args.lambda_delta * loss_delta
                + args.lambda_band * loss_band
                + args.lambda_vuv * loss_vuv
                + args.lambda_adv * loss_adv
                + args.lambda_fm * loss_fm
            )

            loss_spk_val = 0.0
            if args.stage == 2 and spk_enc is not None:
                # Self-reconstruction speaker consistency
                emb_aa = spk_enc(mel_aa_norm)
                loss_spk_self = (1.0 - (emb_aa * spk_a).sum(dim=-1)).mean()

                # Cross-speaker conversion path (A -> B)
                spk_b = pick_cross_speakers(spk_a, spk_idx)
                mel_ab_norm, vuv_ab = gen(content, spk_b, f0)
                emb_ab = spk_enc(mel_ab_norm)
                cos_tgt = (emb_ab * spk_b).sum(dim=-1)
                cos_src = (emb_ab * spk_a).sum(dim=-1)
                loss_spk_cross = (1.0 - cos_tgt).mean()
                # Margin loss: push converted voice at least +0.25 closer to target B than source A
                loss_spk_margin = F.relu(cos_src - cos_tgt + 0.25).mean()

                # Realness guard via Multi-Band RaLSGAN on mel_AB (prevents probe exploitation!)
                fake_logits_ab, _ = disc(mel_ab_norm)
                loss_adv_ab = multiband_ralsgan_g_loss(real_logits_g, fake_logits_ab)

                # Content/timing preservation on mel_AB
                loss_contour_ab = frame_energy_contour_loss(mel_ab_norm, mel_norm)
                loss_vuv_ab = F.binary_cross_entropy_with_logits(vuv_ab.squeeze(1), vuv_tgt)

                loss_spk_total = loss_spk_cross + 1.0 * loss_spk_margin + 0.3 * loss_spk_self
                g_loss = (
                    g_loss
                    + args.lambda_spk * loss_spk_total
                    + args.lambda_adv * loss_adv_ab
                    + args.lambda_contour * loss_contour_ab
                    + args.lambda_vuv * loss_vuv_ab
                )
                loss_spk_val = float(loss_spk_cross.item())

            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), 5.0)
            opt_g.step()
            sched_g.step()

            n_steps += 1
            acc["d"] += d_loss.item()
            acc["margin"] += margin
            acc["g"] += g_loss.item()
            acc["mel"] += loss_mel.item()
            acc["cep"] += loss_cep.item()
            acc["adv"] += loss_adv.item()
            acc["spk"] += loss_spk_val

            if step % args.log_every == 0 or step == min(len(train_loader), args.max_steps_per_epoch):
                sps = n_steps / max(time.time() - t_ep, 0.1)
                print(
                    f"Ep {ep:02d} step {step:03d} ({sps:.2f} it/s) | "
                    f"D={acc['d']/n_steps:.4f} margin={acc['margin']/n_steps:+.3f} | "
                    f"mel={acc['mel']/n_steps:.3f} cep={acc['cep']/n_steps:.3f} "
                    f"adv={acc['adv']/n_steps:.3f} spk={acc['spk']/n_steps:.3f}",
                    flush=True,
                )

        # Validation on 40 unseen utterances & 40 cross-speaker pairs
        val = validate(gen, spk_enc, normalizer, splits["val_fixed"], splits["val_pairs"], device)
        dt = time.time() - t_ep
        print(
            f"==> [Ep {ep:02d}/{args.epochs:02d} DONE in {dt:.1f}s] "
            f"VAL MCD={val['val_mcd']:.3f} dB | mel_L1={val['val_mel_l1']:.4f} | "
            f"band(L/M/H)={val['ratio_low']:.2f}/{val['ratio_mid']:.2f}/{val['ratio_high']:.2f} | "
            f"UNSEEN SECS tgt={val['secs_target']:.3f} src={val['secs_source']:.3f} margin={val['secs_margin']:+.3f}",
            flush=True,
        )

        row = {"epoch": ep, "time_s": round(dt, 1), **{k: round(v / n_steps, 4) for k, v in acc.items()}, **val}
        history.append(row)

        # Checkpoint selection
        if args.stage == 1:
            score = val["val_mcd"]
        else:
            # Stage 2 balances acoustic fidelity (MCD) and timbre transfer (SECS margin)
            score = val["val_mcd"] - 15.0 * val["secs_margin"]

        payload = {"gen": gen.state_dict(), "disc": disc.state_dict(), "model_cfg": model_cfg, "epoch": ep, "val": val, "args": vars(args)}
        torch.save(payload, save_dir / "latest.pt")
        if score < best_score:
            best_score = score
            torch.save(payload, save_dir / "best.pt")
            print(f"    -> saved NEW BEST checkpoint to {save_dir / 'best.pt'} (score={score:.3f})", flush=True)

        with open(save_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

    print(f"[Stage {args.stage} COMPLETE] Best checkpoint at {save_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
