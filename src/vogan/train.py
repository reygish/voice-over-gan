"""GAN training for steps 2, 3 and 4, with resume."""

import json
import os
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Literal

import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from vogan.dataset import VcDataset
from vogan.features import MelNormalizer
from vogan.losses import (
    band_stats_loss,
    cepstral_l1_loss,
    delta_mel_loss,
    feature_matching_loss,
    ralsgan_d_loss,
    ralsgan_g_loss,
    weighted_mel_l1,
)
from vogan.vendor.models import MultiBandDiscriminator, VCGenerator

WEIGHTS = {"mel": 10.0, "cep": 5.0, "delta": 2.0, "band": 1.0, "vuv": 0.5, "adv": 0.125, "fm": 2.0}
LR_GENERATOR = 4e-4
LR_DISCRIMINATOR = 2e-4
LR_FINAL = 2e-5
BETAS = (0.8, 0.99)
DISCRIMINATOR_NOISE = 0.05
GRADIENT_CLIP = 5.0
LOG_EVERY = 100


@dataclass(frozen=True)
class TrainConfig:
    content: str
    pair_fraction: float
    use_gan: bool
    steps: int = 30000
    batch_size: int = 32
    seed: int = 42
    segment_frames: int = 172
    hidden_dim: int = 192
    disc_ch: int = 64
    save_every: int = 1000
    adv_weight: float = WEIGHTS["adv"]


def preset(step: Literal["step2", "step3", "step3b", "step4"], content: str) -> TrainConfig:
    pair_fraction, use_gan, adv_weight = {
        "step2": (0.0, True, WEIGHTS["adv"]),
        "step3": (0.5, True, WEIGHTS["adv"]),
        "step3b": (0.5, True, 1.0),
        "step4": (0.5, False, WEIGHTS["adv"]),
    }[step]
    return TrainConfig(content=content, pair_fraction=pair_fraction, use_gan=use_gan, adv_weight=adv_weight)


def _save(payload: dict[str, Any], path: Path) -> None:
    partial = path.with_suffix(".part")
    torch.save(payload, partial)
    os.replace(partial, path)


def _check_same_experiment(saved: dict[str, Any], config: TrainConfig) -> None:
    ignored = {"save_every"}
    defaults = {f.name: f.default for f in fields(TrainConfig)}
    current = asdict(config)
    changed = [k for k in current if k not in ignored and saved.get(k, defaults[k]) != current[k]]
    if changed:
        raise ValueError(
            f"This folder holds a run with different settings ({', '.join(changed)}). "
            "Delete the folder to start again."
        )


def train(config: TrainConfig, utt_ids: list[str], cache_root: Path, out_dir: Path, device: str) -> Path:
    """Train to `config.steps` and return the final checkpoint. Resumes from latest.pt."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / "final.pt"
    if final.exists():
        _check_same_experiment(torch.load(final, map_location="cpu", weights_only=True)["config"], config)
        print("already trained", flush=True)
        return final
    normalizer = MelNormalizer()
    dataset = VcDataset(
        utt_ids,
        cache_root,
        config.content,
        normalizer,
        pair_fraction=config.pair_fraction,
        seed=config.seed,
        segment_frames=config.segment_frames,
    )
    first = dataset[0]

    torch.manual_seed(config.seed)
    generator = VCGenerator(
        content_dim=first["content"].shape[1],
        speaker_dim=first["speaker"].shape[0],
        hidden_dim=config.hidden_dim,
    ).to(device)
    discriminator = MultiBandDiscriminator(base_ch=config.disc_ch).to(device)
    opt_g = torch.optim.AdamW(generator.parameters(), lr=LR_GENERATOR, betas=BETAS)
    opt_d = torch.optim.AdamW(discriminator.parameters(), lr=LR_DISCRIMINATOR, betas=BETAS)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=config.steps, eta_min=LR_FINAL)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=config.steps, eta_min=LR_FINAL)
    parts = {
        "gen": generator,
        "disc": discriminator,
        "opt_g": opt_g,
        "opt_d": opt_d,
        "sched_g": sched_g,
        "sched_d": sched_d,
    }

    step = 0
    seconds = 0.0
    latest = out_dir / "latest.pt"
    if latest.exists():
        saved = torch.load(latest, map_location=device, weights_only=True)
        _check_same_experiment(saved["config"], config)
        for name, part in parts.items():
            part.load_state_dict(saved[name])
        step = saved["step"]
        seconds = float(saved.get("seconds", 0.0))
        print(f"resuming at step {step}", flush=True)
    started = time.monotonic() - seconds

    def checkpoint() -> dict[str, Any]:
        states = {name: part.state_dict() for name, part in parts.items()}
        return {**states, "step": step, "seconds": time.monotonic() - started, "config": asdict(config)}

    per_epoch = max(len(dataset) // config.batch_size, 1)
    totals: dict[str, float] = {}
    generator.train()
    discriminator.train()
    while step < config.steps:
        epoch, done = divmod(step, per_epoch)
        dataset.set_epoch(epoch)
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(config.seed + epoch))
        batches = [order[i * config.batch_size : (i + 1) * config.batch_size].tolist() for i in range(per_epoch)]
        loader = DataLoader(dataset, batch_sampler=batches[done:], num_workers=2 if device == "cuda" else 0)
        for batch in loader:
            metrics = _train_step(batch, config, parts, normalizer, device)
            step += 1
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.0) + value
            if step % LOG_EVERY == 0 or step == config.steps:
                count = step % LOG_EVERY or LOG_EVERY
                row = {"step": step, "seconds": round(time.monotonic() - started, 1)}
                row |= {k: round(v / count, 4) for k, v in totals.items()}
                print(row, flush=True)
                with open(out_dir / "history.jsonl", "a") as log:
                    log.write(json.dumps(row) + "\n")
                totals = {}
            if step % config.save_every == 0:
                _save(checkpoint(), latest)
            if step >= config.steps:
                break

    _save(checkpoint(), latest)
    _save(checkpoint(), final)
    return final


def _train_step(
    batch: dict[str, torch.Tensor],
    config: TrainConfig,
    parts: dict[str, Any],
    normalizer: MelNormalizer,
    device: str,
) -> dict[str, float]:
    generator, discriminator = parts["gen"], parts["disc"]
    content = batch["content"].to(device)
    speaker = batch["speaker"].to(device)
    f0 = batch["f0"].to(device)
    mel_raw = batch["mel_raw"].to(device)
    mel_norm = batch["mel_norm"].to(device)
    voiced = f0[:, :, 1]
    metrics: dict[str, float] = {"paired": batch["used_pair"].float().mean().item()}

    if config.use_gan:
        parts["opt_d"].zero_grad(set_to_none=True)
        with torch.no_grad():
            fake, _ = generator(content, speaker, f0)
        real_logits, _ = discriminator(mel_norm + DISCRIMINATOR_NOISE * torch.randn_like(mel_norm))
        fake_logits, _ = discriminator(fake + DISCRIMINATOR_NOISE * torch.randn_like(fake))
        d_loss, margin = ralsgan_d_loss(real_logits, fake_logits)
        d_loss.backward()
        clip_grad_norm_(discriminator.parameters(), GRADIENT_CLIP)
        parts["opt_d"].step()
        parts["sched_d"].step()
        metrics |= {"d": d_loss.item(), "margin": margin}

    parts["opt_g"].zero_grad(set_to_none=True)
    predicted, vuv = generator(content, speaker, f0)
    losses = {
        "mel": weighted_mel_l1(predicted, mel_norm, mel_raw, voiced),
        "cep": cepstral_l1_loss(normalizer.denormalize(predicted), mel_raw),
        "delta": delta_mel_loss(predicted, mel_norm),
        "band": band_stats_loss(predicted, mel_norm),
        "vuv": binary_cross_entropy_with_logits(vuv.squeeze(1), voiced),
    }
    if config.use_gan:
        with torch.no_grad():
            real_logits, real_features = discriminator(mel_norm)
        fake_logits, fake_features = discriminator(predicted)
        losses["adv"] = ralsgan_g_loss(real_logits, fake_logits)
        losses["fm"] = feature_matching_loss(real_features, fake_features)
    weights = WEIGHTS | {"adv": config.adv_weight}
    total = sum(weights[name] * loss for name, loss in losses.items())
    total.backward()
    clip_grad_norm_(generator.parameters(), GRADIENT_CLIP)
    parts["opt_g"].step()
    parts["sched_g"].step()
    return metrics | {name: loss.item() for name, loss in losses.items()}
