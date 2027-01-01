#!/usr/bin/env python3
"""Train `luroufan-tts v4.2` bilingual trunk (100 speakers, `#1` English word boundaries,
14-obstruent `unvoiced_harmonic = 1.5`, 3-stream balanced sampling):

- Warm-starts from `runs/v4_bilingual_trunk/last.pt` (step 12,000, mature GAN discriminators).
- 3-stream sampling ratio (20-step cycle = 8 ZH + 7 LibriTTS-R EN + 5 Qwen3-TTS same-speaker modern EN):
  - `40%` Taiwan CV25 ZH (all 50 TW speakers, with `luroufan_girl` & `tw_spk_02` 3x upsampled)
  - `35%` LibriTTS-R EN (50 EN speakers, WITH `#1` word boundaries)
  - `25%` Qwen3-TTS same-speaker modern EN (`luroufan_girl` & `tw_spk_02`, WITH `#1` word boundaries)
- Validates separately on `val_zh_*`, `val_en_libri_*`, and `val_en_qwen_*` every 2,000 steps.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import torch
from torch import nn

from luroufan_tts.acoustic.bilingual import ZH_EN_LAYOUT, zh_en_identity
from luroufan_tts.acoustic.config import Config
from luroufan_tts.acoustic.data import AnnotatedDataset, BucketSampler, collate
from luroufan_tts.acoustic.losses import (
    WEIGHTS,
    Discriminators,
    TrainingSystem,
    autocast_ctx,
    crops,
    discriminator_loss,
    generator_gan_loss,
    resolve_gan_scale,
)
from luroufan_tts.acoustic.train import TRAINING_FORMAT, atomic_save, save_checkpoint

STREAM_SCHEDULE = (
    "zh", "qwen", "libri", "zh", "libri",
    "zh", "qwen", "libri", "zh", "libri",
    "zh", "qwen", "libri", "zh", "qwen",
    "zh", "libri", "zh", "qwen", "libri",
)  # 8 zh (40%), 7 libri (35%), 5 qwen (25%)


def cosine_lr(step: int, total: int, peak: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return peak * float(step + 1) / float(max(1, warmup))
    progress = min(1.0, max(0.0, float(step - warmup) / float(max(1, total - warmup))))
    return min_lr + 0.5 * (peak - min_lr) * (1.0 + math.cos(math.pi * progress))


def balanced_source_indices(ds: AnnotatedDataset, source: str, limit: int) -> list[int]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(ds.rows):
        if r.get("source") == source:
            groups[r["speaker"]].append(i)
    selected: list[int] = []
    for off in range(limit):
        for spk in sorted(groups):
            if off < len(groups[spk]):
                selected.append(groups[spk][off])
                if len(selected) >= limit:
                    return selected
    return selected


@torch.no_grad()
def validate_subset(
    system: TrainingSystem,
    ds: AnnotatedDataset,
    indices: list[int],
    prefix: str,
    weights: dict,
    device: str,
    amp: str | None = "bf16",
    batch_size: int = 8,
) -> dict[str, float]:
    system.eval()
    order = sorted(indices, key=lambda i: ds.lengths[i])
    totals: dict[str, float] = defaultdict(float)
    n_tot = 0
    for s in range(0, len(order), batch_size):
        batch = collate([ds[i] for i in order[s : s + batch_size]], device)
        bs = len(batch["frame_lengths"])
        _, m, _ = system.objective(batch, 0.0, weights, random_phase=False, vocoder_crop_frames=0, amp=amp)
        totals["mel"] += float(m["mel"]) * bs
        totals["stft"] += float(m["stft"]) * bs
        totals["pitch_st"] += float(m["pitch_error_semitones"]) * bs
        totals["voice"] += float(m["voicing_accuracy"]) * bs
        totals["dur_err"] += float(m["duration_length_error"]) * bs
        if "unvoiced_harmonic" in m:
            totals["unv"] += float(m["unvoiced_harmonic"]) * bs
        n_tot += bs
    system.train()
    return {f"{prefix}_{k}": round(v / max(1, n_tot), 4) for k, v in totals.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("data/v4_2_bilingual/config.json"))
    p.add_argument("--identity", type=Path, default=Path("data/v4_2_bilingual/identity.json"))
    p.add_argument("--train-jsonl", type=Path, default=Path("data/v4_2_bilingual/annotations_mix/train.jsonl"))
    p.add_argument("--val-jsonl", type=Path, default=Path("data/v4_2_bilingual/annotations_mix/validation.jsonl"))
    p.add_argument("--init-state", type=Path, default=Path("runs/v4_bilingual_trunk/last.pt"))
    p.add_argument("--init-model-safetensors", type=Path, default=None)
    p.add_argument("--start-step", type=int, default=0)
    p.add_argument("--output", type=Path, default=Path("runs/v4_2_bilingual_trunk"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=40)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--unvoiced-harmonic-weight", type=float, default=1.5)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()

    cfg = Config.from_dict(json.loads(args.config.read_text(encoding="utf-8")))
    identity = json.loads(args.identity.read_text(encoding="utf-8"))
    identity["input"] = zh_en_identity()
    weights = {**WEIGHTS, "unvoiced_harmonic": float(args.unvoiced_harmonic_weight)}

    args.output.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output / "metrics.jsonl"
    last_pt = args.output / "last.pt"

    system = TrainingSystem(cfg, input_layout=ZH_EN_LAYOUT).to(args.device)
    critics = Discriminators().to(args.device)
    optimizer = torch.optim.AdamW(system.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=0.01)
    critic_opt = torch.optim.AdamW(critics.parameters(), lr=args.lr * 0.5, betas=(0.8, 0.99), weight_decay=0.0)

    train_ds = AnnotatedDataset(args.train_jsonl, cfg, cache_max_items=3072)
    val_ds = AnnotatedDataset(args.val_jsonl, cfg, cache_max_items=512)

    val_zh_idx = balanced_source_indices(val_ds, "zh_cv25", 48)
    val_libri_idx = balanced_source_indices(val_ds, "en_libritts", 48)
    val_qwen_idx = balanced_source_indices(val_ds, "en_qwen_tw", 48)

    # 3x upsample luroufan_girl and tw_spk_02 inside ZH stream so both target voices stay razor sharp
    zh_pool: list[int] = []
    for i, r in enumerate(train_ds.rows):
        if r.get("source") == "zh_cv25":
            reps = 3 if r["speaker"] in ("luroufan_girl", "tw_spk_02") else 1
            zh_pool.extend([i] * reps)
    libri_pool = [i for i, r in enumerate(train_ds.rows) if r.get("source") == "en_libritts"]
    qwen_pool = [i for i, r in enumerate(train_ds.rows) if r.get("source") == "en_qwen_tw"]

    zh_sampler = BucketSampler([train_ds.lengths[i] for i in zh_pool], 9000, 32, 202711)
    libri_sampler = BucketSampler([train_ds.lengths[i] for i in libri_pool], 9000, 32, 202712)
    qwen_sampler = BucketSampler([train_ds.lengths[i] for i in qwen_pool], 9000, 32, 202713)

    start_step = 0
    if args.resume and last_pt.is_file():
        st = torch.load(last_pt, map_location="cpu", weights_only=True)
        system.load_state_dict(st["system"])
        critics.load_state_dict(st["critics"])
        optimizer.load_state_dict(st["optimizer"])
        critic_opt.load_state_dict(st["critic_optimizer"])
        zh_sampler.load_state(st["zh_sampler"])
        libri_sampler.load_state(st["libri_sampler"])
        qwen_sampler.load_state(st["qwen_sampler"])
        start_step = int(st["step"])
        print(f"Resumed v4.2 bilingual trunk from step {start_step}", flush=True)
    else:
        src = torch.load(args.init_state, map_location="cpu", weights_only=True)
        system.load_state_dict(src["system"], strict=True)
        critics.load_state_dict(src["critics"], strict=True)
        del src
        if args.init_model_safetensors is not None:
            from safetensors.torch import load_file
            model_sd = load_file(str(args.init_model_safetensors), device="cpu")
            system.model.load_state_dict(model_sd, strict=True)
            del model_sd
        start_step = int(args.start_step)
        if start_step > 0:
            for s_idx in range(start_step):
                tag = STREAM_SCHEDULE[s_idx % len(STREAM_SCHEDULE)]
                if tag == "zh":
                    zh_sampler.next()
                elif tag == "libri":
                    libri_sampler.next()
                else:
                    qwen_sampler.next()
        print(
            json.dumps({
                "init": str(args.init_state),
                "init_model_safetensors": str(args.init_model_safetensors) if args.init_model_safetensors else None,
                "start_step": start_step,
                "zh_pool": len(zh_pool),
                "libri_pool": len(libri_pool),
                "qwen_pool": len(qwen_pool),
                "val_zh": len(val_zh_idx),
                "val_libri": len(val_libri_idx),
                "val_qwen": len(val_qwen_idx),
                "unvoiced_harmonic_weight": args.unvoiced_harmonic_weight,
                "steps": args.steps,
                "device": args.device,
            }),
            flush=True,
        )

    recipe = {
        "gan_start": 0,
        "gan_ratio": 0.7,
        "gan_ramp": 300,
        "gan_scale_every": 4,
        "gan_scale_max": 100.0,
        "feature_matching": 2.0,
        "crop_samples": 12288,
        "crops": 1,
        "grad_clip": 10.0,
    }
    gan_state: dict = {"scale": None, "last_step": None}
    amp = "bf16" if args.device == "mps" else None

    if start_step == 0 or args.init_model_safetensors is not None:
        rec0 = {
            "step": start_step,
            "tag": "init_val" if start_step == 0 else "resume_val",
            **validate_subset(system, val_ds, val_zh_idx, "val_zh", weights, args.device, amp),
            **validate_subset(system, val_ds, val_libri_idx, "val_libri", weights, args.device, amp),
            **validate_subset(system, val_ds, val_qwen_idx, "val_qwen", weights, args.device, amp),
        }
        print(json.dumps(rec0), flush=True)
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec0) + "\n")

    t0 = time.monotonic()
    win_start = t0
    win_steps = 0
    acc: dict[str, float] = defaultdict(float)
    cnt: dict[str, int] = defaultdict(int)
    system.train()
    critics.train()

    for step in range(start_step + 1, args.steps + 1):
        g_lr = cosine_lr(step - 1, args.steps, args.lr, args.min_lr, args.warmup)
        c_lr = cosine_lr(step - 1, args.steps, args.lr * 0.5, args.min_lr * 0.5, 1)
        for pg in optimizer.param_groups:
            pg["lr"] = g_lr
        for pg in critic_opt.param_groups:
            pg["lr"] = c_lr

        tag = STREAM_SCHEDULE[(step - 1) % len(STREAM_SCHEDULE)]
        if tag == "zh":
            idxs = [zh_pool[i] for i in zh_sampler.next()]
        elif tag == "libri":
            idxs = [libri_pool[i] for i in libri_sampler.next()]
        else:
            idxs = [qwen_pool[i] for i in qwen_sampler.next()]

        batch = collate([train_ds[i] for i in idxs], args.device)
        optimizer.zero_grad(set_to_none=True)
        base_loss, terms, aux = system.objective(
            batch, 0.5, weights, random_phase=True, vocoder_crop_frames=96, amp=amp, skip_input_checks=True
        )
        wave = aux["wave"]
        fake, real, index = crops(wave, aux["target_wave"], aux["wave_lengths"], recipe["crop_samples"], recipe["crops"])
        critic_opt.zero_grad(set_to_none=True)
        with autocast_ctx(batch["tokens"].device.type, amp):
            d_loss = discriminator_loss(critics(real), critics(fake.detach()))
        d_loss.backward()
        nn.utils.clip_grad_norm_(critics.parameters(), 10.0, error_if_nonfinite=True)
        critic_opt.step()

        critics.requires_grad_(False)
        try:
            with autocast_ctx(batch["tokens"].device.type, amp):
                with torch.no_grad():
                    real_feats = critics(real)
                adv, fm = generator_gan_loss(real_feats, critics(fake))
            gan = adv + recipe["feature_matching"] * fm
            scale = resolve_gan_scale(aux["reconstruction"], gan, wave, index, step, recipe, gan_state)
            total = base_loss + scale * gan
            total.backward()
        finally:
            critics.requires_grad_(True)

        grad = nn.utils.clip_grad_norm_(system.parameters(), recipe["grad_clip"], error_if_nonfinite=True)
        optimizer.step()

        acc[f"mel_{tag}"] += float(terms["mel"].detach())
        cnt[tag] += 1
        acc["mel"] += float(terms["mel"].detach())
        acc["stft"] += float(terms["stft"].detach())
        if "unvoiced_harmonic" in terms:
            acc["unv"] += float(terms["unvoiced_harmonic"].detach())
        acc["d"] += float(d_loss.detach())
        acc["adv"] += float(adv.detach())
        acc["fm"] += float(fm.detach())
        acc["grad"] += float(grad)
        win_steps += 1

        if step % args.log_every == 0 or step == args.steps or step % args.val_every == 0 or step % args.save_every == 0:
            now = time.monotonic()
            rec: dict = {
                "step": step,
                "elapsed_s": round(now - t0, 1),
                "sps": round(win_steps / max(now - win_start, 1e-9), 3),
                "lr": round(g_lr, 7),
                "mel": round(acc["mel"] / max(1, win_steps), 4),
                "stft": round(acc["stft"] / max(1, win_steps), 4),
                "unv": round(acc["unv"] / max(1, win_steps), 4),
                "d": round(acc["d"] / max(1, win_steps), 4),
                "adv": round(acc["adv"] / max(1, win_steps), 4),
                "fm": round(acc["fm"] / max(1, win_steps), 4),
            }
            for tname in ("zh", "libri", "qwen"):
                if cnt[tname]:
                    rec[f"mel_{tname}"] = round(acc[f"mel_{tname}"] / cnt[tname], 4)
            if step % args.val_every == 0 or step == args.steps:
                rec.update(validate_subset(system, val_ds, val_zh_idx, "val_zh", weights, args.device, amp))
                rec.update(validate_subset(system, val_ds, val_libri_idx, "val_libri", weights, args.device, amp))
                rec.update(validate_subset(system, val_ds, val_qwen_idx, "val_qwen", weights, args.device, amp))
            if step % args.save_every == 0 or step == args.steps:
                save_checkpoint(args.output / f"step_{step:06d}", system.model, identity, step)
                atomic_save(
                    {
                        "format": TRAINING_FORMAT,
                        "step": step,
                        "input": identity["input"],
                        "system": system.state_dict(),
                        "critics": critics.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "critic_optimizer": critic_opt.state_dict(),
                        "zh_sampler": zh_sampler.state(),
                        "libri_sampler": libri_sampler.state(),
                        "qwen_sampler": qwen_sampler.state(),
                    },
                    last_pt,
                )
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            acc = defaultdict(float)
            cnt = defaultdict(int)
            win_steps = 0
            win_start = now


if __name__ == "__main__":
    main()
