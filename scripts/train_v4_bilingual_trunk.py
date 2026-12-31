#!/usr/bin/env python3
"""Train the 100-speaker ZH-EN bilingual trunk (`zh-en-l1-1`, 111 symbols, 9 pitch/stress values)
for `luroufan-tts v4`.

Warm-starts from `runs/v3_tw_base_gan/last.pt` (step 40,000, mature GAN discriminators):
- Copies rows `0..71` of `tokens.weight`, `0..5` of `stress.weight`, and `0..49` of `voices`/`frame_voices`
  verbatim (exact zero-error preservation on Taiwan Mandarin).
- Alternates 50/50 ZH/EN bucketed batches (`batch_frames=9000, max_batch=32`).
- Logs separate `val_zh_*` and `val_en_*` metrics (64 balanced clips each) every `--val-every` steps.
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

from luroufan_tts.acoustic.bilingual import ZH_EN_LAYOUT, expand_zh_state_dict_to_zh_en, zh_en_identity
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
from luroufan_tts.acoustic.train import TRAINING_FORMAT, atomic_save, read_state, save_checkpoint


def cosine_lr(step: int, total: int, peak: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return peak * float(step + 1) / float(max(1, warmup))
    progress = min(1.0, max(0.0, float(step - warmup) / float(max(1, total - warmup))))
    return min_lr + 0.5 * (peak - min_lr) * (1.0 + math.cos(math.pi * progress))


def balanced_lang_indices(ds: AnnotatedDataset, lang: str, limit: int) -> list[int]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(ds.rows):
        if r.get("lang") == lang:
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
        _, m, _ = system.objective(batch, 0.0, WEIGHTS, random_phase=False, vocoder_crop_frames=0, amp=amp)
        totals["mel"] += float(m["mel"]) * bs
        totals["stft"] += float(m["stft"]) * bs
        totals["pitch_st"] += float(m["pitch_error_semitones"]) * bs
        totals["voice"] += float(m["voicing_accuracy"]) * bs
        totals["pause"] += float(m["pause_accuracy"]) * bs
        totals["dur_err"] += float(m["duration_length_error"]) * bs
        n_tot += bs
    system.train()
    return {f"{prefix}_{k}": round(v / max(1, n_tot), 4) for k, v in totals.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("data/v4_bilingual/config.json"))
    p.add_argument("--identity", type=Path, default=Path("data/v4_bilingual/identity.json"))
    p.add_argument("--train-jsonl", type=Path, default=Path("data/v4_bilingual/annotations_mix/train.jsonl"))
    p.add_argument("--val-jsonl", type=Path, default=Path("data/v4_bilingual/annotations_mix/validation.jsonl"))
    p.add_argument("--init-state", type=Path, default=Path("runs/v3_tw_base_gan/last.pt"))
    p.add_argument("--output", type=Path, default=Path("runs/v4_bilingual_trunk"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--min-lr", type=float, default=2.5e-5)
    p.add_argument("--warmup", type=int, default=400)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()

    cfg = Config.from_dict(json.loads(args.config.read_text(encoding="utf-8")))
    identity = json.loads(args.identity.read_text(encoding="utf-8"))
    identity["input"] = zh_en_identity()

    args.output.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output / "metrics.jsonl"
    last_pt = args.output / "last.pt"

    system = TrainingSystem(cfg, input_layout=ZH_EN_LAYOUT).to(args.device)
    critics = Discriminators().to(args.device)
    optimizer = torch.optim.AdamW(system.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=0.01)
    critic_opt = torch.optim.AdamW(critics.parameters(), lr=args.lr * 0.5, betas=(0.8, 0.99), weight_decay=0.0)

    train_ds = AnnotatedDataset(args.train_jsonl, cfg, cache_max_items=3072)
    val_ds = AnnotatedDataset(args.val_jsonl, cfg, cache_max_items=256)
    val_zh_idx = balanced_lang_indices(val_ds, "zh", 64)
    val_en_idx = balanced_lang_indices(val_ds, "en", 64)

    zh_pool = [i for i, r in enumerate(train_ds.rows) if r.get("lang") == "zh"]
    en_pool = [i for i, r in enumerate(train_ds.rows) if r.get("lang") == "en"]
    zh_sampler = BucketSampler([train_ds.lengths[i] for i in zh_pool], 9000, 32, 202701)
    en_sampler = BucketSampler([train_ds.lengths[i] for i in en_pool], 9000, 32, 202702)

    start_step = 0
    if args.resume and last_pt.is_file():
        st = torch.load(last_pt, map_location="cpu", weights_only=True)
        system.load_state_dict(st["system"])
        critics.load_state_dict(st["critics"])
        optimizer.load_state_dict(st["optimizer"])
        critic_opt.load_state_dict(st["critic_optimizer"])
        zh_sampler.load_state(st["zh_sampler"])
        en_sampler.load_state(st["en_sampler"])
        start_step = int(st["step"])
        print(f"Resumed v4 bilingual trunk from step {start_step}", flush=True)
    else:
        src = read_state(args.init_state, "cpu")
        zh_model_sd = {k.removeprefix("model."): v for k, v in src["system"].items() if k.startswith("model.")}
        exp_sd = expand_zh_state_dict_to_zh_en(zh_model_sd, num_voices=len(cfg.voices), std=0.02, seed=42)
        system.model.load_state_dict(exp_sd)
        mel_sd = {k.removeprefix("mel_head."): v for k, v in src["system"].items() if k.startswith("mel_head.")}
        if mel_sd:
            system.mel_head.load_state_dict(mel_sd)
        critics.load_state_dict(src["critics"])
        del src
        print(
            json.dumps({
                "init": str(args.init_state),
                "voices": len(cfg.voices),
                "zh_train": len(zh_pool),
                "en_train": len(en_pool),
                "val_zh": len(val_zh_idx),
                "val_en": len(val_en_idx),
                "steps": args.steps,
                "device": args.device,
            }),
            flush=True,
        )

    recipe = {
        "gan_start": 0,
        "gan_ratio": 0.7,
        "gan_ramp": 400,
        "gan_scale_every": 4,
        "gan_scale_max": 100.0,
        "feature_matching": 2.0,
        "crop_samples": 12288,
        "crops": 1,
        "grad_clip": 10.0,
    }
    gan_state: dict = {"scale": None, "last_step": None}
    amp = "bf16" if args.device == "mps" else None

    if start_step == 0:
        v_zh = validate_subset(system, val_ds, val_zh_idx, "val_zh", args.device, amp=amp)
        v_en = validate_subset(system, val_ds, val_en_idx, "val_en", args.device, amp=amp)
        rec0 = {"step": 0, "tag": "init_val", **v_zh, **v_en}
        print(json.dumps(rec0), flush=True)
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec0) + "\n")

    t0 = time.monotonic()
    win_start = t0
    win_steps = 0
    acc: dict[str, float] = defaultdict(float)
    system.train()
    critics.train()

    for step in range(start_step + 1, args.steps + 1):
        g_lr = cosine_lr(step - 1, args.steps, args.lr, args.min_lr, args.warmup)
        c_lr = cosine_lr(step - 1, args.steps, args.lr * 0.5, args.min_lr * 0.5, 1)
        for pg in optimizer.param_groups:
            pg["lr"] = g_lr
        for pg in critic_opt.param_groups:
            pg["lr"] = c_lr

        # 50/50 language-balanced alternation (odd = ZH, even = EN)
        if step % 2 == 1:
            idxs = [zh_pool[i] for i in zh_sampler.next()]
            lang_tag = "zh"
        else:
            idxs = [en_pool[i] for i in en_sampler.next()]
            lang_tag = "en"

        batch = collate([train_ds[i] for i in idxs], args.device)
        optimizer.zero_grad(set_to_none=True)
        base_loss, terms, aux = system.objective(
            batch, 0.5, WEIGHTS, random_phase=True, vocoder_crop_frames=96, amp=amp, skip_input_checks=True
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

        acc[f"mel_{lang_tag}"] += float(terms["mel"].detach())
        acc["mel"] += float(terms["mel"].detach())
        acc["stft"] += float(terms["stft"].detach())
        acc["d"] += float(d_loss.detach())
        acc["adv"] += float(adv.detach())
        acc["fm"] += float(fm.detach())
        acc["gs"] += float(scale.detach())
        acc["grad"] += float(grad)
        win_steps += 1

        if step % args.log_every == 0 or step % args.val_every == 0 or step % args.save_every == 0 or step == args.steps:
            now = time.monotonic()
            sps = win_steps / max(now - win_start, 1e-9)
            half = max(1, win_steps // 2)
            rec = {
                "step": step,
                "elapsed_s": round(now - t0, 1),
                "sps": round(sps, 3),
                "lr": round(g_lr, 7),
                "mel": round(acc["mel"] / win_steps, 4),
                "mel_zh": round(acc["mel_zh"] / half, 4),
                "mel_en": round(acc["mel_en"] / max(1, win_steps - half), 4),
                "stft": round(acc["stft"] / win_steps, 4),
                "d": round(acc["d"] / win_steps, 4),
                "adv": round(acc["adv"] / win_steps, 4),
                "fm": round(acc["fm"] / win_steps, 4),
                "gs": round(acc["gs"] / win_steps, 3),
                "grad": round(acc["grad"] / win_steps, 3),
            }
            if step % args.val_every == 0 or step == args.steps:
                rec.update(validate_subset(system, val_ds, val_zh_idx, "val_zh", args.device, amp=amp))
                rec.update(validate_subset(system, val_ds, val_en_idx, "val_en", args.device, amp=amp))
            if step % args.save_every == 0 or step == args.steps:
                save_checkpoint(args.output / f"step_{step:06d}", system.model, identity, step)
                atomic_save(
                    {
                        "format": TRAINING_FORMAT,
                        "step": step,
                        "config": cfg.to_dict(),
                        "input": zh_en_identity(),
                        "system": {k: v.detach().cpu() for k, v in system.state_dict().items()},
                        "critics": {k: v.detach().cpu() for k, v in critics.state_dict().items()},
                        "optimizer": optimizer.state_dict(),
                        "critic_optimizer": critic_opt.state_dict(),
                        "zh_sampler": zh_sampler.state(),
                        "en_sampler": en_sampler.state(),
                    },
                    last_pt,
                )
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            acc = defaultdict(float)
            win_steps = 0
            win_start = now


if __name__ == "__main__":
    main()
