#!/usr/bin/env python3
"""400-step 2-bit QAT + FP32 teacher distillation on 50/50 ZH/EN for `luroufan-tts v4` bilingual trunk."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time

import torch
from safetensors.numpy import load_file
from torch import nn

from luroufan_tts.acoustic import config as checkpoint
from luroufan_tts.acoustic.bilingual import ZH_EN_LAYOUT
from luroufan_tts.acoustic.data import AnnotatedDataset, BucketSampler, collate
from luroufan_tts.acoustic.losses import (
    SEMITONES,
    WEIGHTS,
    Discriminators,
    TrainingSystem,
    autocast_ctx,
    crops,
    discriminator_loss,
    generator_gan_loss,
    masked_mean,
    resolve_gan_scale,
)
from luroufan_tts.acoustic.model import ChibiTTS
from luroufan_tts.acoustic.train import read_state, save_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_v3_1_qat import attach_fake_quant, cosine_lr, forward_with_internals
from train_v4_bilingual_trunk import balanced_lang_indices


def export_master_model_zh_en(student_model: ChibiTTS, cfg, device: str = "cpu") -> ChibiTTS:
    """Build a clean un-parametrized `zh-en-l1-1` ChibiTTS holding current FP32 master weights."""
    from torch.nn.utils import parametrize

    clean = ChibiTTS(cfg, input_layout=ZH_EN_LAYOUT).to(device)
    dst = {}
    for name, mod in student_model.named_modules():
        if parametrize.is_parametrized(mod, "weight"):
            dst[f"{name}.weight"] = mod.parametrizations.weight.original.detach().to(device, dtype=torch.float32).clone()
    for k, v in student_model.state_dict().items():
        if ".parametrizations." in k:
            continue
        if k not in dst:
            dst[k] = v.detach().to(device).clone()
    clean.load_state_dict(dst)
    return clean


@torch.no_grad()
def validate_lang(student: TrainingSystem, ds: AnnotatedDataset, indices: list[int], prefix: str, device: str, amp: str | None) -> dict:
    student.eval()
    order = sorted(indices, key=lambda i: ds.lengths[i])
    totals = defaultdict(float)
    n_tot = 0
    for start in range(0, len(order), 4):
        batch = collate([ds[i] for i in order[start : start + 4]], device)
        n = len(batch["frame_lengths"])
        _, terms, aux = forward_with_internals(student, batch, amp=amp, vocoder_crop_frames=0, random_phase=False)
        totals["mel"] += float(terms["mel"]) * n
        totals["stft"] += float(terms["stft"]) * n
        totals["pitch_st"] += float(
            SEMITONES * masked_mean((aux["prediction"][..., 0] - aux["target_prosody"][..., 0]).abs(), aux["sung"])
        ) * n
        totals["voice"] += float(
            masked_mean(((aux["prediction"][..., 1] > 0) == aux["target_prosody"][..., 1].bool()).float(), aux["frame_mask"])
        ) * n
        n_tot += n
    student.train()
    return {f"{prefix}_{k}": round(v / max(n_tot, 1), 4) for k, v in totals.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-ckpt", type=Path, default=Path("runs/v4_bilingual_trunk/step_012000"))
    p.add_argument("--last-pt", type=Path, default=Path("runs/v4_bilingual_trunk/last.pt"))
    p.add_argument("--plan-json", type=Path, default=Path("outputs/v4/repack_plan_v4.json"))
    p.add_argument("--train-jsonl", type=Path, default=Path("data/v4_bilingual/annotations_mix/train.jsonl"))
    p.add_argument("--val-jsonl", type=Path, default=Path("data/v4_bilingual/annotations_mix/validation.jsonl"))
    p.add_argument("--output", type=Path, default=Path("runs/v4_trunk_qat"))
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--save-every", type=int, default=400)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--min-lr", type=float, default=5e-6)
    p.add_argument("--critic-lr", type=float, default=2.5e-5)
    p.add_argument("--warmup", type=int, default=40)
    p.add_argument("--distill-weight", type=float, default=1.0)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()

    cfg, identity = checkpoint.read(args.base_ckpt)
    plan = json.loads(args.plan_json.read_text(encoding="utf-8"))
    q4_tensors = set(plan["q4_tensors"])

    raw_model = {k: torch.from_numpy(v) for k, v in load_file(str(args.base_ckpt / "model.safetensors")).items()}
    pt_state = torch.load(args.last_pt, map_location="cpu", weights_only=True)

    teacher = ChibiTTS(cfg, input_layout=ZH_EN_LAYOUT).to(args.device)
    teacher.load_state_dict(raw_model)
    teacher.eval()
    for prm in teacher.parameters():
        prm.requires_grad_(False)

    student = TrainingSystem(cfg, input_layout=ZH_EN_LAYOUT).to(args.device)
    student.model.load_state_dict(raw_model)
    mel_head_sd = {k.removeprefix("mel_head."): v for k, v in pt_state["system"].items() if k.startswith("mel_head.")}
    if mel_head_sd:
        student.mel_head.load_state_dict(mel_head_sd)

    critics = Discriminators().to(args.device)
    critics.load_state_dict(pt_state["critics"])
    del pt_state

    attached = attach_fake_quant(student.model, q4_tensors)
    print(
        json.dumps({
            "attached_total": len(attached),
            "q4_count": sum(1 for v in attached.values() if v == "q4"),
            "q2_count": sum(1 for v in attached.values() if v == "q2"),
            "q4_tensors": sorted(k for k, v in attached.items() if v == "q4"),
            "steps": args.steps,
            "device": args.device,
        }),
        flush=True,
    )

    train_ds = AnnotatedDataset(args.train_jsonl, cfg, cache_max_items=2048)
    val_ds = AnnotatedDataset(args.val_jsonl, cfg, cache_max_items=256)
    val_zh_idx = balanced_lang_indices(val_ds, "zh", 48)
    val_en_idx = balanced_lang_indices(val_ds, "en", 48)

    zh_pool = [i for i, r in enumerate(train_ds.rows) if r.get("lang") == "zh"]
    en_pool = [i for i, r in enumerate(train_ds.rows) if r.get("lang") == "en"]
    zh_sampler = BucketSampler([train_ds.lengths[i] for i in zh_pool], 9000, 32, 202703)
    en_sampler = BucketSampler([train_ds.lengths[i] for i in en_pool], 9000, 32, 202704)

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=0.01)
    critic_opt = torch.optim.AdamW(critics.parameters(), lr=args.critic_lr, betas=(0.8, 0.99), weight_decay=0.0)

    recipe = {
        "gan_start": 0,
        "gan_ratio": 0.7,
        "gan_ramp": 0,
        "gan_scale_every": 4,
        "gan_scale_max": 100.0,
        "feature_matching": 2.0,
        "crop_samples": 12288,
        "crops": 1,
        "grad_clip": 5.0,
    }
    gan_state: dict = {"scale": None, "last_step": None}
    amp = "bf16" if args.device == "mps" else None

    args.output.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output / "metrics.jsonl"

    v0 = {
        "step": 0,
        "tag": "qat_init_val",
        **validate_lang(student, val_ds, val_zh_idx, "val_zh", args.device, amp),
        **validate_lang(student, val_ds, val_en_idx, "val_en", args.device, amp),
    }
    print(json.dumps(v0), flush=True)
    with metrics_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(v0) + "\n")

    t0 = time.monotonic()
    win_start = t0
    win_steps = 0
    acc: dict[str, float] = defaultdict(float)
    student.train()
    critics.train()

    for step in range(1, args.steps + 1):
        g_lr = cosine_lr(step - 1, args.steps, args.lr, args.min_lr, args.warmup)
        c_lr = cosine_lr(step - 1, args.steps, args.critic_lr, args.min_lr * 0.5, 1)
        for pg in optimizer.param_groups:
            pg["lr"] = g_lr
        for pg in critic_opt.param_groups:
            pg["lr"] = c_lr

        if step % 2 == 1:
            idxs = [zh_pool[i] for i in zh_sampler.next()]
        else:
            idxs = [en_pool[i] for i in en_sampler.next()]

        batch = collate([train_ds[i] for i in idxs], args.device)
        optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            with autocast_ctx(batch["tokens"].device.type, amp):
                t_hidden, t_tmask = teacher.encode(batch["tokens"], batch["stress"], batch["token_lengths"], batch["voices"])
                t_frames, t_fmask, _ = teacher.expand(t_hidden, batch["durations"], t_tmask, batch["voices"])
                t_ph, t_pred = teacher.predict_prosody(t_frames, t_fmask)
                t_cond = teacher.hard_prosody(t_pred.float()).to(t_ph.dtype)
                t_ac = teacher.decode(t_ph, t_cond, t_fmask)

        base_loss, terms, aux = forward_with_internals(student, batch, amp=amp, vocoder_crop_frames=96, random_phase=True)
        distill_ac = masked_mean((aux["acoustic"].float() - t_ac.float()).abs().mean(-1), aux["frame_mask"])
        distill_pr = masked_mean((aux["prediction"].float() - t_pred.float()).abs().mean(-1), aux["frame_mask"])
        distill_loss = 0.5 * distill_ac + 0.5 * distill_pr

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
            total = base_loss + args.distill_weight * distill_loss + scale * gan
            total.backward()
        finally:
            critics.requires_grad_(True)

        grad = nn.utils.clip_grad_norm_(student.parameters(), recipe["grad_clip"], error_if_nonfinite=True)
        optimizer.step()

        acc["mel"] += float(terms["mel"].detach())
        acc["stft"] += float(terms["stft"].detach())
        acc["distill"] += float(distill_loss.detach())
        acc["d"] += float(d_loss.detach())
        acc["adv"] += float(adv.detach())
        acc["fm"] += float(fm.detach())
        acc["gs"] += float(scale.detach())
        acc["grad"] += float(grad)
        win_steps += 1

        if step % 20 == 0 or step == args.steps or step % args.save_every == 0:
            now = time.monotonic()
            sps = win_steps / max(now - win_start, 1e-9)
            rec = {
                "step": step,
                "elapsed_s": round(now - t0, 1),
                "sps": round(sps, 3),
                "lr": g_lr,
                **{k: round(v / win_steps, 4) for k, v in acc.items()},
            }
            if step in (200, args.steps) or step % args.save_every == 0:
                rec.update(validate_lang(student, val_ds, val_zh_idx, "val_zh", args.device, amp))
                rec.update(validate_lang(student, val_ds, val_en_idx, "val_en", args.device, amp))
            if step % args.save_every == 0 or step == args.steps:
                clean = export_master_model_zh_en(student.model, cfg, device="cpu")
                save_checkpoint(args.output / f"step_{step:06d}", clean, identity, 12000 + step)
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            acc = defaultdict(float)
            win_steps = 0
            win_start = now


if __name__ == "__main__":
    main()
