#!/usr/bin/env python3
"""Train `luroufan-tts v4.3` studio bilingual trunk (4 voices: `luroufan_girl`, `luroufan_boy`,
`anchor_suqing`, `anchor_linxi`) warm-started from Apache-2.0 `mili-tts v0.3.0` F16 bilingual trunk.

Fixes all 5 root-cause gaps found vs `mili-tts v0.3.1`:
1. Warm-start from 100k-step studio bilingual F16 trunk (native English fluency & crisp prosody).
2. Exposure-bias-free `teacher_forcing`: linear ramp `0.5 -> 0.0` (steps 1..1200), then `0.0`.
3. Exact Mili GAN strength: `feature_matching=30.0`, `gan_scale_max=2000.0`, `gan_scale_every=1`,
   `gan_start=200`, `gan_ramp=400`, `crops=2`, `crop_samples=8192`, `vocoder_crop_frames=0`.
4. Dedicated 4-voice capacity (2 Taiwan targets + 2 pure-EN Mili anchors; ZERO Mainland Mandarin).
5. Studio-mastered `-16 LUFS` warm EQ CV25 + Qwen3-TTS EN + Mili pure-EN self-replay.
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
from luroufan_tts.acoustic.dequant import load_gguf_as_chibi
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

# 20-step cycle: 50% TW ZH (5 girl + 5 boy), 30% Qwen EN (3 girl + 3 boy), 20% Mili pure-EN anchor (2 suqing + 2 linxi)
STREAM_SCHEDULE = (
    "zh_girl", "en_girl", "zh_boy", "en_suqing", "zh_girl",
    "en_boy", "zh_boy", "en_girl", "zh_girl", "en_linxi",
    "zh_boy", "en_boy", "zh_girl", "en_suqing", "zh_boy",
    "en_girl", "zh_girl", "en_boy", "zh_boy", "en_linxi",
)


def cosine_lr(step: int, total: int, peak: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return peak * float(step + 1) / float(max(1, warmup))
    progress = min(1.0, max(0.0, float(step - warmup) / float(max(1, total - warmup))))
    return min_lr + 0.5 * (peak - min_lr) * (1.0 + math.cos(math.pi * progress))


def teacher_prob(step: int, hold: int = 0, ramp: int = 1200, start: float = 0.5, final: float = 0.0) -> float:
    if step <= hold:
        return start
    progress = min(1.0, float(step - hold) / float(max(1, ramp)))
    return start + (final - start) * progress


def expand_mili_trunk_to_4_voices(src_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Expand 2-voice Mili trunk (`suqing=0`, `linxi=1`) -> 4 voices:
    0: `luroufan_girl` (from `suqing`), 1: `luroufan_boy` (from `linxi`),
    2: `anchor_suqing` (from `suqing`), 3: `anchor_linxi` (from `linxi`)."""
    dst = {k: v.clone() for k, v in src_sd.items()}
    for key in ("voices.weight", "frame_voices.weight"):
        w = src_sd[key]
        assert w.shape[0] == 2, f"expected 2 voices in {key}, got {w.shape}"
        dst[key] = torch.stack([w[0], w[1], w[0], w[1]], dim=0).contiguous()
    return dst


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
    if not indices:
        return {}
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
    p.add_argument("--config", type=Path, default=Path("data/v4_3_studio/config.json"))
    p.add_argument("--identity", type=Path, default=Path("data/v4_3_studio/identity.json"))
    p.add_argument("--train-jsonl", type=Path, default=Path("data/v4_3_studio/annotations/train.jsonl"))
    p.add_argument("--val-jsonl", type=Path, default=Path("data/v4_3_studio/annotations/validation.jsonl"))
    p.add_argument("--mili-f16", type=Path, default=Path("assets_hf/mili-tts-bilingual/mili-tts-zh-en-v0.3.0-trunk-pn1p0-f16.gguf"))
    p.add_argument("--init-critics-state", type=Path, default=Path("runs/v4_2_bilingual_trunk/last.pt"))
    p.add_argument("--output", type=Path, default=Path("runs/v4_3_studio_bilingual"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init-model-safetensors", type=Path, default=None)
    p.add_argument("--start-step", type=int, default=0)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--save-every", type=int, default=1500)
    p.add_argument("--val-every", type=int, default=1500)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--min-lr", type=float, default=1.5e-5)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--batch-frames", type=int, default=6000)
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--vocoder-crop-frames", type=int, default=0)
    p.add_argument("--teacher-ramp", type=int, default=1200)
    p.add_argument("--gan-start", type=int, default=200)
    p.add_argument("--gan-ramp", type=int, default=400)
    p.add_argument("--feature-matching", type=float, default=30.0)
    p.add_argument("--gan-scale-max", type=float, default=2000.0)
    p.add_argument("--unvoiced-harmonic-weight", type=float, default=1.5)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()

    cfg = Config.from_dict(json.loads(args.config.read_text(encoding="utf-8")))
    identity = json.loads(args.identity.read_text(encoding="utf-8"))
    identity["input"] = zh_en_identity()
    from luroufan_tts.acoustic.config import check_identity, source as cfg_source
    check_identity({**identity, "source": cfg_source()})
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

    val_groups = {
        "val_zh_girl": [i for i, r in enumerate(val_ds.rows) if r.get("source") == "zh_tw_girl"][:32],
        "val_zh_boy": [i for i, r in enumerate(val_ds.rows) if r.get("source") == "zh_tw_boy"][:32],
        "val_en_qwen": [i for i, r in enumerate(val_ds.rows) if r.get("source") in ("en_qwen_girl", "en_qwen_boy")][:48],
        "val_en_anchor": [i for i, r in enumerate(val_ds.rows) if r.get("source") == "en_mili_anchor"][:32],
    }

    pools = {
        "zh_girl": [i for i, r in enumerate(train_ds.rows) if r.get("source") == "zh_tw_girl"],
        "zh_boy": [i for i, r in enumerate(train_ds.rows) if r.get("source") == "zh_tw_boy"],
        "en_girl": [i for i, r in enumerate(train_ds.rows) if r.get("source") == "en_qwen_girl"],
        "en_boy": [i for i, r in enumerate(train_ds.rows) if r.get("source") == "en_qwen_boy"],
        "en_suqing": [i for i, r in enumerate(train_ds.rows) if r.get("source") == "en_mili_anchor" and r["speaker"] == "anchor_suqing"],
        "en_linxi": [i for i, r in enumerate(train_ds.rows) if r.get("source") == "en_mili_anchor" and r["speaker"] == "anchor_linxi"],
    }
    for k, v in pools.items():
        assert len(v) > 0, f"Empty training stream pool: {k}"

    samplers = {
        k: BucketSampler([train_ds.lengths[i] for i in v], args.batch_frames, args.max_batch, 202743 + idx)
        for idx, (k, v) in enumerate(pools.items())
    }

    start_step = 0
    gan_state: dict = {"scale": None, "last_step": None}
    if args.resume and last_pt.is_file():
        st = torch.load(last_pt, map_location="cpu", weights_only=True)
        system.load_state_dict(st["system"])
        critics.load_state_dict(st["critics"])
        optimizer.load_state_dict(st["optimizer"])
        critic_opt.load_state_dict(st["critic_optimizer"])
        for k in samplers:
            samplers[k].load_state(st["samplers"][k])
        start_step = int(st["step"])
        gan_state = st.get("gan_state", gan_state)
        print(f"Resumed v4.3 studio bilingual trunk from step {start_step}", flush=True)
    else:
        mili_model, _ = load_gguf_as_chibi(args.mili_f16, device="cpu")
        exp_sd = expand_mili_trunk_to_4_voices(mili_model.state_dict())
        system.model.load_state_dict(exp_sd, strict=True)
        del mili_model, exp_sd
        if args.init_critics_state.is_file():
            src = torch.load(args.init_critics_state, map_location="cpu", weights_only=True)
            mel_sd = {k.removeprefix("mel_head."): v for k, v in src["system"].items() if k.startswith("mel_head.")}
            if mel_sd:
                system.mel_head.load_state_dict(mel_sd, strict=True)
            critics.load_state_dict(src["critics"], strict=True)
            del src
        if args.init_model_safetensors is not None:
            from safetensors.torch import load_file
            system.model.load_state_dict(load_file(str(args.init_model_safetensors), device="cpu"), strict=True)
        start_step = int(args.start_step)
        if start_step > 0:
            for s_idx in range(start_step):
                samplers[STREAM_SCHEDULE[s_idx % len(STREAM_SCHEDULE)]].next()
        print(
            json.dumps({
                "mili_f16": str(args.mili_f16),
                "critics_init": str(args.init_critics_state),
                "pools": {k: len(v) for k, v in pools.items()},
                "val_sizes": {k: len(v) for k, v in val_groups.items()},
                "steps": args.steps,
                "start_step": start_step,
                "batch_frames": args.batch_frames,
                "max_batch": args.max_batch,
                "vocoder_crop_frames": args.vocoder_crop_frames,
                "feature_matching": args.feature_matching,
                "gan_scale_max": args.gan_scale_max,
                "gan_start": args.gan_start,
                "teacher_ramp": args.teacher_ramp,
                "unvoiced_harmonic_weight": args.unvoiced_harmonic_weight,
                "device": args.device,
            }),
            flush=True,
        )

    recipe = {
        "gan_start": int(args.gan_start),
        "gan_ratio": 0.7,
        "gan_ramp": int(args.gan_ramp),
        "gan_scale_every": 1,
        "gan_scale_max": float(args.gan_scale_max),
        "feature_matching": float(args.feature_matching),
        "crop_samples": 8192,
        "crops": 2,
        "grad_clip": 10.0,
    }
    amp = "bf16" if args.device == "mps" else None

    if start_step == 0 or args.init_model_safetensors is not None:
        rec0: dict = {"step": start_step, "tag": "init_val" if start_step == 0 else "resume_val"}
        for vn, vidx in val_groups.items():
            rec0.update(validate_subset(system, val_ds, vidx, vn, weights, args.device, amp))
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

        tp = teacher_prob(step, hold=0, ramp=args.teacher_ramp, start=0.5, final=0.0)
        tag = STREAM_SCHEDULE[(step - 1) % len(STREAM_SCHEDULE)]
        idxs = [pools[tag][i] for i in samplers[tag].next()]

        batch = collate([train_ds[i] for i in idxs], args.device)
        optimizer.zero_grad(set_to_none=True)
        base_loss, terms, aux = system.objective(
            batch, tp, weights, random_phase=True, vocoder_crop_frames=args.vocoder_crop_frames, amp=amp, skip_input_checks=True
        )
        wave = aux["wave"]
        fake, real, index = crops(wave, aux["target_wave"], aux["wave_lengths"], recipe["crop_samples"], recipe["crops"])

        critic_opt.zero_grad(set_to_none=True)
        with autocast_ctx(batch["tokens"].device.type, amp):
            d_loss = discriminator_loss(critics(real), critics(fake.detach()))
        d_loss.backward()
        nn.utils.clip_grad_norm_(critics.parameters(), 10.0, error_if_nonfinite=True)
        critic_opt.step()

        adv_val = fm_val = gs_val = 0.0
        if step > recipe["gan_start"]:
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
                adv_val = float(adv.detach())
                fm_val = float(fm.detach())
                gs_val = float(scale.detach())
            finally:
                critics.requires_grad_(True)
        else:
            base_loss.backward()

        grad = nn.utils.clip_grad_norm_(system.parameters(), recipe["grad_clip"], error_if_nonfinite=True)
        optimizer.step()

        acc[f"mel_{tag}"] += float(terms["mel"].detach())
        cnt[tag] += 1
        acc["mel"] += float(terms["mel"].detach())
        acc["stft"] += float(terms["stft"].detach())
        if "unvoiced_harmonic" in terms:
            acc["unv"] += float(terms["unvoiced_harmonic"].detach())
        acc["d"] += float(d_loss.detach())
        acc["adv"] += adv_val
        acc["fm"] += fm_val
        acc["gs"] += gs_val
        acc["grad"] += float(grad)
        win_steps += 1

        if step == 20 or step % args.log_every == 0 or step == args.steps or step % args.val_every == 0 or step % args.save_every == 0:
            now = time.monotonic()
            rec: dict = {
                "step": step,
                "elapsed_s": round(now - t0, 1),
                "sps": round(win_steps / max(now - win_start, 1e-9), 3),
                "lr": round(g_lr, 7),
                "tp": round(tp, 3),
                "mel": round(acc["mel"] / max(1, win_steps), 4),
                "stft": round(acc["stft"] / max(1, win_steps), 4),
                "unv": round(acc["unv"] / max(1, win_steps), 4),
                "d": round(acc["d"] / max(1, win_steps), 4),
                "adv": round(acc["adv"] / max(1, win_steps), 4),
                "fm": round(acc["fm"] / max(1, win_steps), 4),
                "gs": round(acc["gs"] / max(1, win_steps), 2),
                "grad": round(acc["grad"] / max(1, win_steps), 3),
            }
            for tname in pools:
                if cnt[tname]:
                    rec[f"mel_{tname}"] = round(acc[f"mel_{tname}"] / cnt[tname], 4)
            if step % args.val_every == 0 or step == args.steps:
                for vn, vidx in val_groups.items():
                    rec.update(validate_subset(system, val_ds, vidx, vn, weights, args.device, amp))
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
                        "samplers": {k: s.state() for k, s in samplers.items()},
                        "gan_state": gan_state,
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
