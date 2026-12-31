#!/usr/bin/env python3
"""2-bit QAT + FP32 teacher distillation for luroufan-tts v3.1 (<= 1.63 MiB target).

Uses `torch.nn.utils.parametrize` STE fake-quantization matching `export_gguf.py` exactly:
- `q4_tensors` from `repack_plan.json` -> Block-32 asymmetric Q4_1 STE
- remaining quantized tensors -> 3-iter Block-32 Gaussian Lloyd-Max Q2_LM STE
  (Conv1d `duration.conv1/2` transposed `[out, in, 3] -> [out, 3, in]` before blocking)

Trains student with standard TTS losses + mature GAN discriminators + FP32 teacher
distillation (`0.5 * L1(acoustic_hidden) + 0.5 * L1(prosody_pred)`).
Saves clean un-parametrized FP32 master weights to `step_000400` and `step_000800`.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from safetensors.numpy import load_file
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from luroufan_tts.acoustic import config as checkpoint
from luroufan_tts.acoustic.data import AnnotatedDataset, BucketSampler, collate
from luroufan_tts.acoustic.export_gguf import CONVOLUTIONS, MATRICES, Q2_LM_CODEBOOK
from luroufan_tts.acoustic.losses import (
    SEMITONES,
    WEIGHTS,
    Discriminators,
    TrainingSystem,
    autocast_ctx,
    crop_vocoder_inputs,
    crops,
    discriminator_loss,
    generator_gan_loss,
    masked_mean,
    masked_std,
    resolve_gan_scale,
)
from luroufan_tts.acoustic.model import ChibiTTS
from luroufan_tts.acoustic.train import balanced_indices, read_state, save_checkpoint

BLOCK = 32


class FakeQ2LM(nn.Module):
    def __init__(self, is_conv1d: bool = False, iters: int = 3):
        super().__init__()
        self.is_conv1d = is_conv1d
        self.iters = iters
        self.register_buffer("cb", torch.tensor(Q2_LM_CODEBOOK, dtype=torch.float32), persistent=False)

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        w = weight.float()
        orig_shape = w.shape
        if self.is_conv1d:
            # [out, in, 3] -> [out, 3, in] -> reshape(-1, 32)
            w_blk = w.permute(0, 2, 1).contiguous().view(-1, BLOCK)
        else:
            w_blk = w.contiguous().view(-1, BLOCK)

        with torch.no_grad():
            scale = w_blk.square().mean(dim=1, keepdim=True).sqrt()
            scale = scale.to(torch.float16).float()
            cb = self.cb.view(1, 1, 4)
            for _ in range(self.iters):
                levels = cb * scale.unsqueeze(-1)
                idx = (w_blk.unsqueeze(-1) - levels).abs().argmin(dim=-1)
                c = self.cb[idx]
                denom = c.square().sum(dim=1, keepdim=True)
                numer = (w_blk * c).sum(dim=1, keepdim=True)
                new_scale = torch.where(denom > 1e-12, numer / denom.clamp_min(1e-12), torch.zeros_like(denom))
                scale = new_scale.to(torch.float16).float()
            levels = cb * scale.unsqueeze(-1)
            idx = (w_blk.unsqueeze(-1) - levels).abs().argmin(dim=-1)
            q_blk = self.cb[idx] * scale

        if self.is_conv1d:
            q = q_blk.view(orig_shape[0], orig_shape[2], orig_shape[1]).permute(0, 2, 1).contiguous()
        else:
            q = q_blk.view(orig_shape)
        # Straight-through estimator
        return (w + (q - w).detach()).to(weight.dtype)


class FakeQ41(nn.Module):
    def __init__(self, is_conv1d: bool = False):
        super().__init__()
        self.is_conv1d = is_conv1d

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        w = weight.float()
        orig_shape = w.shape
        if self.is_conv1d:
            w_blk = w.permute(0, 2, 1).contiguous().view(-1, BLOCK)
        else:
            w_blk = w.contiguous().view(-1, BLOCK)

        with torch.no_grad():
            low = w_blk.min(dim=1, keepdim=True).values
            high = w_blk.max(dim=1, keepdim=True).values
            m = low.to(torch.float16).float()
            d = ((high - low) / 15.0).to(torch.float16).float()
            safe_d = torch.where(d > 0, d, torch.ones_like(d))
            vals = torch.round((w_blk - m) / safe_d).clamp(0, 15)
            q_blk = torch.where(d > 0, m + vals * d, m)

        if self.is_conv1d:
            q = q_blk.view(orig_shape[0], orig_shape[2], orig_shape[1]).permute(0, 2, 1).contiguous()
        else:
            q = q_blk.view(orig_shape)
        return (w + (q - w).detach()).to(weight.dtype)


def attach_fake_quant(model: ChibiTTS, q4_tensors: set[str]) -> dict[str, str]:
    attached: dict[str, str] = {}
    for name, mod in model.named_modules():
        w_name = f"{name}.weight"
        if w_name == "tokens.weight" and isinstance(mod, nn.Embedding):
            p = FakeQ41(is_conv1d=False) if w_name in q4_tensors else FakeQ2LM(is_conv1d=False)
            parametrize.register_parametrization(mod, "weight", p.to(mod.weight.device))
            attached[w_name] = "q4" if w_name in q4_tensors else "q2"
        elif w_name in CONVOLUTIONS and isinstance(mod, nn.Conv1d):
            p = FakeQ41(is_conv1d=True) if w_name in q4_tensors else FakeQ2LM(is_conv1d=True)
            parametrize.register_parametrization(mod, "weight", p.to(mod.weight.device))
            attached[w_name] = "q4" if w_name in q4_tensors else "q2"
        elif w_name.endswith(MATRICES) and isinstance(mod, nn.Linear):
            p = FakeQ41(is_conv1d=False) if w_name in q4_tensors else FakeQ2LM(is_conv1d=False)
            parametrize.register_parametrization(mod, "weight", p.to(mod.weight.device))
            attached[w_name] = "q4" if w_name in q4_tensors else "q2"
    return attached


def export_master_model(student_model: ChibiTTS, cfg, device: str = "cpu") -> ChibiTTS:
    """Build a clean un-parametrized ChibiTTS holding the current FP32 master weights."""
    clean = ChibiTTS(cfg).to(device)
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


def forward_with_internals(sys_mod: TrainingSystem, batch, amp: str | None, vocoder_crop_frames: int, random_phase: bool = True):
    m, c = sys_mod.model, sys_mod.model.config
    device_type = batch["tokens"].device.type
    with autocast_ctx(device_type, amp):
        hidden, token_mask = m.encode(batch["tokens"], batch["stress"], batch["token_lengths"], batch["voices"])
        output = m.duration(hidden, token_mask).float()
        present = batch["durations"] > 0
        duration = masked_mean((output[..., 0] - torch.log1p(batch["durations"].float())).square(), token_mask & present)
        pausable = token_mask & ~m.phone_tokens[batch["tokens"]]
        pause = masked_mean(F.binary_cross_entropy_with_logits(output[..., 1], present.float(), reduction="none"), pausable)

        frames, frame_mask, lengths = m.expand(hidden, batch["durations"], token_mask, batch["voices"])
        prosody_hidden, prediction = m.predict_prosody(frames, frame_mask)
        prediction, target = prediction.float(), batch["prosody"]
        trusted = batch["pitch_trusted"]
        pitch = masked_mean((prediction[..., 0] - target[..., 0]).abs(), frame_mask * (trusted + 0.1 * (1 - trusted)))
        sung = frame_mask * target[..., 1] * trusted
        enough = (sung.sum(1) >= 10).float()
        predicted_spread, recorded_spread = masked_std(prediction[..., 0], sung), masked_std(target[..., 0], sung)
        pitch_spread = masked_mean((predicted_spread - recorded_spread).abs(), enough)
        voicing = masked_mean(F.binary_cross_entropy_with_logits(prediction[..., 1], target[..., 1], reduction="none"), frame_mask)
        energy = masked_mean((prediction[..., 2] - target[..., 2]).abs(), frame_mask)

        # Student runs teacher_probability=0.0 (own predicted prosody condition)
        condition = m.hard_prosody(prediction.detach())
        acoustic = m.decode(prosody_hidden, condition.to(prosody_hidden.dtype), frame_mask)
        mel_target = (batch["mel"] - c.mel_mean) / c.mel_scale
        mel_head = masked_mean((sys_mod.mel_head(acoustic).float() - mel_target).abs().mean(-1), frame_mask)

    if vocoder_crop_frames and vocoder_crop_frames > 0:
        ac_in, f0_log_in, target_wave, voc_lengths, _ = crop_vocoder_inputs(
            acoustic, target[..., 0], batch["wave"], lengths, c.hop, vocoder_crop_frames
        )
    else:
        ac_in, f0_log_in, target_wave, voc_lengths = acoustic, target[..., 0], batch["wave"], lengths

    phase = 2 * math.pi * torch.rand(len(voc_lengths), device=voc_lengths.device) if random_phase else None
    wave = m.vocoder(ac_in, m.frequency(f0_log_in), voc_lengths, phase=phase)
    stft, mel = sys_mod.spectral(wave, target_wave, voc_lengths * c.hop)
    terms = dict(
        duration=duration,
        pause=pause,
        pitch=pitch,
        pitch_spread=pitch_spread,
        voicing=voicing,
        energy=energy,
        mel_head=mel_head,
        stft=stft,
        mel=mel,
    )
    loss = sum(WEIGHTS[name] * val for name, val in terms.items())
    aux = {
        "wave": wave,
        "target_wave": target_wave,
        "wave_lengths": voc_lengths * c.hop,
        "reconstruction": WEIGHTS["stft"] * stft + WEIGHTS["mel"] * mel,
        "acoustic": acoustic,
        "prediction": prediction,
        "frame_mask": frame_mask,
        "sung": sung,
        "target_prosody": target,
    }
    return loss, terms, aux


@torch.no_grad()
def validate_qat(student: TrainingSystem, dataset: AnnotatedDataset, indices: list[int], device: str, amp: str | None) -> dict:
    student.eval()
    order = sorted(indices, key=lambda i: dataset.lengths[i])
    totals = {"val_mel": 0.0, "val_stft": 0.0, "val_pitch_st": 0.0, "val_voice": 0.0}
    weight = 0
    for start in range(0, len(order), 4):
        batch = collate([dataset[i] for i in order[start : start + 4]], device)
        n = len(batch["frame_lengths"])
        _, terms, aux = forward_with_internals(student, batch, amp=amp, vocoder_crop_frames=0, random_phase=False)
        totals["val_mel"] += float(terms["mel"]) * n
        totals["val_stft"] += float(terms["stft"]) * n
        totals["val_pitch_st"] += float(
            SEMITONES * masked_mean((aux["prediction"][..., 0] - aux["target_prosody"][..., 0]).abs(), aux["sung"])
        ) * n
        totals["val_voice"] += float(
            masked_mean(((aux["prediction"][..., 1] > 0) == aux["target_prosody"][..., 1].bool()).float(), aux["frame_mask"])
        ) * n
        weight += n
    student.train()
    return {k: round(v / max(weight, 1), 4) for k, v in totals.items()}


def cosine_lr(step: int, total: int, base: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return base * (step + 1) / max(warmup, 1)
    prog = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    return min_lr + (base - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-ckpt", type=Path, default=Path("runs/v3_girl_ft_v2/step_040500"))
    p.add_argument("--last-pt", type=Path, default=Path("runs/v3_girl_ft_v2/last.pt"))
    p.add_argument("--plan-json", type=Path, default=Path("outputs/v3_1_q2exp/repack_plan.json"))
    p.add_argument("--train-jsonl", type=Path, default=Path("data/v3_tw_base/annotations_girl/train.jsonl"))
    p.add_argument("--val-jsonl", type=Path, default=Path("data/v3_tw_base/annotations_girl/validation.jsonl"))
    p.add_argument("--output", type=Path, default=Path("runs/v3_girl_qat"))
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--save-every", type=int, default=400)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--min-lr", type=float, default=5e-6)
    p.add_argument("--critic-lr", type=float, default=2.5e-5)
    p.add_argument("--warmup", type=int, default=80)
    p.add_argument("--distill-weight", type=float, default=1.0)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()

    cfg, identity = checkpoint.read(args.base_ckpt)
    plan = json.loads(args.plan_json.read_text(encoding="utf-8"))
    q4_tensors = set(plan["q4_tensors"])

    raw_model = {k: torch.from_numpy(v) for k, v in load_file(str(args.base_ckpt / "model.safetensors")).items()}
    pt_state = read_state(args.last_pt, "cpu")

    # Frozen FP32 teacher
    teacher = ChibiTTS(cfg).to(args.device)
    teacher.load_state_dict(raw_model)
    teacher.eval()
    for prm in teacher.parameters():
        prm.requires_grad_(False)

    # Student initialized from step_040500 (+ mel_head & critics from last.pt)
    student = TrainingSystem(cfg).to(args.device)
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
    val_idx = balanced_indices(val_ds, 64)
    sampler = BucketSampler(train_ds.lengths, 9000, 32, 42)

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

    val0 = validate_qat(student, val_ds, val_idx, args.device, amp=amp)
    print(json.dumps({"step": 0, "tag": "qat_init_val", **val0}), flush=True)
    with metrics_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"step": 0, "tag": "qat_init_val", **val0}) + "\n")

    t0 = time.monotonic()
    win_start = t0
    win_steps = 0
    acc: dict[str, float] = {}
    student.train()
    critics.train()

    for step in range(1, args.steps + 1):
        g_lr = cosine_lr(step - 1, args.steps, args.lr, args.min_lr, args.warmup)
        c_lr = cosine_lr(step - 1, args.steps, args.critic_lr, args.min_lr * 0.5, 1)
        for pg in optimizer.param_groups:
            pg["lr"] = g_lr
        for pg in critic_opt.param_groups:
            pg["lr"] = c_lr

        batch = collate([train_ds[i] for i in sampler.next()], args.device)
        optimizer.zero_grad(set_to_none=True)

        # Frozen FP32 teacher targets on exact same ground-truth alignment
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

        row = {
            "mel": float(terms["mel"].detach()),
            "stft": float(terms["stft"].detach()),
            "distill": float(distill_loss.detach()),
            "d": float(d_loss.detach()),
            "adv": float(adv.detach()),
            "fm": float(fm.detach()),
            "gs": float(scale.detach()),
            "grad": float(grad),
        }
        for k, v in row.items():
            acc[k] = acc.get(k, 0.0) + v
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
            if step % args.save_every == 0 or step == args.steps or step == 200:
                val = validate_qat(student, val_ds, val_idx, args.device, amp=amp)
                rec.update(val)
            if step % args.save_every == 0 or step == args.steps:
                clean = export_master_model(student.model, cfg, device="cpu")
                save_checkpoint(args.output / f"step_{step:06d}", clean, identity, 40500 + step)
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            acc = {}
            win_steps = 0
            win_start = now


if __name__ == "__main__":
    main()
