#!/usr/bin/env python3
"""Train a 126 KiB Taiwan FiLMVoiceAdapter on the frozen official Mili v0.3.0 bilingual trunk.

Follows Mili v0.3.3 `train_film.py` closely:
  - Loads frozen trunk + pretrained `mel_head` + pretrained `MPD+MRD critics` from `trunk/last.pt`.
  - Verifies bit-exact trunk immutability via SHA256 before and after training.
  - Exact Mili v0.3.3 FiLM weights: duration=2.0, pause=1.5, pitch=2.0, pitch_spread=3.0,
    voicing=1.0, energy=1.0, mel_head=2.0, stft=8.0, mel=10.0, unvoiced_harmonic=5.0.
  - Full-utterance vocoder synthesis (no vocoder crop!), critics on 2x 8192-sample crops,
    feature_matching=2.0, gan_grad_ratio=0.7 (EMA every 8 steps).
  - Teacher forcing annealed linearly 0.5 -> 0.0 over first 40% of steps, then 0.0.
  - 65% Taiwan ZH / 35% F0-matched Studio EN alternating bucket schedule (zero padding waste).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from luroufan_tts.acoustic.bilingual import ZH_EN_LAYOUT
from luroufan_tts.acoustic.config import Config
from luroufan_tts.acoustic.data import AnnotatedDataset, BucketSampler, collate
from luroufan_tts.acoustic.film import FiLMConfig, FiLMTrunkWrapper, FiLMVoiceAdapter
from luroufan_tts.acoustic.losses import (
    Discriminators,
    SpectralLoss,
    autocast_ctx,
    build_unvoiced_harmonic_mask,
    crops as sample_crops,
    default_unvoiced_obstruent_ids,
    discriminator_loss,
    generator_gan_loss,
    masked_mean,
    masked_std,
    unvoiced_harmonic_loss,
)
from luroufan_tts.acoustic.model import ChibiTTS
from luroufan_tts.acoustic.train import atomic_save

FILM_WEIGHTS: dict[str, float] = {
    "duration": 2.0,
    "pause": 1.5,
    "pitch": 2.0,
    "pitch_spread": 3.0,
    "voicing": 1.0,
    "energy": 1.0,
    "mel_head": 2.0,
    "stft": 8.0,
    "mel": 10.0,
    "unvoiced_harmonic": 5.0,
}

# 20-step cycle: 13 ZH (65%) + 7 EN (35%)
STREAM_SCHEDULE = (
    "zh", "zh", "en", "zh", "en",
    "zh", "zh", "en", "zh", "en",
    "zh", "zh", "en", "zh", "zh",
    "en", "zh", "en", "zh", "zh",
)


def trunk_sha256(model: nn.Module) -> str:
    h = hashlib.sha256()
    for k in sorted(model.state_dict().keys()):
        t = model.state_dict()[k].detach().float().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def cosine_lr(step: int, total: int, warmup: int, lr: float, min_lr: float) -> float:
    if warmup > 0 and step <= warmup:
        return lr * (step / float(warmup))
    prog = min(1.0, max(0.0, (step - warmup) / float(max(1, total - warmup))))
    return min_lr + (lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))


def compute_film_objective(
    wrapper: FiLMTrunkWrapper,
    mel_head: nn.Linear | None,
    spectral: SpectralLoss,
    unv_tokens: torch.Tensor,
    batch: dict[str, Any],
    teacher_prob: float,
    weights: dict[str, float],
    amp: str | None = None,
    random_phase: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    m, c = wrapper.trunk, wrapper.config
    device_type = batch["tokens"].device.type
    with autocast_ctx(device_type, amp):
        hidden, token_mask = wrapper.encode(batch["tokens"], batch["stress"], batch["token_lengths"])
        output = wrapper.duration(hidden, token_mask)
        present = batch["durations"] > 0
        duration = masked_mean(
            (output[..., 0] - torch.log1p(batch["durations"].float())).square(),
            token_mask & present,
        )
        pausable = token_mask & ~m.phone_tokens[batch["tokens"]]
        pause = masked_mean(
            F.binary_cross_entropy_with_logits(output[..., 1], present.float(), reduction="none"),
            pausable,
        )

        frames, frame_mask, lengths = wrapper.expand(hidden, batch["durations"], token_mask)
        prosody_hidden, prediction = wrapper.predict_prosody(frames, frame_mask)
        prediction, target = prediction.float(), batch["prosody"]
        trusted = batch["pitch_trusted"]
        pitch = masked_mean(
            (prediction[..., 0] - target[..., 0]).abs(),
            frame_mask * (trusted + 0.1 * (1 - trusted)),
        )
        sung = frame_mask * target[..., 1] * trusted
        enough = (sung.sum(1) >= 10).float()
        pred_sp = masked_std(prediction[..., 0], sung)
        rec_sp = masked_std(target[..., 0], sung)
        pitch_spread = masked_mean((pred_sp - rec_sp).abs() + 1.5 * F.relu(rec_sp - pred_sp), enough)
        voicing = masked_mean(
            F.binary_cross_entropy_with_logits(prediction[..., 1], target[..., 1], reduction="none"),
            frame_mask,
        )
        energy = masked_mean((prediction[..., 2] - target[..., 2]).abs(), frame_mask)

        teacher = torch.rand(len(lengths), device=lengths.device) < teacher_prob
        condition = torch.where(teacher[:, None, None], target, m.hard_prosody(prediction.detach()))
        acoustic = wrapper.decode(prosody_hidden, condition.to(prosody_hidden.dtype), frame_mask)
        if mel_head is not None and float(weights.get("mel_head", 0.0)) > 0.0:
            mel_target = (batch["mel"] - c.mel_mean) / c.mel_scale
            mel_head_loss = masked_mean((mel_head(acoustic).float() - mel_target).abs().mean(-1), frame_mask)
        else:
            mel_head_loss = acoustic.new_zeros((), dtype=torch.float32)

    phase = 2 * math.pi * torch.rand(len(lengths), device=lengths.device) if random_phase else None
    wave, harmonic_wave, noise_wave = wrapper.vocode(
        acoustic,
        m.frequency(target[..., 0]),
        lengths,
        phase=phase,
        return_components=True,
    )
    unv_mask = build_unvoiced_harmonic_mask(
        batch["tokens"],
        batch["durations"],
        target[..., 1],
        lengths,
        unv_tokens,
    )
    unv_loss = unvoiced_harmonic_loss(harmonic_wave, batch["wave"], unv_mask, lengths, c.hop)
    stft_loss, mel_loss = spectral(wave, batch["wave"], lengths * c.hop)

    terms = {
        "duration": duration,
        "pause": pause,
        "pitch": pitch,
        "pitch_spread": pitch_spread,
        "voicing": voicing,
        "energy": energy,
        "mel_head": mel_head_loss,
        "stft": stft_loss,
        "mel": mel_loss,
        "unvoiced_harmonic": unv_loss,
    }
    base_loss = sum(float(weights[k]) * v for k, v in terms.items())
    with torch.no_grad():
        pitch_st = masked_mean((prediction[..., 0] - target[..., 0]).abs() * (12.0 / math.log(2.0)), sung)
        spread_ratio = masked_mean(pred_sp / rec_sp.clamp_min(1e-3), enough)
        bsz, s_max = unv_mask.shape
        mf = unv_mask.float()
        eh = (harmonic_wave.float().reshape(bsz, s_max, c.hop).square().sum(-1) * mf).sum()
        en = (noise_wave.float().reshape(bsz, s_max, c.hop).square().sum(-1) * mf).sum()
        unv_sh = eh / (eh + en + 1e-12)
        dur_err = masked_mean((torch.expm1(output[..., 0].clamp(0.0, 6.0)) - batch["durations"].float()).abs(), token_mask & present)
    stats = {
        "base": float(base_loss.item()),
        "dur": float(duration.item()),
        "dur_err": float(dur_err.item()),
        "mel": float(mel_loss.item()),
        "stft": float(stft_loss.item()),
        "pitch_st": float(pitch_st.item()),
        "spread": float(spread_ratio.item()),
        "unv_sh": float(unv_sh.item()),
    }
    return base_loss, wave, lengths, stats


@torch.inference_mode()
def evaluate_subset(
    wrapper: FiLMTrunkWrapper,
    mel_head: nn.Linear | None,
    spectral: SpectralLoss,
    unv_tokens: torch.Tensor,
    ds: AnnotatedDataset,
    indices: list[int],
    prefix: str,
    device: torch.device,
    amp: str | None,
    batch_size: int = 8,
) -> dict[str, float]:
    if not indices:
        return {}
    wrapper.eval()
    order = sorted(indices, key=lambda i: ds.lengths[i])
    totals: dict[str, float] = defaultdict(float)
    n_tot = 0
    for s in range(0, len(order), batch_size):
        batch = collate([ds[i] for i in order[s : s + batch_size]], str(device))
        bs = len(batch["frame_lengths"])
        _, _, _, st = compute_film_objective(
            wrapper, mel_head, spectral, unv_tokens, batch, 0.0, FILM_WEIGHTS, amp=amp, random_phase=False
        )
        for k in ("mel", "stft", "pitch_st", "spread", "unv_sh", "dur_err"):
            totals[k] += st[k] * bs
        n_tot += bs
    wrapper.adapter.train()
    wrapper.trunk.eval()
    return {f"{prefix}_{k}": round(v / max(1, n_tot), 4) for k, v in totals.items()}


def save_film_ckpt(
    path: Path,
    *,
    step: int,
    voice: str,
    anchor_voice: int,
    adapter: FiLMVoiceAdapter,
    optimizer: torch.optim.Optimizer,
    critics: Discriminators,
    critic_opt: torch.optim.Optimizer,
    samplers: dict[str, BucketSampler],
    gan_scale_ema: float,
    best_score: float,
    best_step: int,
    frozen_sha: str,
    history: list[dict[str, Any]],
) -> None:
    payload = {
        "format": 1,
        "step": int(step),
        "voice": voice,
        "anchor_voice": int(anchor_voice),
        "adapter_config": adapter.config.to_dict(),
        "adapter": {k: v.detach().float().cpu().contiguous() for k, v in adapter.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "critics": {k: v.detach().float().cpu().contiguous() for k, v in critics.state_dict().items()},
        "critic_optimizer": critic_opt.state_dict(),
        "samplers": {k: s.state() for k, s in samplers.items()},
        "gan_scale_ema": float(gan_scale_ema),
        "best_score": float(best_score),
        "best_step": int(best_step),
        "frozen_trunk_sha256": frozen_sha,
        "history": history,
    }
    atomic_save(payload, path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trunk-checkpoint", type=Path, default=Path("assets_hf/mili-tts-bilingual/trunk/last.pt"))
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--voice", required=True)
    p.add_argument("--anchor-voice", type=int, default=0)
    p.add_argument("--steps", type=int, default=3500)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--critic-lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--batch-frames", type=int, default=5600)
    p.add_argument("--max-batch", type=int, default=20)
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--gan-ratio", type=float, default=0.7)
    p.add_argument("--gan-scale-every", type=int, default=8)
    p.add_argument("--gan-scale-max", type=float, default=200.0)
    p.add_argument("--feature-matching", type=float, default=2.0)
    p.add_argument("--crop-samples", type=int, default=8192)
    p.add_argument("--crops", type=int, default=2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=202745)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    amp = "bf16" if dev.type == "mps" else None

    args.output.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output / "metrics.jsonl"
    last_pt = args.output / "last_film.pt"
    best_pt = args.output / "best_film.pt"

    # Load frozen official Mili trunk + pretrained mel_head + pretrained critics
    state = torch.load(args.trunk_checkpoint, map_location="cpu", weights_only=False)
    cfg_dict = dict(state["config"])
    cfg_dict["dropout"] = 0.0
    for k, v in list(cfg_dict.items()):
        if isinstance(v, list):
            cfg_dict[k] = tuple(v)
    cfg = Config(**cfg_dict)
    trunk = ChibiTTS(cfg, input_layout=ZH_EN_LAYOUT)
    model_sd = {k[6:]: v for k, v in state["system"].items() if k.startswith("model.")}
    trunk.load_state_dict(model_sd, strict=True)
    for param in trunk.parameters():
        param.requires_grad_(False)
    trunk.eval()
    trunk.to(dev)
    sha_before = trunk_sha256(trunk)

    mel_head = nn.Linear(cfg.channels, cfg.n_mels)
    mel_sd = {k[9:]: v for k, v in state["system"].items() if k.startswith("mel_head.")}
    mel_head.load_state_dict(mel_sd, strict=True)
    for param in mel_head.parameters():
        param.requires_grad_(False)
    mel_head.eval().to(dev)

    critics = Discriminators().to(dev)
    critics.load_state_dict(state["critics"], strict=True)
    critics.train()
    del state

    adapter = FiLMVoiceAdapter(FiLMConfig.from_model_config(cfg)).to(dev)
    wrapper = FiLMTrunkWrapper(trunk, adapter, anchor_voice=args.anchor_voice)
    wrapper.adapter.train()
    wrapper.trunk.eval()

    n_params = sum(p.numel() for p in adapter.parameters())
    print(json.dumps({
        "voice": args.voice,
        "anchor_voice": args.anchor_voice,
        "adapter_params": n_params,
        "frozen_trunk_sha256": sha_before,
        "steps": args.steps,
        "device": str(dev),
        "amp": amp,
    }), flush=True)

    spectral = SpectralLoss(cfg.sample_rate).to(dev)
    unv_ids = sorted(default_unvoiced_obstruent_ids(ZH_EN_LAYOUT))
    unv_tokens = torch.zeros(len(trunk.phone_tokens), dtype=torch.bool, device=dev)
    for idx in unv_ids:
        unv_tokens[idx] = True

    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    critic_opt = torch.optim.AdamW(critics.parameters(), lr=args.critic_lr, betas=(0.8, 0.99), weight_decay=0.0)

    train_ds = AnnotatedDataset(args.data_dir / "annotations/train.jsonl", cfg, cache_max_items=2500)
    val_ds = AnnotatedDataset(args.data_dir / "annotations/validation.jsonl", cfg, cache_max_items=256)

    pools = {
        "zh": [i for i, r in enumerate(train_ds.rows) if r.get("lang") == "zh"],
        "en": [i for i, r in enumerate(train_ds.rows) if r.get("lang") == "en"],
    }
    val_groups = {
        "val_zh": [i for i, r in enumerate(val_ds.rows) if r.get("lang") == "zh"],
        "val_en": [i for i, r in enumerate(val_ds.rows) if r.get("lang") == "en"],
    }
    assert pools["zh"] and pools["en"], f"Need both zh and en pools, got { {k: len(v) for k, v in pools.items()} }"
    print(f"Pools train={ {k: len(v) for k, v in pools.items()} } val={ {k: len(v) for k, v in val_groups.items()} }", flush=True)

    samplers = {
        "zh": BucketSampler([train_ds.lengths[i] for i in pools["zh"]], args.batch_frames, args.max_batch, args.seed),
        "en": BucketSampler([train_ds.lengths[i] for i in pools["en"]], args.batch_frames, args.max_batch, args.seed + 1),
    }

    start_step = 0
    gan_scale_ema = 1.0
    best_score = float("inf")
    best_step = 0
    history: list[dict[str, Any]] = []

    if args.resume and last_pt.is_file():
        ck = torch.load(last_pt, map_location="cpu", weights_only=False)
        assert ck["frozen_trunk_sha256"] == sha_before, "trunk sha256 mismatch on resume!"
        adapter.load_state_dict(ck["adapter"])
        optimizer.load_state_dict(ck["optimizer"])
        critics.load_state_dict(ck["critics"])
        critic_opt.load_state_dict(ck["critic_optimizer"])
        for k in samplers:
            samplers[k].load_state(ck["samplers"][k])
        start_step = int(ck["step"])
        gan_scale_ema = float(ck["gan_scale_ema"])
        best_score = float(ck["best_score"])
        best_step = int(ck["best_step"])
        history = list(ck.get("history", []))
        print(f"Resumed {args.voice} FiLM from step {start_step} (best={best_score:.4f} @ {best_step})", flush=True)

    if start_step == 0:
        rec0: dict[str, Any] = {"step": 0, "tag": "init_val"}
        rec0.update(evaluate_subset(wrapper, mel_head, spectral, unv_tokens, val_ds, val_groups["val_zh"], "val_zh", dev, amp))
        rec0.update(evaluate_subset(wrapper, mel_head, spectral, unv_tokens, val_ds, val_groups["val_en"], "val_en", dev, amp))
        print(json.dumps(rec0), flush=True)
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec0) + "\n")

    teacher_ramp = max(1, int(args.steps * 0.40))
    t0 = time.monotonic()
    win_start = t0
    win_steps = 0
    acc: dict[str, float] = defaultdict(float)

    for step in range(start_step + 1, args.steps + 1):
        cur_lr = cosine_lr(step, args.steps, args.warmup, args.lr, args.min_lr)
        cur_clr = cosine_lr(step, args.steps, 1, args.critic_lr, args.critic_lr * 0.1)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        for pg in critic_opt.param_groups:
            pg["lr"] = cur_clr

        tp = max(0.0, 0.5 * (1.0 - step / float(teacher_ramp))) if step <= teacher_ramp else 0.0
        tag = STREAM_SCHEDULE[(step - 1) % len(STREAM_SCHEDULE)]
        idxs = [pools[tag][i] for i in samplers[tag].next()]
        batch = collate([train_ds[i] for i in idxs], str(dev))

        optimizer.zero_grad(set_to_none=True)
        base_loss, wave, lengths, st = compute_film_objective(
            wrapper, mel_head, spectral, unv_tokens, batch, tp, FILM_WEIGHTS, amp=amp, random_phase=True
        )
        fake, real, _ = sample_crops(wave, batch["wave"], lengths * cfg.hop, args.crop_samples, args.crops)

        # 1. Update critics
        critic_opt.zero_grad(set_to_none=True)
        with autocast_ctx(dev.type, amp):
            d_loss = discriminator_loss(critics(real), critics(fake.detach()))
        d_loss.backward()
        nn.utils.clip_grad_norm_(critics.parameters(), 10.0)
        critic_opt.step()

        # 2. Update FiLM adapter with GAN + feature matching
        critics.requires_grad_(False)
        try:
            with autocast_ctx(dev.type, amp):
                with torch.no_grad():
                    real_feats = critics(real)
                adv, fm = generator_gan_loss(real_feats, critics(fake))
            gan_loss = adv + args.feature_matching * fm
            if step == start_step + 1 or step % args.gan_scale_every == 0:
                g_base = torch.autograd.grad(base_loss, wave, retain_graph=True, allow_unused=True)[0]
                g_gan = torch.autograd.grad(gan_loss, wave, retain_graph=True, allow_unused=True)[0]
                if g_base is not None and g_gan is not None:
                    nb = float(g_base.detach().float().norm().item())
                    ng = float(g_gan.detach().float().norm().item())
                    if ng > 1e-8 and math.isfinite(nb) and math.isfinite(ng):
                        target_s = min(args.gan_scale_max, max(0.01, (args.gan_ratio * nb) / ng))
                        gan_scale_ema = target_s if step == start_step + 1 else (0.8 * gan_scale_ema + 0.2 * target_s)
            total_loss = base_loss + gan_scale_ema * gan_loss
            total_loss.backward()
        finally:
            critics.requires_grad_(True)

        grad = nn.utils.clip_grad_norm_(adapter.parameters(), args.grad_clip)
        if not math.isfinite(float(grad)):
            print(f"[WARN] step {step}: non-finite grad {grad}, skipping step", flush=True)
            optimizer.zero_grad(set_to_none=True)
            continue
        optimizer.step()

        acc["mel"] += st["mel"]
        acc["stft"] += st["stft"]
        acc["pitch_st"] += st["pitch_st"]
        acc["unv_sh"] += st["unv_sh"]
        acc["dur_err"] += st["dur_err"]
        acc["d"] += float(d_loss.item())
        acc["adv"] += float(adv.item())
        acc["fm"] += float(fm.item())
        acc["gs"] += gan_scale_ema
        acc["grad"] += float(grad)
        win_steps += 1

        if step == 20 or step % args.log_every == 0 or step == args.steps or step % args.val_every == 0:
            now = time.monotonic()
            rec: dict[str, Any] = {
                "step": step,
                "elapsed_s": round(now - t0, 1),
                "sps": round(win_steps / max(now - win_start, 1e-9), 2),
                "lr": round(cur_lr, 6),
                "tp": round(tp, 3),
                "mel": round(acc["mel"] / win_steps, 4),
                "stft": round(acc["stft"] / win_steps, 4),
                "pitch_st": round(acc["pitch_st"] / win_steps, 3),
                "unv_sh": round(acc["unv_sh"] / win_steps, 4),
                "dur_err": round(acc["dur_err"] / win_steps, 3),
                "d": round(acc["d"] / win_steps, 3),
                "adv": round(acc["adv"] / win_steps, 3),
                "fm": round(acc["fm"] / win_steps, 3),
                "gs": round(acc["gs"] / win_steps, 2),
                "grad": round(acc["grad"] / win_steps, 3),
            }
            acc.clear()
            win_steps = 0
            win_start = now

            if step % args.val_every == 0 or step == args.steps:
                rec.update(evaluate_subset(wrapper, mel_head, spectral, unv_tokens, val_ds, val_groups["val_zh"], "val_zh", dev, amp))
                rec.update(evaluate_subset(wrapper, mel_head, spectral, unv_tokens, val_ds, val_groups["val_en"], "val_en", dev, amp))
                score = 0.6 * rec.get("val_zh_mel", 9.9) + 0.4 * rec.get("val_en_mel", 9.9)
                rec["val_score"] = round(score, 4)
                history.append(rec)
                if score < best_score:
                    best_score = score
                    best_step = step
                    rec["best"] = True
                    save_film_ckpt(
                        best_pt, step=step, voice=args.voice, anchor_voice=args.anchor_voice,
                        adapter=adapter, optimizer=optimizer, critics=critics, critic_opt=critic_opt,
                        samplers=samplers, gan_scale_ema=gan_scale_ema, best_score=best_score,
                        best_step=best_step, frozen_sha=sha_before, history=history,
                    )

            print(json.dumps(rec), flush=True)
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

        if step % args.save_every == 0 or step == args.steps:
            save_film_ckpt(
                last_pt, step=step, voice=args.voice, anchor_voice=args.anchor_voice,
                adapter=adapter, optimizer=optimizer, critics=critics, critic_opt=critic_opt,
                samplers=samplers, gan_scale_ema=gan_scale_ema, best_score=best_score,
                best_step=best_step, frozen_sha=sha_before, history=history,
            )
            if step % args.save_every == 0 and step < args.steps:
                save_film_ckpt(
                    args.output / f"step_{step:06d}.pt", step=step, voice=args.voice, anchor_voice=args.anchor_voice,
                    adapter=adapter, optimizer=optimizer, critics=critics, critic_opt=critic_opt,
                    samplers=samplers, gan_scale_ema=gan_scale_ema, best_score=best_score,
                    best_step=best_step, frozen_sha=sha_before, history=history,
                )

    sha_after = trunk_sha256(trunk)
    assert sha_before == sha_after, f"FROZEN TRUNK MUTATED! {sha_before} != {sha_after}"
    print(f"DONE {args.voice}: best_score={best_score:.4f} @ step {best_step}; frozen_trunk_sha256 VERIFIED UNCHANGED ({sha_after[:12]})", flush=True)


if __name__ == "__main__":
    main()
