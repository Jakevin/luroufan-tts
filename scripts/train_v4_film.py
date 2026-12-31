#!/usr/bin/env python3
"""Train a ~96 KiB `.film.gguf` Taiwan voice adapter directly on top of a frozen dequantized `Q2_QAT`
2-anchor bilingual trunk (`outputs/v4/luroufan-v4-trunk-q2_qat.gguf`).

Two-branch training schedule:
- 70% Taiwan Mandarin target-speaker TTS + mature GAN loss (`luroufan_girl` or `tw_spk_02`).
- 30% gender-matched English anchor-preservation distillation (pins encoder hidden states,
  durations/pauses, voicing, energy, and zero-mean intonation contour to the frozen bilingual anchor
  while letting timbre & F0 register follow the adapted Taiwan speaker!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from safetensors.numpy import load_file
from torch import nn
from torch.nn import functional as F

from luroufan_tts.acoustic import config as checkpoint
from luroufan_tts.acoustic.data import AnnotatedDataset, BucketSampler, collate
from luroufan_tts.acoustic.dequant import load_gguf_as_chibi
from luroufan_tts.acoustic.film import FiLMConfig, FiLMTrunkWrapper, FiLMVoiceAdapter, export_film_gguf
from luroufan_tts.acoustic.losses import (
    SEMITONES,
    WEIGHTS,
    Discriminators,
    SpectralLoss,
    autocast_ctx,
    crop_vocoder_inputs,
    crops,
    discriminator_loss,
    generator_gan_loss,
    masked_mean,
    masked_std,
    resolve_gan_scale,
)
from luroufan_tts.acoustic.train import read_state


def cosine_lr(step: int, total: int, peak: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return peak * float(step + 1) / float(max(1, warmup))
    progress = min(1.0, max(0.0, float(step - warmup) / float(max(1, total - warmup))))
    return min_lr + 0.5 * (peak - min_lr) * (1.0 + math.cos(math.pi * progress))


def parse_speaker_set(spec: str) -> set[str]:
    out: set[str] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ".." in part:
            lo, hi = part.split("..", 1)
            prefix = lo.rstrip("0123456789")
            lo_num = int(lo[len(prefix) :])
            hi_str = hi[len(prefix) :] if hi.startswith(prefix) else hi
            width = len(lo) - len(prefix)
            for n in range(lo_num, int(hi_str) + 1):
                out.add(f"{prefix}{n:0{width}d}")
        else:
            out.add(part)
    return out


def film_tts_forward(
    wrapper: FiLMTrunkWrapper,
    mel_head: nn.Linear,
    spectral: SpectralLoss,
    batch: dict,
    amp: str | None,
    vocoder_crop_frames: int,
    random_phase: bool = True,
):
    c = wrapper.config
    device_type = batch["tokens"].device.type
    with autocast_ctx(device_type, amp):
        hidden, token_mask = wrapper.encode(batch["tokens"], batch["stress"], batch["token_lengths"])
        output = wrapper.duration(hidden, token_mask).float()
        present = batch["durations"] > 0
        duration = masked_mean((output[..., 0] - torch.log1p(batch["durations"].float())).square(), token_mask & present)
        pausable = token_mask & ~wrapper.trunk.phone_tokens[batch["tokens"]]
        pause = masked_mean(F.binary_cross_entropy_with_logits(output[..., 1], present.float(), reduction="none"), pausable)

        frames, frame_mask, lengths = wrapper.expand(hidden, batch["durations"], token_mask)
        prosody_hidden, prediction = wrapper.predict_prosody(frames, frame_mask)
        prediction, target = prediction.float(), batch["prosody"]
        trusted = batch["pitch_trusted"]
        pitch = masked_mean((prediction[..., 0] - target[..., 0]).abs(), frame_mask * (trusted + 0.1 * (1 - trusted)))
        sung = frame_mask * target[..., 1] * trusted
        enough = (sung.sum(1) >= 10).float()
        predicted_spread, recorded_spread = masked_std(prediction[..., 0], sung), masked_std(target[..., 0], sung)
        pitch_spread = masked_mean((predicted_spread - recorded_spread).abs(), enough)
        voicing = masked_mean(F.binary_cross_entropy_with_logits(prediction[..., 1], target[..., 1], reduction="none"), frame_mask)
        energy = masked_mean((prediction[..., 2] - target[..., 2]).abs(), frame_mask)

        condition = wrapper.trunk.hard_prosody(prediction.detach())
        acoustic = wrapper.decode(prosody_hidden, condition.to(prosody_hidden.dtype), frame_mask)
        mel_target = (batch["mel"] - c.mel_mean) / c.mel_scale
        mel_head_loss = masked_mean((mel_head(acoustic).float() - mel_target).abs().mean(-1), frame_mask)

    if vocoder_crop_frames and vocoder_crop_frames > 0:
        ac_in, f0_log_in, target_wave, voc_lengths, _ = crop_vocoder_inputs(
            acoustic, target[..., 0], batch["wave"], lengths, c.hop, vocoder_crop_frames
        )
    else:
        ac_in, f0_log_in, target_wave, voc_lengths = acoustic, target[..., 0], batch["wave"], lengths

    phase = 2 * math.pi * torch.rand(len(voc_lengths), device=voc_lengths.device) if random_phase else None
    wave = wrapper.vocode(ac_in, wrapper.trunk.frequency(f0_log_in), voc_lengths, phase=phase)
    stft, mel = spectral(wave, target_wave, voc_lengths * c.hop)
    terms = dict(
        duration=duration,
        pause=pause,
        pitch=pitch,
        pitch_spread=pitch_spread,
        voicing=voicing,
        energy=energy,
        mel_head=mel_head_loss,
        stft=stft,
        mel=mel,
    )
    loss = sum(WEIGHTS[name] * val for name, val in terms.items())
    aux = {
        "wave": wave,
        "target_wave": target_wave,
        "wave_lengths": voc_lengths * c.hop,
        "reconstruction": WEIGHTS["stft"] * stft + WEIGHTS["mel"] * mel,
        "prediction": prediction,
        "frame_mask": frame_mask,
        "sung": sung,
        "target_prosody": target,
    }
    return loss, terms, aux


def english_anchor_distill_loss(
    wrapper: FiLMTrunkWrapper,
    batch: dict,
    anchor_voice: int,
    amp: str | None,
) -> tuple[torch.Tensor, dict[str, float]]:
    trunk = wrapper.trunk
    device_type = batch["tokens"].device.type
    anchor_v = torch.full((batch["tokens"].shape[0],), anchor_voice, dtype=torch.long, device=batch["tokens"].device)

    with torch.no_grad():
        with autocast_ctx(device_type, amp):
            t_hidden, t_tmask = trunk.encode(batch["tokens"], batch["stress"], batch["token_lengths"], anchor_v)
            t_dur = trunk.duration(t_hidden, t_tmask).float()
            t_frames, t_fmask, _ = trunk.expand(t_hidden, batch["durations"], t_tmask, anchor_v)
            _, t_pred = trunk.predict_prosody(t_frames, t_fmask)
            t_pred = t_pred.float()

    with autocast_ctx(device_type, amp):
        hidden, tmask = wrapper.encode(batch["tokens"], batch["stress"], batch["token_lengths"])
        dur_out = wrapper.duration(hidden, tmask).float()
        frames, fmask, _ = wrapper.expand(hidden, batch["durations"], tmask)
        _, pred = wrapper.predict_prosody(frames, fmask)
        pred = pred.float()

    l_hid = masked_mean((hidden.float() - t_hidden.float()).abs().mean(-1), tmask)
    l_dur = masked_mean((dur_out - t_dur).abs().mean(-1), tmask)
    l_voi = masked_mean((pred[..., 1] - t_pred[..., 1]).abs(), fmask)
    l_eng = masked_mean((pred[..., 2] - t_pred[..., 2]).abs(), fmask)

    voiced = fmask * (t_pred[..., 1] > 0).float()
    v_cnt = voiced.sum(dim=1, keepdim=True).clamp_min(1.0)
    pred_mean = (pred[..., 0] * voiced).sum(dim=1, keepdim=True) / v_cnt
    t_mean = (t_pred[..., 0] * voiced).sum(dim=1, keepdim=True) / v_cnt
    l_f0c = masked_mean(((pred[..., 0] - pred_mean) - (t_pred[..., 0] - t_mean)).abs(), voiced)

    total = 2.0 * l_hid + 2.0 * l_dur + 1.0 * l_voi + 1.0 * l_eng + 0.5 * l_f0c
    metrics = {
        "en_hid": float(l_hid.detach()),
        "en_dur": float(l_dur.detach()),
        "en_voi": float(l_voi.detach()),
        "en_f0c": float(l_f0c.detach()),
    }
    return total, metrics


@torch.no_grad()
def validate_film(
    wrapper: FiLMTrunkWrapper,
    mel_head: nn.Linear,
    spectral: SpectralLoss,
    ds: AnnotatedDataset,
    indices: list[int],
    device: str,
    amp: str | None,
) -> dict[str, float]:
    wrapper.eval()
    order = sorted(indices, key=lambda i: ds.lengths[i])
    tot_mel = tot_stft = tot_st = tot_voi = 0.0
    n_tot = 0
    for s in range(0, len(order), 4):
        batch = collate([ds[i] for i in order[s : s + 4]], device)
        n = len(batch["frame_lengths"])
        _, terms, aux = film_tts_forward(wrapper, mel_head, spectral, batch, amp=amp, vocoder_crop_frames=0, random_phase=False)
        tot_mel += float(terms["mel"]) * n
        tot_stft += float(terms["stft"]) * n
        tot_st += float(SEMITONES * masked_mean((aux["prediction"][..., 0] - aux["target_prosody"][..., 0]).abs(), aux["sung"])) * n
        tot_voi += float(
            masked_mean(((aux["prediction"][..., 1] > 0) == aux["target_prosody"][..., 1].bool()).float(), aux["frame_mask"])
        ) * n
        n_tot += n
    wrapper.adapter.train()
    wrapper.trunk.eval()
    return {
        "val_zh_mel": round(tot_mel / max(n_tot, 1), 4),
        "val_zh_stft": round(tot_stft / max(n_tot, 1), 4),
        "val_zh_pitch_st": round(tot_st / max(n_tot, 1), 4),
        "val_zh_voice": round(tot_voi / max(n_tot, 1), 4),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trunk-gguf", type=Path, default=Path("outputs/v4/luroufan-v4-trunk-q2_qat.gguf"))
    p.add_argument("--fp32-trunk-ckpt", type=Path, default=Path("runs/v4_bilingual_trunk/step_012000"))
    p.add_argument("--last-pt", type=Path, default=Path("runs/v4_bilingual_trunk/last.pt"))
    p.add_argument("--train-jsonl", type=Path, default=Path("data/v4_bilingual/annotations_mix/train.jsonl"))
    p.add_argument("--val-jsonl", type=Path, default=Path("data/v4_bilingual/annotations_mix/validation.jsonl"))
    p.add_argument("--target-speaker", required=True)
    p.add_argument("--voice-name", required=True)
    p.add_argument("--anchor-voice", type=int, required=True)
    p.add_argument("--en-speaker-range", required=True, help="e.g. en_spk_01..en_spk_25")
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--critic-lr", type=float, default=5e-5)
    p.add_argument("--warmup", type=int, default=60)
    p.add_argument("--en-ratio", type=float, default=0.30)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--export-gguf", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    base_cfg, _card = checkpoint.read(args.fp32_trunk_ckpt)
    trunk_sha256 = hashlib.sha256(args.trunk_gguf.read_bytes()).hexdigest()

    trunk, keys = load_gguf_as_chibi(args.trunk_gguf, device=args.device, base_cfg=base_cfg)
    assert 0 <= args.anchor_voice < len(trunk.config.voices), f"bad anchor_voice {args.anchor_voice}"
    anchor_name = trunk.config.voices[args.anchor_voice]

    adapter = FiLMVoiceAdapter(FiLMConfig.from_model_config(trunk.config)).to(args.device)

    # Warm-initialize frame_voice_delta = fp32[target] - q2[anchor]
    fp32_card = json.loads((args.fp32_trunk_ckpt / "config.json").read_text(encoding="utf-8"))
    target_idx = fp32_card["voices"].index(args.target_speaker)
    fp32_sd = load_file(str(args.fp32_trunk_ckpt / "model.safetensors"))
    target_fv = torch.from_numpy(fp32_sd["frame_voices.weight"][target_idx]).to(args.device, dtype=torch.float32)
    with torch.no_grad():
        anchor_fv = trunk.frame_voices.weight[args.anchor_voice].float()
        adapter.frame_voice_delta.copy_(target_fv - anchor_fv)
    fv_delta_norm = float(adapter.frame_voice_delta.norm().item())

    wrapper = FiLMTrunkWrapper(trunk, adapter, anchor_voice=args.anchor_voice).to(args.device)

    pt_state = torch.load(args.last_pt, map_location="cpu", weights_only=True)
    mel_head = nn.Linear(trunk.config.channels, base_cfg.n_mels).to(args.device)
    mel_head_sd = {k.removeprefix("mel_head."): v for k, v in pt_state["system"].items() if k.startswith("mel_head.")}
    mel_head.load_state_dict(mel_head_sd)
    for prm in mel_head.parameters():
        prm.requires_grad_(False)
    mel_head.eval()

    spectral = SpectralLoss(trunk.config.sample_rate).to(args.device)
    critics = Discriminators().to(args.device)
    critics.load_state_dict(pt_state["critics"])
    del pt_state

    # Datasets
    train_ds = AnnotatedDataset(args.train_jsonl, base_cfg, cache_max_items=2048)
    val_ds = AnnotatedDataset(args.val_jsonl, base_cfg, cache_max_items=256)
    en_spks = parse_speaker_set(args.en_speaker_range)

    tgt_pool = [i for i, r in enumerate(train_ds.rows) if r["speaker"] == args.target_speaker]
    en_pool = [i for i, r in enumerate(train_ds.rows) if r.get("lang") == "en" and r["speaker"] in en_spks]
    val_tgt_idx = [i for i, r in enumerate(val_ds.rows) if r["speaker"] == args.target_speaker]
    if len(val_tgt_idx) < 8:
        val_tgt_idx = [i for i, r in enumerate(val_ds.rows) if r.get("lang") == "zh"][:32]
    assert len(tgt_pool) >= 100, f"too few clips for {args.target_speaker}: {len(tgt_pool)}"
    assert len(en_pool) >= 100, f"too few EN clips for {args.en_speaker_range}: {len(en_pool)}"

    tgt_sampler = BucketSampler([train_ds.lengths[i] for i in tgt_pool], 9000, 32, args.seed + 1)
    en_sampler = BucketSampler([train_ds.lengths[i] for i in en_pool], 9000, 32, args.seed + 2)

    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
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

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "metrics.jsonl"
    print(
        json.dumps({
            "voice_name": args.voice_name,
            "target_speaker": args.target_speaker,
            "anchor_voice": args.anchor_voice,
            "anchor_name": anchor_name,
            "fv_delta_init_norm": round(fv_delta_norm, 4),
            "tgt_clips": len(tgt_pool),
            "en_clips": len(en_pool),
            "val_tgt_clips": len(val_tgt_idx),
            "en_ratio": args.en_ratio,
            "steps": args.steps,
            "adapter_params": sum(prm.numel() for prm in adapter.parameters()),
            "device": args.device,
        }),
        flush=True,
    )

    v0 = {"step": 0, "tag": "init_val", **validate_film(wrapper, mel_head, spectral, val_ds, val_tgt_idx, args.device, amp)}
    print(json.dumps(v0), flush=True)
    with metrics_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(v0) + "\n")

    t0 = time.monotonic()
    win_start = t0
    win_zh = win_en = 0
    acc: dict[str, float] = {}
    en_credit = 0.0
    adapter.train()
    critics.train()

    for step in range(1, args.steps + 1):
        g_lr = cosine_lr(step - 1, args.steps, args.lr, args.min_lr, args.warmup)
        c_lr = cosine_lr(step - 1, args.steps, args.critic_lr, args.min_lr * 0.5, 1)
        for pg in optimizer.param_groups:
            pg["lr"] = g_lr
        for pg in critic_opt.param_groups:
            pg["lr"] = c_lr

        en_credit += args.en_ratio
        do_en = en_credit >= 1.0
        if do_en:
            en_credit -= 1.0
            idxs = [en_pool[i] for i in en_sampler.next()]
            batch = collate([train_ds[i] for i in idxs], args.device)
            optimizer.zero_grad(set_to_none=True)
            en_loss, en_m = english_anchor_distill_loss(wrapper, batch, args.anchor_voice, amp=amp)
            en_loss.backward()
            grad = nn.utils.clip_grad_norm_(adapter.parameters(), recipe["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            for k, v in en_m.items():
                acc[k] = acc.get(k, 0.0) + v
            acc["en_grad"] = acc.get("en_grad", 0.0) + float(grad)
            win_en += 1
        else:
            idxs = [tgt_pool[i] for i in tgt_sampler.next()]
            batch = collate([train_ds[i] for i in idxs], args.device)
            optimizer.zero_grad(set_to_none=True)
            base_loss, terms, aux = film_tts_forward(wrapper, mel_head, spectral, batch, amp=amp, vocoder_crop_frames=96, random_phase=True)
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

            grad = nn.utils.clip_grad_norm_(adapter.parameters(), recipe["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            for k, v in (
                ("mel", float(terms["mel"].detach())),
                ("stft", float(terms["stft"].detach())),
                ("d", float(d_loss.detach())),
                ("adv", float(adv.detach())),
                ("fm", float(fm.detach())),
                ("gs", float(scale.detach())),
                ("grad", float(grad)),
            ):
                acc[k] = acc.get(k, 0.0) + v
            win_zh += 1

        if step % 40 == 0 or step == args.steps:
            now = time.monotonic()
            rec: dict = {
                "step": step,
                "elapsed_s": round(now - t0, 1),
                "lr": round(g_lr, 7),
                "n_zh": win_zh,
                "n_en": win_en,
            }
            for k, v in acc.items():
                denom = win_en if k.startswith("en_") else win_zh
                rec[k] = round(v / max(denom, 1), 4)
            if step % 200 == 0 or step == args.steps:
                rec.update(validate_film(wrapper, mel_head, spectral, val_ds, val_tgt_idx, args.device, amp))
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            acc = {}
            win_zh = win_en = 0
            win_start = now

    torch.save(adapter.state_dict(), args.out_dir / "adapter.pt")
    meta = export_film_gguf(
        adapter,
        args.export_gguf,
        voice_name=args.voice_name,
        anchor_voice=args.anchor_voice,
        quant="q8_0",
        trunk_sha256=trunk_sha256,
    )
    (args.out_dir / "export.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"tag": "exported_film", **meta}), flush=True)


if __name__ == "__main__":
    main()
