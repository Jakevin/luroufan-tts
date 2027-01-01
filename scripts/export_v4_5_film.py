#!/usr/bin/env python3
"""Calibrate pace + exact BS.1770 loudness parity vs Mili suqing and export `126 KiB` `.film.gguf` adapters."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_v4_trunk import bilingual_read
from luroufan_tts.acoustic.bilingual import ZH_EN_LAYOUT, ZH_EN_SYMBOL_TO_ID
from luroufan_tts.acoustic.config import Config
from luroufan_tts.acoustic.film import (
    FiLMConfig,
    FiLMTrunkWrapper,
    FiLMVoiceAdapter,
    export_film_gguf,
    load_film_gguf,
)
from luroufan_tts.acoustic.infer import harmonic_phase
from luroufan_tts.acoustic.model import ChibiTTS

ROOT = Path(__file__).resolve().parent.parent
TRUNK_PT = ROOT / "assets_hf/mili-tts-bilingual/trunk/last.pt"
SR = 24000

CAL_TEXTS = [
    "哈囉，今天星期三，我們一起去台北西門町逛街吃滷肉飯，記得把垃圾拿去丟掉喔！",
    "這份報告的研究步驟和品質都很重要，記得先儲存。",
    "今天的天氣很好，我們下午去咖啡廳看書吧！",
    "我們在台北一零一見面，記得帶塑膠袋跟甜不辣。",
    "今天下午兩點有 AI meeting，記得開 Wi-Fi 測試 live demo！",
    "這支 browser TTS 只有 3.3 MB，完全在 Chrome 裡面離線跑。",
    "麻煩幫我把這份 PDF report 寄到我的 Gmail，謝謝！",
    "這個 API 的 latency 只有十毫秒，支援 offline mode。",
    "Good morning, welcome to the live demo of our browser speech synthesizer.",
    "We trained a compact bilingual model on Taiwan Mandarin and clean English speech.",
    "Please check the Wi-Fi connection before joining the afternoon meeting.",
    "Artificial intelligence runs locally inside your web browser with zero server calls.",
]


def measure_bs1770_lufs(wav: np.ndarray, sr: int = SR) -> float:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cal.wav"
        sf.write(p, np.clip(wav.astype(np.float32), -1.0, 1.0), sr, subtype="PCM_16")
        res = subprocess.run(["ffmpeg", "-i", str(p), "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True)
    for ln in reversed(res.stderr.splitlines()):
        if "I:" in ln and "LUFS" in ln:
            m = re.search(r"I:\s*([-\d.]+)\s*LUFS", ln)
            if m:
                return float(m.group(1))
    return float("nan")


def load_trunk(device: str) -> tuple[ChibiTTS, Config]:
    state = torch.load(TRUNK_PT, map_location="cpu", weights_only=False)
    cfg_dict = dict(state["config"])
    cfg_dict["dropout"] = 0.0
    for k, v in list(cfg_dict.items()):
        if isinstance(v, list):
            cfg_dict[k] = tuple(v)
    cfg = Config(**cfg_dict)
    trunk = ChibiTTS(cfg, input_layout=ZH_EN_LAYOUT).to(device)
    model_sd = {k[6:]: v for k, v in state["system"].items() if k.startswith("model.")}
    trunk.load_state_dict(model_sd, strict=True)
    trunk.eval()
    return trunk, cfg


@torch.no_grad()
def synth_film(wrapper: FiLMTrunkWrapper, fe: dict, device: str, seed: int = 42, speed_override: float | None = None) -> np.ndarray:
    syms = fe["symbols"]
    tones = fe["tones"]
    ids = torch.tensor([[ZH_EN_SYMBOL_TO_ID[s] for s in syms]], dtype=torch.long, device=device)
    st = torch.tensor([tones], dtype=torch.long, device=device)
    lens = torch.tensor([len(syms)], dtype=torch.long, device=device)
    spd = float(speed_override if speed_override is not None else fe.get("default_speed", 0.98))

    h, m = wrapper.encode(ids, st, lens)
    raw_d = wrapper.duration(h, m)
    est = torch.expm1(raw_d[..., 0].clamp(0.0, math.log1p(400.0))) / spd
    d_raw = torch.round(est).clamp_min(1).long()
    keep = wrapper.trunk.phone_tokens[ids] | wrapper.trunk.edge_tokens[ids] | (raw_d[..., 1] > 0)
    durs = torch.where(keep, d_raw, torch.zeros_like(d_raw))
    frames, fm, fl = wrapper.expand(h, durs, m)
    ph, pr = wrapper.predict_prosody(frames, fm)
    pr_adj = pr.float().clone()
    is_vowel = wrapper.trunk.vowel_tokens[ids]
    owner = torch.repeat_interleave(torch.arange(len(syms), device=device), durs[0])
    pr_adj[0, is_vowel[0, owner], 1] = pr_adj[0, is_vowel[0, owner], 1].clamp_min(2.0)
    cond = wrapper.trunk.hard_prosody(pr_adj).to(ph.dtype)
    ac = wrapper.decode(ph, cond, fm)
    f0 = wrapper.trunk.frequency(cond[..., 0])
    v = torch.tensor([wrapper.anchor_voice], dtype=torch.long)
    hp = harmonic_phase(wrapper.config, v, fl.cpu(), ac.shape[1], seed, wrapper.config.phase_noise).to(device)
    torch.manual_seed(seed)
    wave = wrapper.vocode(ac, f0, fl, harmonic_phase=hp)
    n = int(fl[0].item()) * wrapper.config.hop
    return wave[0, :n].float().cpu().numpy()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--voice", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--target-lufs", type=float, default=-18.8)
    p.add_argument("--target-zh0-max-s", type=float, default=7.8)
    p.add_argument("--quant", default="q8_0")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    trunk, cfg = load_trunk(args.device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    adapter = FiLMVoiceAdapter(FiLMConfig(**ck["adapter_config"]))
    adapter.load_state_dict(ck["adapter"], strict=True)
    adapter.to(args.device).eval()
    wrapper = FiLMTrunkWrapper(trunk, adapter, anchor_voice=int(ck["anchor_voice"]))
    wrapper.eval()

    fes = bilingual_read(CAL_TEXTS)

    # 1. Optional gentle duration_bias[0] calibration if zh_0 is slower than target
    zh0_wav = synth_film(wrapper, fes[0], args.device)
    zh0_dur = len(zh0_wav) / SR
    dur_nudge = 0.0
    if zh0_dur > args.target_zh0_max_s:
        desired = math.log(7.45 / zh0_dur)
        dur_nudge = float(max(-0.12, min(0.0, desired)))
        with torch.no_grad():
            adapter.duration_bias[0].add_(dur_nudge)
        zh0_after = synth_film(wrapper, fes[0], args.device)
        print(f"[{args.voice}] Pace calibration: zh_0 {zh0_dur:.2f}s -> {len(zh0_after)/SR:.2f}s (duration_bias[0] += {dur_nudge:+.4f})", flush=True)
    else:
        print(f"[{args.voice}] Pace OK: zh_0 = {zh0_dur:.2f}s (no nudge needed)", flush=True)

    # 2. Exact BS.1770 integrated LUFS parity across all 12 cal sentences & seeds (0, 42)
    seeds = (0, 42)
    wavs = [synth_film(wrapper, fe, args.device, seed=s + i) for s in seeds for i, fe in enumerate(fes)]
    gap = np.zeros(int(0.3 * SR), dtype=np.float32)
    cat = np.concatenate([x for w in wavs[: len(fes)] for x in (w, gap)])
    cur_lufs = measure_bs1770_lufs(cat)
    max_pk = max(float(np.max(np.abs(w))) for w in wavs)
    desired_gain = 10.0 ** ((args.target_lufs - cur_lufs) / 20.0)
    peak_safe_gain = 0.78 / max(max_pk, 1e-4)
    gain = float(min(desired_gain, peak_safe_gain))
    log_gain = math.log(gain)
    h_split = cfg.cep_causal + cfg.cep_anti
    with torch.no_grad():
        adapter.harmonic_bias[h_split:].add_(log_gain)
        adapter.noise_bias[cfg.noise_cep :].add_(log_gain)

    # Re-verify post-gain LUFS & peak across BOTH seeds (0, 42)
    wavs2 = [synth_film(wrapper, fe, args.device, seed=s + i) for s in seeds for i, fe in enumerate(fes)]
    cat2 = np.concatenate([x for w in wavs2[: len(fes)] for x in (w, gap)])
    post_lufs = measure_bs1770_lufs(cat2)
    post_pk = max(float(np.max(np.abs(w))) for w in wavs2)
    n_clips = sum(int(np.sum(np.abs(w) >= 0.999)) for w in wavs2)
    print(
        f"[{args.voice}] Loudness calibration ({len(fes)} sents x {len(seeds)} seeds): "
        f"{cur_lufs:.2f} -> {post_lufs:.2f} LUFS (target {args.target_lufs:.2f}), "
        f"gain={gain:.4f}, max_peak={post_pk:.3f}, clips={n_clips}",
        flush=True,
    )
    assert n_clips == 0 and post_pk < 0.95, f"Peak safety failed: max_pk={post_pk:.3f}, clips={n_clips}"

    info = export_film_gguf(
        adapter,
        args.out,
        voice_name=args.voice,
        anchor_voice=int(ck["anchor_voice"]),
        quant=args.quant,
        trunk_sha256=ck.get("frozen_trunk_sha256", ""),
    )
    # Roundtrip check
    ad_rt, keys_rt = load_film_gguf(args.out)
    assert keys_rt["film.voice"] == args.voice and len(list(ad_rt.parameters())) > 0
    print(json.dumps({**info, "post_lufs": round(post_lufs, 2), "post_peak": round(post_pk, 3), "dur_nudge": round(dur_nudge, 4)}, indent=2))


if __name__ == "__main__":
    main()
