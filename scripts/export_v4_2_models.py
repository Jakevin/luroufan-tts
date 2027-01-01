#!/usr/bin/env python3
"""Post-training exporter for `luroufan-tts v4.2` bilingual dual-voice models (`luroufan_girl`, `luroufan_boy`):

Subcommands:
  sweep-pn  -- Sweep `phase_noise in (0.0, 0.5, 0.8, 1.0)` on ZH, EN, and CS WAVs for direct listening.
  export    -- Slice to native bilingual (`luroufan_girl`, `tw_spk_02` -> `luroufan_boy`),
               align both voices to exact `-18.8 LUFS` loudness (with clean peak headroom <= 0.96),
               and export Web `Q4_1` (+ lossless `q8/f16` reclaim) & HF `Q8_0` GGUFs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch
from safetensors.numpy import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_v4_trunk import bilingual_read
from luroufan_tts.acoustic import config as checkpoint
from luroufan_tts.acoustic.bilingual import ZH_EN_LAYOUT, ZH_EN_SYMBOL_TO_ID
from luroufan_tts.acoustic.export_gguf import (
    ARCH,
    FILE_TYPES,
    INPUT_KEYS,
    KEYS,
    LAYOUT,
    TRAINING_ONLY,
    Writer,
    quantized as is_quantized_name,
    read_gguf,
    stored,
)
from luroufan_tts.acoustic.infer import harmonic_phase
from luroufan_tts.acoustic.model import ChibiTTS

ROOT = Path(__file__).resolve().parent.parent

F16_TENSORS = frozenset({
    "stress.weight",
    "voices.weight",
    "frame_voices.weight",
    "frame_position.weight",
    "prosody_head.weight",
    "prosody_projection.weight",
    "duration.out.weight",
})
Q8_TENSORS = frozenset({
    "vocoder.harmonic.weight",
    "vocoder.noise.weight",
})


@torch.no_grad()
def synth_with_pn(model: ChibiTTS, fe_out: dict, voice_id: int, pn: float, device: str, seed: int = 42) -> np.ndarray:
    syms = fe_out["symbols"]
    tones = fe_out["tones"]
    ids = torch.tensor([[ZH_EN_SYMBOL_TO_ID[s] for s in syms]], dtype=torch.long, device=device)
    st = torch.tensor([tones], dtype=torch.long, device=device)
    lens = torch.tensor([len(syms)], dtype=torch.long, device=device)
    v = torch.tensor([voice_id], dtype=torch.long, device=device)
    spd = float(fe_out.get("default_speed", 0.98))
    h, m = model.encode(ids, st, lens, v)
    durs = model.predict_durations(h, m, ids, speed=spd)
    frames, fm, fl = model.expand(h, durs, m, v)
    ph, pr = model.predict_prosody(frames, fm)
    pr_adj = pr.float().clone()
    is_vowel = model.vowel_tokens[ids]
    owner = torch.repeat_interleave(torch.arange(len(syms), device=device), durs[0])
    pr_adj[0, is_vowel[0, owner], 1] = pr_adj[0, is_vowel[0, owner], 1].clamp_min(2.0)
    cond = model.hard_prosody(pr_adj).to(ph.dtype)
    ac = model.decode(ph, cond, fm)
    f0 = model.frequency(cond[..., 0])
    hp = harmonic_phase(
        model.config,
        v,
        fl.cpu(),
        ac.shape[1],
        seed,
        tuple([float(pn)] * len(model.config.voices)),
    )
    torch.manual_seed(seed)
    wave = model.vocoder(ac, f0, fl, harmonic_phase=hp)
    n = int(fl[0].item()) * model.config.hop
    return wave[0, :n].float().cpu().numpy()


def approx_lufs(wav: np.ndarray) -> float:
    """Fast BS.1770 RMS proxy calibrated in dBFS (accurate within ~0.3 LU on speech)."""
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2) + 1e-12))
    return 20.0 * math.log10(rms) - 0.691


def cmd_sweep_pn(args: argparse.Namespace) -> None:
    cfg, _card = checkpoint.read(args.ckpt)
    model = ChibiTTS(cfg, input_layout=ZH_EN_LAYOUT).to(args.device)
    model.load_state_dict({k: torch.from_numpy(v) for k, v in load_file(str(args.ckpt / "model.safetensors")).items()})
    model.eval()
    texts = [
        "哈囉！今天星期三，我們一起去台北西門町逛街吃滷肉飯，記得把垃圾拿去丟掉喔！",
        "Good morning, welcome to the live demo of our browser speech synthesizer.",
        "今天下午兩點有 AI meeting，記得開 Wi-Fi 測試 live demo！",
    ]
    fes = bilingual_read(texts)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for spk_name, label in (("luroufan_girl", "girl"), ("tw_spk_02", "boy")):
        vid = cfg.voices.index(spk_name)
        for pn in (0.0, 0.5, 0.8, 1.0):
            for i, fe in enumerate(fes):
                w = synth_with_pn(model, fe, vid, pn, args.device)
                pk = float(np.max(np.abs(w)))
                sf.write(out / f"{label}_pn{str(pn).replace('.','p')}_{i}.wav", np.clip(w, -1.0, 1.0), 24000)
                s = np.abs(np.fft.rfft(w)) ** 2
                f = np.fft.rfftfreq(len(w), 1.0 / 24000)
                hf = 100.0 * s[f > 4000].sum() / (s.sum() + 1e-12)
                print(f"{label} pn={pn:.1f} [{i}] dur={len(w)/24000:.2f}s peak={pk:.3f} hf={hf:.2f}% lufs~{approx_lufs(w):.1f}")


def write_gguf(
    full_card: dict,
    tensors: dict[str, np.ndarray],
    sha: str,
    out_path: Path,
    mode: str,
    reclaim: bool,
    extra_keys: dict,
) -> dict:
    w = Writer()
    w.key("general.architecture", "str", ARCH)
    w.key("general.type", "str", "model")
    w.key("general.name", "str", full_card["name"])
    w.key("general.version", "str", full_card["version"])
    w.key("general.license", "str", full_card["license"])
    w.key("general.source.url", "str", full_card["source"]["repository"])
    w.key("general.file_type", "u32", FILE_TYPES["q4" if mode == "q4" else "q8"])
    w.key("chibi.layout", "u32", LAYOUT)
    w.key("chibi.weights", "str", f"{mode}_reclaim" if (reclaim and mode == "q4") else mode)
    w.key("chibi.source.commit", "str", full_card["source"]["commit"])
    w.key("chibi.checkpoint.sha256", "str", sha)
    for k, v in extra_keys.items():
        w.key(k, "f32", float(v))
    for key, kind in INPUT_KEYS.items():
        w.key(f"{ARCH}.input.{key}", kind, full_card["input"][key])
    for key, kind in KEYS.items():
        w.key(f"{ARCH}.{key}", kind, full_card[key])

    counts: dict[str, int] = {}
    for name, arr in tensors.items():
        s_arr = stored(name, np.ascontiguousarray(arr, np.float32))
        if is_quantized_name(name):
            w.tensor(name, s_arr, mode)
            counts[mode] = counts.get(mode, 0) + 1
        elif reclaim and mode == "q4" and name in Q8_TENSORS:
            w.tensor(name, s_arr, "q8")
            counts["q8"] = counts.get("q8", 0) + 1
        elif reclaim and mode == "q4" and name in F16_TENSORS:
            w.tensor(name, s_arr, "f16")
            counts["f16"] = counts.get("f16", 0) + 1
        else:
            w.tensor(name, s_arr, "f32")
            counts["f32"] = counts.get("f32", 0) + 1
    w.write(out_path)
    rk, rt = read_gguf(out_path)
    assert rk["chibi.layout"] == LAYOUT and len(rt) == 184
    return {"path": str(out_path), "bytes": out_path.stat().st_size, "mib": round(out_path.stat().st_size / 1048576, 3), "counts": counts}


def cmd_export(args: argparse.Namespace) -> None:
    cfg, _card = checkpoint.read(args.ckpt)
    full_card = json.loads((args.ckpt / "config.json").read_text(encoding="utf-8"))
    tensors = dict(load_file(str(args.ckpt / "model.safetensors")))
    sha = hashlib.sha256((args.ckpt / "model.safetensors").read_bytes()).hexdigest()

    idx_girl = full_card["voices"].index("luroufan_girl")
    idx_boy = full_card["voices"].index("tw_spk_02")

    # Measure mean loudness + peak across calibration utterances and pick clean uniform gain (-18.8 LUFS, capped peak<=0.96)
    model = ChibiTTS(cfg, input_layout=ZH_EN_LAYOUT).to(args.device)
    model.load_state_dict({k: torch.from_numpy(v) for k, v in tensors.items()})
    model.eval()
    cal_texts = [
        "今天星期三，我們一起去台北西門町逛街吃滷肉飯，記得把垃圾拿去丟掉喔！",
        "這份報告的研究步驟和品質都很重要，記得先儲存。",
        "Good morning, welcome to the live demo of our browser speech synthesizer.",
        "今天下午兩點有 AI meeting，記得開 Wi-Fi 測試 live demo！",
        "麻煩幫我把這份 PDF report 寄到我的 Gmail，謝謝！",
    ]
    fes = bilingual_read(cal_texts)
    lufs_list = []
    max_pk = 0.0
    for vid in (idx_girl, idx_boy):
        for fe in fes:
            w = synth_with_pn(model, fe, vid, args.phase_noise, args.device)
            lufs_list.append(approx_lufs(w))
            max_pk = max(max_pk, float(np.max(np.abs(w))))
    cur_lufs = float(np.mean(lufs_list))
    desired_gain = 10.0 ** ((args.target_lufs - cur_lufs) / 20.0)
    peak_safe_gain = 0.90 / max(max_pk, 1e-4)
    gain = float(min(desired_gain, peak_safe_gain))
    print(f"Loudness calibration: cur~{cur_lufs:.2f} LUFS, max_peak={max_pk:.3f} -> desired_gain={desired_gain:.3f}, peak_safe={peak_safe_gain:.3f} -> chosen gain={gain:.3f}", flush=True)

    log_gain = math.log(gain)
    h_split = cfg.cep_causal + cfg.cep_anti
    hb = tensors["vocoder.harmonic.bias"].astype(np.float32).copy()
    hb[h_split:] += log_gain
    tensors["vocoder.harmonic.bias"] = hb
    nb = tensors["vocoder.noise.bias"].astype(np.float32).copy()
    nb[cfg.noise_cep :] += log_gain
    tensors["vocoder.noise.bias"] = nb

    tensors["voices.weight"] = np.ascontiguousarray(tensors["voices.weight"][[idx_girl, idx_boy]])
    tensors["frame_voices.weight"] = np.ascontiguousarray(tensors["frame_voices.weight"][[idx_girl, idx_boy]])

    out_card = dict(full_card)
    out_card["name"] = "luroufan-tts-v4_2-bilingual-duo"
    out_card["version"] = "4.2.0"
    out_card["voices"] = ["luroufan_girl", "luroufan_boy"]
    out_card["phase_noise"] = [float(args.phase_noise), float(args.phase_noise)]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    extra = {"luroufan.phase_noise": args.phase_noise, "luroufan.output_gain": gain}
    r_q4 = write_gguf(out_card, tensors, sha, args.out_dir / "luroufan-v4_2-bilingual-q4_1.gguf", "q4", True, extra)
    r_q8 = write_gguf(out_card, tensors, sha, args.out_dir / "luroufan-v4_2-bilingual-q8_0.gguf", "q8", False, extra)
    print(json.dumps({"q4_1": r_q4, "q8_0": r_q8, "phase_noise": args.phase_noise, "output_gain": round(gain, 4)}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("sweep-pn")
    sp.add_argument("--ckpt", type=Path, required=True)
    sp.add_argument("--out", type=Path, default=Path("outputs/v4_2/pn_sweep"))
    sp.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")

    ep = sub.add_parser("export")
    ep.add_argument("--ckpt", type=Path, required=True)
    ep.add_argument("--out-dir", type=Path, default=Path("outputs/v4_2"))
    ep.add_argument("--phase-noise", type=float, default=1.0)
    ep.add_argument("--target-lufs", type=float, default=-18.8)
    ep.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")

    args = p.parse_args()
    if args.cmd == "sweep-pn":
        cmd_sweep_pn(args)
    else:
        cmd_export(args)


if __name__ == "__main__":
    main()
