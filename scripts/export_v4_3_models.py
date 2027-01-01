#!/usr/bin/env python3
"""Exporter for `luroufan-tts v4.3` studio bilingual dual-voice models (`luroufan_girl`, `luroufan_boy`):

- Slices 4-voice checkpoint (`luroufan_girl`, `luroufan_boy`, `anchor_suqing`, `anchor_linxi`) to
  native 2-voice (`luroufan_girl`, `luroufan_boy`), `phase_noise=[1.0, 1.0]`.
- Calibrates exact ITU-R BS.1770 integrated loudness via `ffmpeg -af ebur128` per voice toward
  `--target-lufs -17.0` (peak-safe <= 0.96).
- Writes `chibi-tts.input.not_phones` & `chibi-tts.input.vowels` explicitly (100% matching Mili v0.3.0).
- Exports `Q8_0` (~4.83 MiB, Web Preview primary) and `Q4_1` (~2.89 MiB, compact HF option).
"""
from __future__ import annotations

import argparse
import hashlib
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
from safetensors.numpy import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_v4_trunk import bilingual_read
from export_v4_2_models import F16_TENSORS, Q8_TENSORS, synth_with_pn
from luroufan_tts.acoustic import config as checkpoint
from luroufan_tts.acoustic.bilingual import ZH_EN_LAYOUT, ZH_EN_NOT_PHONES, ZH_EN_VOWELS
from luroufan_tts.acoustic.export_gguf import (
    ARCH,
    FILE_TYPES,
    INPUT_KEYS,
    KEYS,
    LAYOUT,
    Writer,
    quantized as is_quantized_name,
    read_gguf,
    stored,
)
from luroufan_tts.acoustic.model import ChibiTTS

SR = 24000


def measure_lufs_ffmpeg(wav: np.ndarray, sr: int = SR) -> float:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.wav"
        sf.write(p, np.clip(wav, -1.0, 1.0), sr, subtype="PCM_16")
        res = subprocess.run(["ffmpeg", "-i", str(p), "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True)
    for ln in reversed(res.stderr.splitlines()):
        if "I:" in ln and "LUFS" in ln:
            m = re.search(r"I:\s*([-\d.]+)\s*LUFS", ln)
            if m:
                return float(m.group(1))
    return float("nan")


def write_gguf_v4_3(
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
    # Explicitly write not_phones & vowels matching Mili v0.3.0 trunk 100%
    not_phones = full_card["input"].get("not_phones") or list(ZH_EN_NOT_PHONES)
    vowels = full_card["input"].get("vowels") or list(ZH_EN_VOWELS)
    w.key(f"{ARCH}.input.not_phones", "[str]", not_phones)
    w.key(f"{ARCH}.input.vowels", "[str]", vowels)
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
    assert "chibi-tts.input.not_phones" in rk and "chibi-tts.input.vowels" in rk
    return {"path": str(out_path), "bytes": out_path.stat().st_size, "mib": round(out_path.stat().st_size / 1048576, 3), "counts": counts}


def cmd_sample(args: argparse.Namespace) -> None:
    cfg, _ = checkpoint.read(args.ckpt)
    model = ChibiTTS(cfg, input_layout=ZH_EN_LAYOUT).to(args.device)
    model.load_state_dict({k: torch.from_numpy(v) for k, v in load_file(str(args.ckpt / "model.safetensors")).items()})
    model.eval()
    texts = [
        "哈囉！今天星期三，我們一起去台北西門町逛街吃滷肉飯，記得把垃圾拿去丟掉喔！",
        "Good morning, welcome to the live demo of our browser speech synthesizer.",
        "今天下午兩點有 AI meeting，記得開 Wi-Fi 測試 live demo！",
    ]
    fes = bilingual_read(texts)
    args.out.mkdir(parents=True, exist_ok=True)
    for spk, label in (("luroufan_girl", "girl"), ("luroufan_boy", "boy")):
        vid = cfg.voices.index(spk)
        for i, fe in enumerate(fes):
            w = synth_with_pn(model, fe, vid, args.phase_noise, args.device)
            p = args.out / f"{label}_{i}.wav"
            sf.write(p, np.clip(w, -1.0, 1.0), SR, subtype="PCM_16")
            print(f"{label}_{i}: dur={len(w)/SR:.2f}s pk={np.max(np.abs(w)):.3f} lufs={measure_lufs_ffmpeg(w):.1f}")


def cmd_export(args: argparse.Namespace) -> None:
    cfg, _ = checkpoint.read(args.ckpt)
    full_card = json.loads((args.ckpt / "config.json").read_text(encoding="utf-8"))
    tensors = dict(load_file(str(args.ckpt / "model.safetensors")))
    sha = hashlib.sha256((args.ckpt / "model.safetensors").read_bytes()).hexdigest()

    idx_girl = full_card["voices"].index("luroufan_girl")
    idx_boy = full_card["voices"].index("luroufan_boy")

    model = ChibiTTS(cfg, input_layout=ZH_EN_LAYOUT).to(args.device)
    model.load_state_dict({k: torch.from_numpy(v) for k, v in tensors.items()})
    model.eval()

    cal_texts = [
        "哈囉！今天星期三，我們一起去台北西門町逛街吃滷肉飯，記得把垃圾拿去丟掉喔！",
        "這份報告的研究步驟和品質都很重要，記得先儲存。",
        "Good morning, welcome to the live demo of our browser speech synthesizer.",
        "Please check the Wi-Fi connection before joining the afternoon meeting.",
        "今天下午兩點有 AI meeting，記得開 Wi-Fi 測試 live demo！",
        "麻煩幫我把這份 PDF report 寄到我的 Gmail，謝謝！",
    ]
    fes = bilingual_read(cal_texts)
    by_voice: dict[str, list[float]] = {"girl": [], "boy": []}
    max_pk = 0.0
    for lbl, vid in (("girl", idx_girl), ("boy", idx_boy)):
        for fe in fes:
            w = synth_with_pn(model, fe, vid, args.phase_noise, args.device)
            by_voice[lbl].append(measure_lufs_ffmpeg(w))
            max_pk = max(max_pk, float(np.max(np.abs(w))))

    g_lufs = float(np.mean(by_voice["girl"]))
    b_lufs = float(np.mean(by_voice["boy"]))
    cur_lufs = 0.5 * (g_lufs + b_lufs)
    desired_gain = 10.0 ** ((args.target_lufs - cur_lufs) / 20.0)
    peak_safe_gain = 0.96 / max(max_pk, 1e-4)
    gain = float(min(desired_gain, peak_safe_gain))
    print(
        f"BS.1770 LUFS calibration: girl={g_lufs:.2f}, boy={b_lufs:.2f} (diff={abs(g_lufs-b_lufs):.2f} LU), "
        f"mean={cur_lufs:.2f}, max_pk={max_pk:.3f} -> desired={desired_gain:.3f}, peak_safe={peak_safe_gain:.3f}, chosen={gain:.3f}",
        flush=True,
    )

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

    ver_slug = args.version.replace(".", "_")
    out_card = dict(full_card)
    out_card["name"] = f"luroufan-tts-v{ver_slug[:-2] if ver_slug.endswith('_0') else ver_slug}-bilingual-duo"
    out_card["version"] = args.version
    out_card["voices"] = ["luroufan_girl", "luroufan_boy"]
    out_card["phase_noise"] = [float(args.phase_noise), float(args.phase_noise)]

    short_ver = ver_slug[:-2] if ver_slug.endswith("_0") else ver_slug
    args.out_dir.mkdir(parents=True, exist_ok=True)
    extra = {"luroufan.phase_noise": args.phase_noise, "luroufan.output_gain": gain}
    r_q8 = write_gguf_v4_3(out_card, tensors, sha, args.out_dir / f"luroufan-v{short_ver}-bilingual-q8_0.gguf", "q8", False, extra)
    r_q4 = write_gguf_v4_3(out_card, tensors, sha, args.out_dir / f"luroufan-v{short_ver}-bilingual-q4_1.gguf", "q4", True, extra)
    print(json.dumps({
        "q8_0": r_q8,
        "q4_1": r_q4,
        "girl_lufs_raw": round(g_lufs, 2),
        "boy_lufs_raw": round(b_lufs, 2),
        "output_gain": round(gain, 4),
        "est_girl_lufs": round(g_lufs + 20 * math.log10(gain), 2),
        "est_boy_lufs": round(b_lufs + 20 * math.log10(gain), 2),
    }, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("sample")
    sp.add_argument("--ckpt", type=Path, required=True)
    sp.add_argument("--out", type=Path, default=Path("outputs/v4_3/samples"))
    sp.add_argument("--phase-noise", type=float, default=1.0)
    sp.add_argument("--device", default="cpu")

    ep = sub.add_parser("export")
    ep.add_argument("--ckpt", type=Path, required=True)
    ep.add_argument("--out-dir", type=Path, default=Path("outputs/v4_3"))
    ep.add_argument("--phase-noise", type=float, default=1.0)
    ep.add_argument("--target-lufs", type=float, default=-17.0)
    ep.add_argument("--version", default="4.3.0")
    ep.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")

    args = p.parse_args()
    if args.cmd == "sample":
        cmd_sample(args)
    else:
        cmd_export(args)


if __name__ == "__main__":
    main()
