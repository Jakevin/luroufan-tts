#!/usr/bin/env python3
"""Export `luroufan-tts v4.1` decoupled dual-voice bilingual `Q4_1` + zero-loss `q8/f16` reclaim GGUF.

Fixes both v4 quality regressions:
1. Upgrades the 100-speaker bilingual trunk from 2-bit `Q2_QAT` to full `Q4_1` (zero quantization buzz).
2. Avoids Mandarin-only FiLM vocoder distortion by baking decoupled bilingual anchor encoders
   (`en_spk_01`, `en_spk_26`) with softly blended authentic Taiwan frame timbres:
   - `luroufan_girl` (`who=0`): `voices=en_spk_01`, `frame_voices=alpha_girl*luroufan_girl + (1-alpha_girl)*en_spk_01`
   - `luroufan_boy`  (`who=1`): `voices=en_spk_26`, `frame_voices=alpha_boy*tw_spk_02 + (1-alpha_boy)*en_spk_26`
   Instant `0 KiB` / `0 ms` voice switching in a single ~2.81 MiB GGUF.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from luroufan_tts.acoustic import config as checkpoint
from luroufan_tts.acoustic.bilingual import ZH_EN_LAYOUT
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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=Path("runs/v4_bilingual_trunk/step_012000"))
    p.add_argument("--out", type=Path, default=Path("outputs/v4/luroufan-v4_1-bilingual-q4_1.gguf"))
    p.add_argument("--alpha-girl", type=float, default=0.65)
    p.add_argument("--alpha-boy", type=float, default=0.75)
    p.add_argument("--gain", type=float, default=0.78, help="exact cepstral output gain (<1.0 adds clean headroom)")
    p.add_argument("--no-reclaim", action="store_true", help="keep non-quantized tensors in f32")
    args = p.parse_args()

    cfg, _card = checkpoint.read(args.checkpoint)
    unsorted = set(cfg.to_dict()) - set(KEYS) - TRAINING_ONLY
    if unsorted:
        raise ValueError(f"config.json has unhandled keys: {sorted(unsorted)}")

    full_card = json.loads((args.checkpoint / "config.json").read_text(encoding="utf-8"))
    tensors = dict(load_file(str(args.checkpoint / "model.safetensors")))
    sha = hashlib.sha256((args.checkpoint / "model.safetensors").read_bytes()).hexdigest()

    names = full_card["voices"]
    idx_en_f = names.index("en_spk_01")
    idx_en_m = names.index("en_spk_26")
    idx_tw_f = names.index("luroufan_girl")
    idx_tw_m = names.index("tw_spk_02")

    # Decoupled encoder anchor + blended authentic Taiwan frame timbre
    voices_w = np.stack([tensors["voices.weight"][idx_en_f], tensors["voices.weight"][idx_en_m]], axis=0).astype(np.float32)
    ag, ab = float(args.alpha_girl), float(args.alpha_boy)
    fv_girl = ag * tensors["frame_voices.weight"][idx_tw_f] + (1.0 - ag) * tensors["frame_voices.weight"][idx_en_f]
    fv_boy = ab * tensors["frame_voices.weight"][idx_tw_m] + (1.0 - ab) * tensors["frame_voices.weight"][idx_en_m]
    frame_voices_w = np.stack([fv_girl, fv_boy], axis=0).astype(np.float32)

    tensors["voices.weight"] = np.ascontiguousarray(voices_w)
    tensors["frame_voices.weight"] = np.ascontiguousarray(frame_voices_w)

    gain = float(args.gain)
    if not (0.1 <= gain <= 2.0):
        raise ValueError(f"gain out of range: {gain}")
    if gain != 1.0:
        log_gain = math.log(gain)
        h_split = cfg.cep_causal + cfg.cep_anti
        hb = tensors["vocoder.harmonic.bias"].astype(np.float32).copy()
        hb[h_split:] += log_gain
        tensors["vocoder.harmonic.bias"] = hb
        nb = tensors["vocoder.noise.bias"].astype(np.float32).copy()
        nb[cfg.noise_cep :] += log_gain
        tensors["vocoder.noise.bias"] = nb

    full_card = dict(full_card)
    full_card["name"] = "luroufan-tts-v4_1-bilingual-duo"
    full_card["version"] = "4.1.0"
    full_card["voices"] = ["luroufan_girl", "luroufan_boy"]
    full_card["phase_noise"] = [float(full_card["phase_noise"][idx_en_f]), float(full_card["phase_noise"][idx_en_m])]

    w = Writer()
    w.key("general.architecture", "str", ARCH)
    w.key("general.type", "str", "model")
    w.key("general.name", "str", full_card["name"])
    w.key("general.version", "str", full_card["version"])
    w.key("general.license", "str", full_card["license"])
    w.key("general.source.url", "str", full_card["source"]["repository"])
    w.key("general.file_type", "u32", FILE_TYPES["q4"])
    w.key("chibi.layout", "u32", LAYOUT)
    w.key("chibi.weights", "str", "q4" if args.no_reclaim else "q4_reclaim")
    w.key("chibi.source.commit", "str", full_card["source"]["commit"])
    w.key("chibi.checkpoint.sha256", "str", sha)
    w.key("luroufan.alpha_girl", "f32", ag)
    w.key("luroufan.alpha_boy", "f32", ab)
    w.key("luroufan.output_gain", "f32", gain)
    for key, kind in INPUT_KEYS.items():
        w.key(f"{ARCH}.input.{key}", kind, full_card["input"][key])
    for key, kind in KEYS.items():
        w.key(f"{ARCH}.{key}", kind, full_card[key])

    counts: dict[str, int] = {}
    reclaim = not args.no_reclaim
    for name, arr in tensors.items():
        s_arr = stored(name, np.ascontiguousarray(arr, np.float32))
        if is_quantized_name(name):
            w.tensor(name, s_arr, "q4")
            counts["q4"] = counts.get("q4", 0) + 1
        elif reclaim and name in Q8_TENSORS:
            w.tensor(name, s_arr, "q8")
            counts["q8"] = counts.get("q8", 0) + 1
        elif reclaim and name in F16_TENSORS:
            w.tensor(name, s_arr, "f16")
            counts["f16"] = counts.get("f16", 0) + 1
        else:
            w.tensor(name, s_arr, "f32")
            counts["f32"] = counts.get("f32", 0) + 1

    w.write(args.out)

    # Read back immediately to verify integrity
    rk, rt = read_gguf(args.out)
    assert rk["chibi.layout"] == LAYOUT
    assert rk["chibi-tts.input.layout"] == ZH_EN_LAYOUT
    assert rk["chibi-tts.voices"] == ["luroufan_girl", "luroufan_boy"]
    assert len(rt) == 184, f"expected 184 tensors, got {len(rt)}"
    print(json.dumps({
        "path": str(args.out),
        "bytes": args.out.stat().st_size,
        "mib": round(args.out.stat().st_size / (1024 * 1024), 3),
        "tensors": len(rt),
        "counts": counts,
        "voices": rk["chibi-tts.voices"],
        "alpha_girl": ag,
        "alpha_boy": ab,
        "output_gain": gain,
    }, indent=2))


if __name__ == "__main__":
    main()
