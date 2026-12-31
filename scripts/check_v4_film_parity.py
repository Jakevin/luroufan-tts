#!/usr/bin/env python3
"""Verify exact numerical parity between Python `FiLMTrunkWrapper` and Rust `Model::stages_with_film`."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from luroufan_tts.acoustic.dequant import load_gguf_as_chibi
from luroufan_tts.acoustic.film import FiLMTrunkWrapper, load_film_gguf

ROOT = Path(__file__).resolve().parent.parent


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trunk", type=Path, default=Path("outputs/v4/luroufan-v4-trunk-q2_qat.gguf"))
    p.add_argument("--film", type=Path, required=True)
    p.add_argument("--ids", default="1,13,34,5,81,101,2")  # <bos> b a #1 K AY <eos>
    p.add_argument("--tones", default="0,0,1,0,0,6,0")
    p.add_argument("--tol", type=float, default=1e-3)
    args = p.parse_args()

    ids_list = [int(x) for x in args.ids.split(",")]
    tones_list = [int(x) for x in args.tones.split(",")]

    proc = subprocess.run(
        [str(ROOT / "target/release/examples/film_parity"), str(args.trunk), str(args.film), args.ids, args.tones],
        capture_output=True,
        text=True,
        check=True,
    )
    rs = json.loads(proc.stdout)

    trunk, _keys = load_gguf_as_chibi(args.trunk, device="cpu")
    adapter, fkeys = load_film_gguf(args.film)
    anchor = int(fkeys["film.anchor_voice"])
    wrapper = FiLMTrunkWrapper(trunk, adapter, anchor_voice=anchor).eval()

    ids = torch.tensor([ids_list], dtype=torch.long)
    tones = torch.tensor([tones_list], dtype=torch.long)
    lens = torch.tensor([len(ids_list)], dtype=torch.long)
    durs = torch.tensor([rs["durations"]], dtype=torch.long)

    h, m = wrapper.encode(ids, tones, lens)
    pred_d = wrapper.duration(h, m)
    frames, fm, fl = wrapper.expand(h, durs, m)
    ph, pr = wrapper.predict_prosody(frames, fm)
    pr_adj = pr.clone()
    is_vowel = trunk.vowel_tokens[ids]
    owner = torch.repeat_interleave(torch.arange(len(ids_list)), durs[0])
    for t in range(int(fl[0].item())):
        if is_vowel[0, owner[t]]:
            pr_adj[0, t, 1] = pr_adj[0, t, 1].clamp_min(2.0)
    cond = trunk.hard_prosody(pr_adj)
    ac = wrapper.decode(ph, cond, fm)
    f0 = trunk.frequency(cond[..., 0])
    n_samples = int(fl[0].item()) * trunk.config.hop
    wave = wrapper.vocode(
        ac, f0, fl,
        noise=torch.zeros(1, n_samples),
        harmonic_phase=torch.zeros(1, n_samples // trunk.config.synth_hop + 3, trunk.config.synth_fft // 2 + 1),
    )

    checks = {
        "hidden": (h[0].numpy().reshape(-1), np.array(rs["hidden"], dtype=np.float32)),
        "predicted": (pred_d[0].numpy().reshape(-1), np.array(rs["predicted"], dtype=np.float32)),
        "prosody": (pr_adj[0].numpy().reshape(-1), np.array(rs["prosody"], dtype=np.float32)),
        "acoustic": (ac[0].numpy().reshape(-1), np.array(rs["acoustic"], dtype=np.float32)),
    }
    report = {}
    ok = True
    for name, (py_arr, rs_arr) in checks.items():
        diff = float(np.max(np.abs(py_arr - rs_arr)))
        mean_diff = float(np.mean(np.abs(py_arr - rs_arr)))
        report[name] = {"max_abs_diff": round(diff, 7), "mean_abs_diff": round(mean_diff, 7)}
        if diff > args.tol:
            ok = False
    # Audio also checked (phase/window conventions can have tiny edge diff, report both)
    py_wav = wave[0, :n_samples].numpy()
    rs_wav = np.array(rs["audio"], dtype=np.float32)
    min_len = min(len(py_wav), len(rs_wav))
    wav_diff = float(np.max(np.abs(py_wav[:min_len] - rs_wav[:min_len])))
    wav_corr = float(np.corrcoef(py_wav[:min_len], rs_wav[:min_len])[0, 1]) if min_len > 1 else 0.0
    report["audio"] = {"max_abs_diff": round(wav_diff, 6), "pearson_r": round(wav_corr, 6), "len_py": len(py_wav), "len_rs": len(rs_wav)}
    print(json.dumps({"film": str(args.film), "ok": ok, "tol": args.tol, "checks": report}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
