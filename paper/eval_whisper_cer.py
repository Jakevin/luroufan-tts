#!/usr/bin/env python3
"""Independent Whisper large-v3-turbo CER evaluation across all 10 matched N=30 systems.

Updates `paper/exact_stats.json` in place with:
- `whisper_cer`: corpus CER, pure-ZH (n=24) CER, per-utt mean±SD, paired Wilcoxon + Holm p-values
- `repack_plan.reclaim_bytes_saved` corrected to single-voice exact value (82,560 B)
- `payload.v1_legacy_relaxed` exact byte count (4,568,929 B = 4.36 MiB)
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import numpy as np
import opencc
import torch
import whisper
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
STATS_PATH = ROOT / "paper" / "exact_stats.json"
CC = opencc.OpenCC("t2s")
DIGIT_MAP = str.maketrans("0123456789", "零一二三四五六七八九")
# Remove punctuation and whitespace (keep CJK + ASCII letters + converted digits)
PUNCT_RE = re.compile(r"[\s，。！？、；：「」『』（）()《》〈〉,.!?;:\"'`~·\-—–…℃°$%]+")


def normalize(text: str) -> str:
    s = CC.convert(text.strip()).lower()
    s = s.replace("nt$", "新台币").replace("cm", "公分").replace("kg", "公斤").replace("℃", "度")
    s = s.translate(DIGIT_MAP)
    s = s.replace("台", "台").replace("里", "里").replace("么", "一").replace("两", "二")
    s = PUNCT_RE.sub("", s)
    return s


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    order = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(order)
    adj = {}
    running = 0.0
    for i, (name, p) in enumerate(order):
        running = max(running, min(1.0, (m - i) * p))
        adj[name] = running
    return adj


def main() -> None:
    t0 = time.monotonic()
    ev_texts = [ln.strip() for ln in (ROOT / "data/eval_tw_20.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    rv_texts = [ln.strip() for ln in (ROOT / "data/eval_tw_pronunciation_review.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    all_texts = ev_texts + rv_texts
    pure_zh_idx = [i for i, t in enumerate(all_texts) if not re.search(r"[0-9A-Za-z%$℃]", t)]
    refs = [normalize(t) for t in all_texts]
    print(f"Loaded {len(all_texts)} refs ({len(pure_zh_idx)} pure-ZH)", flush=True)

    device = "cpu"
    print(f"Loading Whisper large-v3-turbo on {device}...", flush=True)
    model = whisper.load_model("turbo", device=device)

    order = [
        "v1_q2_lm",
        "v3_q2_lm",
        "base_q2_lm",
        "q2_imatrix",
        "q2_repacked",
        "q2_qat800_pure",
        "q2_qat400_repacked",
        "q2_qat800_repacked",
        "base_q2_mixed",
        "base_q4_1",
    ]
    cer_out = {}
    per_utt: dict[str, np.ndarray] = {}
    for name in order:
        e_dir = ROOT / "outputs/v3_1_q2exp/wasm_eval" / name
        wavs = sorted(e_dir.glob("ev_*.wav")) + sorted(e_dir.glob("rv_*.wav"))
        assert len(wavs) == 30, f"{name}: expected 30 wavs, got {len(wavs)}"
        edits = []
        ref_lens = []
        utt_cers = []
        hyps = []
        for wav, ref in zip(wavs, refs):
            res = model.transcribe(
                str(wav),
                language="zh",
                temperature=0.0,
                fp16=False,
                initial_prompt="以下是繁體中文台灣國語句子。",
                condition_on_previous_text=False,
            )
            hyp = normalize(res["text"])
            ed = levenshtein(ref, hyp)
            edits.append(ed)
            ref_lens.append(len(ref))
            utt_cers.append(ed / max(len(ref), 1))
            hyps.append(res["text"].strip())
        arr = np.array(utt_cers, dtype=np.float64)
        per_utt[name] = arr
        tot_ed = sum(edits)
        tot_len = sum(ref_lens)
        pz_ed = sum(edits[i] for i in pure_zh_idx)
        pz_len = sum(ref_lens[i] for i in pure_zh_idx)
        cer_out[name] = {
            "corpus_cer_pct": round(100.0 * tot_ed / tot_len, 2),
            "edits": tot_ed,
            "ref_chars": tot_len,
            "pure_zh_n": len(pure_zh_idx),
            "pure_zh_cer_pct": round(100.0 * pz_ed / pz_len, 2),
            "pure_zh_edits": pz_ed,
            "pure_zh_chars": pz_len,
            "utt_mean_pct": round(100.0 * float(np.mean(arr)), 2),
            "utt_sd_pct": round(100.0 * float(np.std(arr, ddof=1)), 2),
            "sample_hyps_ev0_ev1": hyps[:2],
        }
        print(
            f"CER {name:20s}: corpus={cer_out[name]['corpus_cer_pct']:5.2f}% ({tot_ed}/{tot_len}) | "
            f"pure_zh={cer_out[name]['pure_zh_cer_pct']:5.2f}% ({pz_ed}/{pz_len})",
            flush=True,
        )

    hero = per_utt["q2_qat400_repacked"]
    comparators = ["v1_q2_lm", "v3_q2_lm", "base_q2_lm", "base_q2_mixed", "base_q4_1"]
    paired = {}
    raw_p = {}
    for cmp_name in comparators:
        diff = hero - per_utt[cmp_name]  # negative = lower CER = better
        if np.allclose(diff, 0.0):
            p = 1.0
        else:
            p = float(stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
        raw_p[cmp_name] = p
        paired[cmp_name] = {
            "mean_diff_pp": round(100.0 * float(np.mean(diff)), 2),
            "better_utts": int(np.sum(diff < -1e-9)),
            "worse_utts": int(np.sum(diff > 1e-9)),
            "ties": int(np.sum(np.abs(diff) <= 1e-9)),
            "wilcoxon_p": p,
        }
    holm = holm_bonferroni(raw_p)
    for k, ph in holm.items():
        paired[k]["wilcoxon_p_holm"] = ph

    # Update exact_stats.json cleanly
    data = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    data["whisper_cer"] = {
        "model": "openai-whisper large-v3-turbo (cpu fp32, temperature=0.0)",
        "normalization": "OpenCC t2s, lower, nt$/cm/kg/℃ mapped, ASCII digits -> Chinese digits, 两->二, 么->一, strip punct/whitespace",
        "elapsed_s": round(time.monotonic() - t0, 1),
        "systems": cer_out,
        "paired_vs_q2_qat400_repacked": paired,
    }
    # Fix single-voice reclaim_bytes_saved (was leftover 50-speaker 120,224 B)
    data["repack_plan"]["reclaim_bytes_saved"] = data["repack_plan"]["extra_bytes"]
    # Record exact v1 legacy relaxed bytes (wasm 1,845,761 + yomi 1,015,008 + voice 1,708,160)
    data["payload"]["v1_legacy_relaxed_total"] = {
        "wasm_relaxed": 1845761,
        "yomi_q2_lm": 1015008,
        "voice_q2_lm": 1708160,
        "raw": 1845761 + 1015008 + 1708160,
    }
    STATS_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated {STATS_PATH} in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
