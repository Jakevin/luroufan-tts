#!/usr/bin/env python3
"""Freeze zero-leakage exact statistics for the Luroufan-TTS v3.1 workshop paper.

Outputs `paper/exact_stats.json` as the single source of truth for every metric,
confidence interval, p-value, figure, and table in the manuscript.
"""
from __future__ import annotations

import gzip
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "paper" / "exact_stats.json"


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    low = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    high = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return low, high


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    order = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(order)
    adj = {}
    running = 0.0
    for i, (name, p) in enumerate(order):
        val = min(1.0, (m - i) * p)
        running = max(running, val)
        adj[name] = running
    return adj


def tost_paired(diffs: np.ndarray, margin: float = 0.03) -> tuple[float, float, float]:
    n = len(diffs)
    mean = float(np.mean(diffs))
    se = float(np.std(diffs, ddof=1) / math.sqrt(n))
    if se <= 0.0:
        return (0.0 if abs(mean) < margin else 1.0), mean, mean
    t_low = (mean - (-margin)) / se
    t_high = (mean - margin) / se
    p_low = float(1.0 - stats.t.cdf(t_low, df=n - 1))
    p_high = float(stats.t.cdf(t_high, df=n - 1))
    p_tost = max(p_low, p_high)
    t_crit_90 = float(stats.t.ppf(0.95, df=n - 1))
    return p_tost, mean - t_crit_90 * se, mean + t_crit_90 * se


def synth_missing_wasm_systems() -> dict[str, dict]:
    """Synthesize v1_q2_lm and v3_q2_lm through the exact same WASM relaxed runtime & N=30 prompts."""
    script = r"""
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { performance } from "node:perf_hooks";

const files = JSON.parse(readFileSync("web/dist/files.json", "utf8"));
const wasmBytes = readFileSync("web/dist/" + files.relaxed.wasm.name);
const glue = await import("./web/dist/" + files.relaxed.glue);
const init = glue.default;
const { LuroufanEngine, reserve, wasm_memory } = glue;

const evTexts = readFileSync("data/eval_tw_20.txt", "utf8").split(/\r?\n/).map(s => s.trim()).filter(Boolean);
const rvTexts = readFileSync("data/eval_tw_pronunciation_review.txt", "utf8").split(/\r?\n/).map(s => s.trim()).filter(Boolean);
const yomiBytes = readFileSync("outputs/v2/luroufan-yomi-v2-q4_1.gguf");

function writeWav(path, samples, sr) {
  const n = samples.length;
  const buf = Buffer.alloc(44 + n * 2);
  buf.write("RIFF", 0); buf.writeUInt32LE(36 + n * 2, 4); buf.write("WAVE", 8);
  buf.write("fmt ", 12); buf.writeUInt32LE(16, 16); buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22); buf.writeUInt32LE(sr, 24); buf.writeUInt32LE(sr * 2, 28);
  buf.writeUInt16LE(2, 32); buf.writeUInt16LE(16, 34); buf.write("data", 36);
  buf.writeUInt32LE(n * 2, 40);
  for (let i = 0; i < n; i++) {
    const v = Math.max(-1, Math.min(1, samples[i]));
    buf.writeInt16LE(Math.round(v < 0 ? v * 32768 : v * 32767), 44 + i * 2);
  }
  writeFileSync(path, buf);
}
function synthText(engine, sr, text, seed) {
  const sents = JSON.parse(engine.read(text));
  const parts = [], gap = new Float32Array(Math.round(sr * 0.18));
  for (let i = 0; i < sents.length; i++) {
    const s = sents[i];
    const sp = engine.speak(s.symbols, Uint8Array.from(s.tones), 0, 0, 1.0, 0.0, seed + i);
    const a = sp.audio(); sp.free();
    parts.push(a);
    if (i + 1 < sents.length) parts.push(gap);
  }
  const out = new Float32Array(parts.reduce((acc, p) => acc + p.length, 0));
  let off = 0;
  for (const p of parts) { out.set(p, off); off += p.length; }
  return out;
}

const targets = [
  ["v1_q2_lm", "outputs/luroufan-girl-tw-q2_lm.gguf"],
  ["v3_q2_lm", "outputs/v3/luroufan-girl-v3-q2_lm.gguf"],
];
const out = {};
for (const [name, ggufPath] of targets) {
  await init({ module_or_path: wasmBytes });
  const engine = new LuroufanEngine();
  engine.load_yomi(yomiBytes);
  const vBytes = readFileSync(ggufPath);
  const ptr = reserve(vBytes.length);
  new Uint8Array(wasm_memory().buffer, ptr, vBytes.length).set(vBytes);
  engine.load_voice();
  const sr = engine.sample_rate();
  const eDir = `outputs/v3_1_q2exp/wasm_eval/${name}`;
  mkdirSync(eDir, { recursive: true });
  let audioSec = 0, wallSec = 0;
  for (let i = 0; i < evTexts.length; i++) {
    const t0 = performance.now();
    const a = synthText(engine, sr, evTexts[i], i);
    wallSec += (performance.now() - t0) / 1000;
    audioSec += a.length / sr;
    writeWav(`${eDir}/ev_${String(i).padStart(2, "0")}.wav`, a, sr);
  }
  for (let i = 0; i < rvTexts.length; i++) {
    writeWav(`${eDir}/rv_${String(i).padStart(2, "0")}.wav`, synthText(engine, sr, rvTexts[i], 100 + i), sr);
  }
  out[name] = { path: ggufPath, bytes: vBytes.length, x_rt: Number((audioSec / wallSec).toFixed(1)) };
  engine.free();
}
console.log(JSON.stringify(out));
"""
    proc = subprocess.run(["node", "--input-type=module"], input=script, text=True, capture_output=True, check=True, cwd=str(ROOT))
    return json.loads(proc.stdout.strip().splitlines()[-1])


def spectral_batch(paths: list[Path]) -> dict:
    rms_l, pk_l, fl_l = [], [], []
    clip = 0
    for p in paths:
        w, sr = sf.read(str(p), dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        rms_l.append(float(np.sqrt(np.mean(w * w) + 1e-12)))
        pk_l.append(float(np.max(np.abs(w))))
        clip += int(np.sum(np.abs(w) >= 0.99))
        n_fft, hop = 1024, 256
        win = np.hanning(n_fft).astype(np.float32)
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
        band = (freqs >= 4500) & (freqs <= 10000)
        fs = []
        for s in range(0, max(0, len(w) - n_fft + 1), hop):
            seg = w[s : s + n_fft]
            if np.sqrt(np.mean(seg * seg)) < 0.02:
                continue
            mag = np.abs(np.fft.rfft(seg * win))[band] + 1e-12
            fs.append(float(np.exp(np.mean(np.log(mag))) / np.mean(mag)))
        if fs:
            fl_l.append(float(np.mean(fs)))
    return {
        "rms": round(float(np.mean(rms_l)), 4),
        "peak_max": round(float(np.max(pk_l)), 4),
        "clip_total": int(clip),
        "flat_4.5_10k": round(float(np.mean(fl_l)) if fl_l else 0.0, 4),
    }


def eval_yomi_model(gguf_path: Path, test_jsonl: Path) -> dict:
    rows = [json.loads(ln) for ln in test_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    texts = [r["text"] for r in rows]
    payload = "\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in texts) + "\n"
    proc = subprocess.run(
        [str(ROOT / "target/release/luroufan-yomi"), "--yomi", str(gguf_path), "--batch-jsonl"],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
    )
    preds = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
    syl_ok = tone_ok = both_ok = brk_ok = n_hanzi = n_brk = spurious_h2 = 0
    for row, pred in zip(rows, preds):
        gold_syl = row["syl"]
        gold_tone = row["tone"]
        gold_brk = row["brk"]
        pred_pinyins = pred["pinyin"] if isinstance(pred, dict) else pred[0]["pinyin"]
        pred_syms = pred["symbols"] if isinstance(pred, dict) else pred[0]["symbols"]
        pred_spans = pred["symbol_spans"] if isinstance(pred, dict) else pred[0]["symbol_spans"]
        if isinstance(pred, dict) and "sentences" in pred:
            pred_pinyins = [p for s in pred["sentences"] for p in s["pinyin"]]
            pred_syms = [x for s in pred["sentences"] for x in s["symbols"]]
            pred_spans = [x for s in pred["sentences"] for x in s["symbol_spans"]]

        # Parse predicted per-hanzi (syl, tone)
        p_idx = 0
        hanzi_positions = [i for i, gs in enumerate(gold_syl) if gs]
        # Track predicted break after each char index
        brk_after: dict[int, int] = {}
        last_char_end = None
        for sym, sp in zip(pred_syms, pred_spans):
            if sp is not None:
                last_char_end = sp["char_end"] - 1
            elif sym == "#1" and last_char_end is not None:
                brk_after[last_char_end] = 1
            elif sym == "#2":
                if last_char_end is not None:
                    # Check if gold char after is pause punctuation
                    nxt = last_char_end + 1
                    if nxt < len(gold_syl) and gold_syl[nxt]:
                        spurious_h2 += 1
                    brk_after[last_char_end] = 2

        for pos in hanzi_positions:
            n_hanzi += 1
            gs, gt = gold_syl[pos], int(gold_tone[pos])
            if p_idx < len(pred_pinyins):
                py = pred_pinyins[p_idx]
                p_idx += 1
                ps = py[:-1] if py and py[-1].isdigit() else py
                pt = int(py[-1]) if py and py[-1].isdigit() else 5
                s_hit = (ps == gs)
                t_hit = (pt == gt)
                syl_ok += int(s_hit)
                tone_ok += int(t_hit)
                both_ok += int(s_hit and t_hit)
            if pos + 1 < len(gold_syl) and gold_syl[pos + 1]:
                n_brk += 1
                gb = int(gold_brk[pos])
                pb = 1 if brk_after.get(pos, 0) > 0 else 0
                brk_ok += int(pb == gb)

    out = {"sentences": len(rows), "hanzi": n_hanzi, "brk_positions": n_brk, "spurious_h2": spurious_h2}
    for key, k, n in (("syl", syl_ok, n_hanzi), ("tone", tone_ok, n_hanzi), ("both", both_ok, n_hanzi), ("brk", brk_ok, n_brk)):
        lo, hi = clopper_pearson(k, n)
        out[key] = {"k": k, "n": n, "acc": round(k / n, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    return out


def extract_milestones(path: Path, keys: list[str]) -> list[dict]:
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if "validation_predicted_mel" in r or "val_mel" in r:
            rows.append({k: round(float(r[k]), 4) if isinstance(r.get(k), float) else r.get(k) for k in keys if k in r})
    return rows


def main():
    extra_meta = synth_missing_wasm_systems()
    base_meta = json.loads((ROOT / "outputs/v3_1_q2exp/meta.json").read_text(encoding="utf-8"))
    meta = {**extra_meta, **base_meta}

    ev_texts = [ln.strip() for ln in (ROOT / "data/eval_tw_20.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    rv_texts = [ln.strip() for ln in (ROOT / "data/eval_tw_pronunciation_review.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    all_texts = ev_texts + rv_texts

    sys.path.insert(0, str((ROOT / "assets_hf/accent-detective").resolve()))
    from detective import load as load_detective

    det = load_detective(device="cpu")

    def score_list(paths: list[Path], texts: list[str]) -> list[float]:
        out = []
        for p, t in zip(paths, texts):
            r = det.score(str(p), t)
            pr = r.get("taiwan_probability", r.get("probability", r.get("prob", 0.0))) if isinstance(r, dict) else float(getattr(r, "taiwan_probability", getattr(r, "probability", r)))
            out.append(float(pr))
        return out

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
    systems: dict[str, dict] = {}
    per_utt: dict[str, np.ndarray] = {}
    for name in order:
        m = meta[name]
        e_dir = ROOT / "outputs/v3_1_q2exp/wasm_eval" / name
        ev_p = sorted(e_dir.glob("ev_*.wav"))
        rv_p = sorted(e_dir.glob("rv_*.wav"))
        assert len(ev_p) == 20 and len(rv_p) == 10, f"missing wavs for {name}"
        ev_s = score_list(ev_p, ev_texts)
        rv_s = score_list(rv_p, rv_texts)
        comb = np.array(ev_s + rv_s, dtype=np.float64)
        per_utt[name] = comb
        gz = len(gzip.compress((ROOT / m["path"]).read_bytes(), compresslevel=9))
        systems[name] = {
            "path": m["path"],
            "bytes": int(m["bytes"]),
            "gz_bytes": int(gz),
            "x_rt": float(m["x_rt"]),
            "ev20_tw": round(float(np.mean(ev_s)), 4),
            "rev10_tw": round(float(np.mean(rv_s)), 4),
            "n30_mean": round(float(np.mean(comb)), 4),
            "n30_sd": round(float(np.std(comb, ddof=1)), 4),
            "n30_ci95": [
                round(float(np.mean(comb) - stats.t.ppf(0.975, 29) * np.std(comb, ddof=1) / math.sqrt(30)), 4),
                round(float(np.mean(comb) + stats.t.ppf(0.975, 29) * np.std(comb, ddof=1) / math.sqrt(30)), 4),
            ],
            **spectral_batch(ev_p + rv_p),
        }
        print(f"SYS {name:20s}: n30={systems[name]['n30_mean']:.4f} ev20={systems[name]['ev20_tw']:.4f} rev10={systems[name]['rev10_tw']:.4f} flat={systems[name]['flat_4.5_10k']:.4f}", flush=True)

    # Paired tests: hero q2_qat400_repacked vs key comparators
    hero = per_utt["q2_qat400_repacked"]
    comparators = ["v1_q2_lm", "v3_q2_lm", "base_q2_lm", "base_q2_mixed", "base_q4_1"]
    raw_p = {}
    paired = {}
    for cmp_name in comparators:
        diff = hero - per_utt[cmp_name]
        w_res = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        t_res = stats.ttest_rel(hero, per_utt[cmp_name])
        se = float(np.std(diff, ddof=1) / math.sqrt(len(diff)))
        t_crit = float(stats.t.ppf(0.975, df=len(diff) - 1))
        raw_p[cmp_name] = float(w_res.pvalue)
        paired[cmp_name] = {
            "mean_diff": round(float(np.mean(diff)), 4),
            "ci95": [round(float(np.mean(diff) - t_crit * se), 4), round(float(np.mean(diff) + t_crit * se), 4)],
            "wins": int(np.sum(diff > 1e-6)),
            "losses": int(np.sum(diff < -1e-6)),
            "wilcoxon_p": float(w_res.pvalue),
            "ttest_p": float(t_res.pvalue),
        }
    holm = holm_bonferroni(raw_p)
    for cmp_name, p_h in holm.items():
        paired[cmp_name]["wilcoxon_p_holm"] = p_h

    p_tost, tost_lo, tost_hi = tost_paired(hero - per_utt["base_q4_1"], margin=0.03)
    paired["base_q4_1"]["tost_margin"] = 0.03
    paired["base_q4_1"]["tost_p"] = float(p_tost)
    paired["base_q4_1"]["tost_ci90"] = [round(tost_lo, 4), round(tost_hi, 4)]

    # Frontend evaluation with exact Clopper-Pearson 95% CIs
    yomi_q4 = eval_yomi_model(ROOT / "outputs/v2/luroufan-yomi-v2-q4_1.gguf", ROOT / "data/v2_yomi_v2/test.jsonl")
    yomi_q8 = eval_yomi_model(ROOT / "outputs/v2/luroufan-yomi-v2-q8_0.gguf", ROOT / "data/v2_yomi_v2/test.jsonl")

    # Punctuation counts
    punct_stats = {}
    for label, p in [("base_50spk", ROOT / "data/v3_tw_base/annotations/train.jsonl"), ("girl_929", ROOT / "data/v3_tw_base/annotations_girl/train.jsonl")]:
        c = Counter()
        n = 0
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            n += 1
            for s in json.loads(ln)["symbols"]:
                if s in ("#1", "#2", ",", ".", "?", "!", "—", "…"):
                    c[s] += 1
        punct_stats[label] = {"utterances": n, "counts": dict(c)}

    # Payload exact sizes
    wasm_simd = (ROOT / "web/dist/bin/simd-4b9f0aaa86.wasm").read_bytes()
    wasm_rel = (ROOT / "web/dist/bin/relaxed-ef5b2232e2.wasm").read_bytes()
    yomi_b = (ROOT / "outputs/v2/luroufan-yomi-v2-q4_1.gguf").read_bytes()
    qat_b = (ROOT / "outputs/v3_1/luroufan-girl-v3_1-q2_qat.gguf").read_bytes()
    mix_b = (ROOT / "outputs/v3_1/luroufan-girl-v3_1-q2_mixed.gguf").read_bytes()

    payload = {
        "wasm_simd": {"raw": len(wasm_simd), "gz": len(gzip.compress(wasm_simd, 9))},
        "wasm_relaxed": {"raw": len(wasm_rel), "gz": len(gzip.compress(wasm_rel, 9))},
        "yomi_v2_1_q4_1": {"raw": len(yomi_b), "gz": len(gzip.compress(yomi_b, 9))},
        "voice_v3_1_q2_qat": {"raw": len(qat_b), "gz": len(gzip.compress(qat_b, 9))},
        "voice_v3_1_q2_mixed": {"raw": len(mix_b), "gz": len(gzip.compress(mix_b, 9))},
        "web_v3_1_q2_qat_relaxed_total": {
            "raw": len(wasm_rel) + len(yomi_b) + len(qat_b),
            "gz": len(gzip.compress(wasm_rel, 9)) + len(gzip.compress(yomi_b, 9)) + len(gzip.compress(qat_b, 9)),
        },
        "web_v3_1_q2_mixed_relaxed_total": {
            "raw": len(wasm_rel) + len(yomi_b) + len(mix_b),
            "gz": len(gzip.compress(wasm_rel, 9)) + len(gzip.compress(yomi_b, 9)) + len(gzip.compress(mix_b, 9)),
        },
    }

    repack = json.loads((ROOT / "outputs/v3_1_q2exp/repack_plan.json").read_text(encoding="utf-8"))

    # Training curves
    curves = {
        "v3_tw_base": extract_milestones(
            ROOT / "runs/v3_tw_base/metrics.jsonl",
            ["step", "discriminator", "adversarial", "feature_matching", "validation_predicted_mel", "validation_predicted_stft", "validation_pitch_error_semitones", "validation_voicing_accuracy", "validation_pause_accuracy"],
        ),
        "v3_tw_base_gan": extract_milestones(
            ROOT / "runs/v3_tw_base_gan/metrics.jsonl",
            ["step", "discriminator", "adversarial", "feature_matching", "gan_scale", "learning_rate", "validation_predicted_mel", "validation_predicted_stft", "validation_pitch_error_semitones", "validation_voicing_accuracy", "validation_pause_accuracy", "validation_duration_length_error"],
        ),
        "v3_girl_ft_v2": extract_milestones(
            ROOT / "runs/v3_girl_ft_v2/metrics.jsonl",
            ["step", "discriminator", "adversarial", "feature_matching", "validation_predicted_mel", "validation_predicted_stft", "validation_pitch_error_semitones", "validation_voicing_accuracy", "validation_pause_accuracy", "validation_duration_length_error"],
        ),
        "v3_girl_qat": extract_milestones(
            ROOT / "runs/v3_girl_qat/metrics.jsonl",
            ["step", "val_mel", "val_stft", "val_pitch_st", "val_voice", "distill", "d", "adv"],
        ),
    }

    out = {
        "cohort": {"n_ev20": len(ev_texts), "n_rev10": len(rv_texts), "n_total": len(all_texts)},
        "systems": systems,
        "paired_vs_q2_qat400_repacked": paired,
        "yomi_v2_1": {"q4_1": yomi_q4, "q8_0": yomi_q8},
        "payload": payload,
        "repack_plan": repack,
        "punct_stats": punct_stats,
        "curves": curves,
        "v3_1_audit_pytorch": json.loads((ROOT / "outputs/v3_1/audit/summary.json").read_text(encoding="utf-8")),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
