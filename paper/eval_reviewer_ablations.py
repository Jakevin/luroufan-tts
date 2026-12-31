#!/usr/bin/env python3
"""Evaluate P-Accept reviewer-requested ablations with zero leakage and exact parity.

Supports:
  --frontend-only   Run Table 1 baselines (OpenCC+pypinyin+jieba, yomi q4_1 --no-overrides)
  (default)         Run frontend baselines + synthesize/score q2_qat400_pure,
                    q2_qat400_nodistill, and fp32_teacher (outputs/v3_1/audit/ft_40500)
                    on the exact matched N=30 benchmark (Accent Detective + Whisper CER).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import jieba
import numpy as np
import opencc
import soundfile as sf
from pypinyin import Style, pinyin
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
STATS_PATH = ROOT / "paper" / "exact_stats.json"
CC = opencc.OpenCC("t2s")
DIGIT_MAP = str.maketrans("0123456789", "零一二三四五六七八九")
PUNCT_RE = re.compile(r"[\s，。！？、；：「」『』（）()《》〈〉,.!?;:\"'`~·\-—–…℃°$%]+")


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    low = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    high = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return low, high


def tost_paired(diffs: np.ndarray, margin: float = 0.03) -> tuple[float, float, float]:
    n = len(diffs)
    mean = float(np.mean(diffs))
    se = float(np.std(diffs, ddof=1) / math.sqrt(n))
    if se <= 0.0:
        return (0.0 if abs(mean) < margin else 1.0), mean, mean
    p_low = float(1.0 - stats.t.cdf((mean + margin) / se, df=n - 1))
    p_high = float(stats.t.cdf((mean - margin) / se, df=n - 1))
    t_crit_90 = float(stats.t.ppf(0.95, df=n - 1))
    return max(p_low, p_high), mean - t_crit_90 * se, mean + t_crit_90 * se


def normalize_asr(text: str) -> str:
    s = CC.convert(text.strip()).lower()
    s = s.replace("nt$", "新台币").replace("cm", "公分").replace("kg", "公斤").replace("℃", "度")
    s = s.translate(DIGIT_MAP)
    s = s.replace("么", "一").replace("两", "二")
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


def _pack_ci(name: str, k: int, n: int) -> dict:
    lo, hi = clopper_pearson(k, n)
    return {"k": k, "n": n, "acc": round(k / n, 4), "ci95": [round(lo, 4), round(hi, 4)]}


def eval_yomi_cli(gguf_path: Path, test_jsonl: Path, *, no_overrides: bool = False) -> dict:
    rows = [json.loads(ln) for ln in test_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    payload = "\n".join(json.dumps({"text": r["text"]}, ensure_ascii=False) for r in rows) + "\n"
    cmd = [str(ROOT / "target/release/luroufan-yomi"), "--yomi", str(gguf_path), "--batch-jsonl"]
    if no_overrides:
        cmd.append("--no-overrides")
    proc = subprocess.run(cmd, input=payload, capture_output=True, text=True, check=True)
    preds = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
    syl_ok = tone_ok = both_ok = brk_ok = n_hanzi = n_brk = spurious_h2 = 0
    for row, pred in zip(rows, preds):
        gold_syl, gold_tone, gold_brk = row["syl"], row["tone"], row["brk"]
        pred_pinyins = pred["pinyin"]
        pred_syms = pred["symbols"]
        pred_spans = pred["symbol_spans"]
        brk_after: dict[int, int] = {}
        last_char_end = None
        for sym, sp in zip(pred_syms, pred_spans):
            if sp is not None:
                last_char_end = sp["char_end"] - 1
            elif sym == "#1" and last_char_end is not None:
                brk_after[last_char_end] = 1
            elif sym == "#2" and last_char_end is not None:
                nxt = last_char_end + 1
                if nxt < len(gold_syl) and gold_syl[nxt]:
                    spurious_h2 += 1
                brk_after[last_char_end] = 2
        p_idx = 0
        for pos, gs in enumerate(gold_syl):
            if not gs:
                continue
            n_hanzi += 1
            gt = int(gold_tone[pos])
            if p_idx < len(pred_pinyins):
                py = pred_pinyins[p_idx]
                p_idx += 1
                ps = py[:-1] if py and py[-1].isdigit() else py
                pt = int(py[-1]) if py and py[-1].isdigit() else 5
                s_hit = ps == gs
                t_hit = pt == gt
                syl_ok += int(s_hit)
                tone_ok += int(t_hit)
                both_ok += int(s_hit and t_hit)
            if pos + 1 < len(gold_syl) and gold_syl[pos + 1]:
                n_brk += 1
                gb = int(gold_brk[pos])
                pb = 1 if brk_after.get(pos, 0) > 0 else 0
                brk_ok += int(pb == gb)
    return {
        "sentences": len(rows),
        "hanzi": n_hanzi,
        "brk_positions": n_brk,
        "spurious_h2": spurious_h2,
        "syl": _pack_ci("syl", syl_ok, n_hanzi),
        "tone": _pack_ci("tone", tone_ok, n_hanzi),
        "both": _pack_ci("both", both_ok, n_hanzi),
        "brk": _pack_ci("brk", brk_ok, n_brk),
    }


def eval_dict_opencc_pypinyin(test_jsonl: Path) -> dict:
    """Traditional Chinese -> OpenCC t2s -> pypinyin TONE3 + jieba word-boundary #1 breaks."""
    rows = [json.loads(ln) for ln in test_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    syl_ok = tone_ok = both_ok = brk_ok = n_hanzi = n_brk = 0
    errors_sample = []
    for row in rows:
        orig_text = row["text"]
        gold_syl, gold_tone, gold_brk = row["syl"], row["tone"], row["brk"]
        simp_chars = [CC.convert(ch) for ch in orig_text]
        simp_text = "".join(simp_chars)
        assert len(simp_text) == len(orig_text), f"len mismatch: {orig_text} -> {simp_text}"
        # Run jieba word segmentation on simplified text for #1 boundary positions
        words = list(jieba.cut(simp_text, cut_all=False))
        brk_after: set[int] = set()
        cursor = 0
        for w in words:
            cursor += len(w)
            if cursor > 0:
                brk_after.add(cursor - 1)
        pys = pinyin(simp_text, style=Style.TONE3, neutral_tone_with_five=True, heteronym=False, errors=lambda x: list(x))
        assert len(pys) == len(orig_text), f"py len mismatch: {len(pys)} vs {len(orig_text)}"
        for pos, gs in enumerate(gold_syl):
            if not gs:
                continue
            n_hanzi += 1
            gt = int(gold_tone[pos])
            raw_py = pys[pos][0].lower().replace("ü", "v")
            ps = raw_py[:-1] if raw_py and raw_py[-1].isdigit() else raw_py
            pt = int(raw_py[-1]) if raw_py and raw_py[-1].isdigit() else 5
            s_hit = ps == gs
            t_hit = pt == gt
            syl_ok += int(s_hit)
            tone_ok += int(t_hit)
            both_ok += int(s_hit and t_hit)
            if not (s_hit and t_hit) and len(errors_sample) < 15:
                errors_sample.append({"char": orig_text[pos], "gold": f"{gs}{gt}", "pred": f"{ps}{pt}"})
            if pos + 1 < len(gold_syl) and gold_syl[pos + 1]:
                n_brk += 1
                gb = int(gold_brk[pos])
                pb = 1 if pos in brk_after else 0
                brk_ok += int(pb == gb)
    return {
        "sentences": len(rows),
        "hanzi": n_hanzi,
        "brk_positions": n_brk,
        "spurious_h2": 0,
        "syl": _pack_ci("syl", syl_ok, n_hanzi),
        "tone": _pack_ci("tone", tone_ok, n_hanzi),
        "both": _pack_ci("both", both_ok, n_hanzi),
        "brk": _pack_ci("brk", brk_ok, n_brk),
        "sample_errors": errors_sample,
    }


def synth_wasm_systems(targets: list[tuple[str, str]]) -> dict[str, dict]:
    script = f"""
import {{ mkdirSync, readFileSync, writeFileSync }} from "node:fs";
import {{ performance }} from "node:perf_hooks";

const files = JSON.parse(readFileSync("web/dist/files.json", "utf8"));
const wasmBytes = readFileSync("web/dist/" + files.relaxed.wasm.name);
const glue = await import("./web/dist/" + files.relaxed.glue);
const init = glue.default;
const {{ LuroufanEngine, reserve, wasm_memory }} = glue;

const evTexts = readFileSync("data/eval_tw_20.txt", "utf8").split(/\\r?\\n/).map(s => s.trim()).filter(Boolean);
const rvTexts = readFileSync("data/eval_tw_pronunciation_review.txt", "utf8").split(/\\r?\\n/).map(s => s.trim()).filter(Boolean);
const yomiBytes = readFileSync("outputs/v2/luroufan-yomi-v2-q4_1.gguf");

function writeWav(path, samples, sr) {{
  const n = samples.length;
  const buf = Buffer.alloc(44 + n * 2);
  buf.write("RIFF", 0); buf.writeUInt32LE(36 + n * 2, 4); buf.write("WAVE", 8);
  buf.write("fmt ", 12); buf.writeUInt32LE(16, 16); buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22); buf.writeUInt32LE(sr, 24); buf.writeUInt32LE(sr * 2, 28);
  buf.writeUInt16LE(2, 32); buf.writeUInt16LE(16, 34); buf.write("data", 36);
  buf.writeUInt32LE(n * 2, 40);
  for (let i = 0; i < n; i++) {{
    const v = Math.max(-1, Math.min(1, samples[i]));
    buf.writeInt16LE(Math.round(v < 0 ? v * 32768 : v * 32767), 44 + i * 2);
  }}
  writeFileSync(path, buf);
}}
function synthText(engine, sr, text, seed) {{
  const sents = JSON.parse(engine.read(text));
  const parts = [], gap = new Float32Array(Math.round(sr * 0.18));
  for (let i = 0; i < sents.length; i++) {{
    const s = sents[i];
    const sp = engine.speak(s.symbols, Uint8Array.from(s.tones), 0, 0, 1.0, 0.0, seed + i);
    const a = sp.audio(); sp.free();
    parts.push(a);
    if (i + 1 < sents.length) parts.push(gap);
  }}
  const out = new Float32Array(parts.reduce((acc, p) => acc + p.length, 0));
  let off = 0;
  for (const p of parts) {{ out.set(p, off); off += p.length; }}
  return out;
}}

const targets = {json.dumps(targets)};
const out = {{}};
for (const [name, ggufPath] of targets) {{
  await init({{ module_or_path: wasmBytes }});
  const engine = new LuroufanEngine();
  engine.load_yomi(yomiBytes);
  const vBytes = readFileSync(ggufPath);
  const ptr = reserve(vBytes.length);
  new Uint8Array(wasm_memory().buffer, ptr, vBytes.length).set(vBytes);
  engine.load_voice();
  const sr = engine.sample_rate();
  const eDir = `outputs/v3_1_q2exp/wasm_eval/${{name}}`;
  mkdirSync(eDir, {{ recursive: true }});
  let audioSec = 0, wallSec = 0;
  for (let i = 0; i < evTexts.length; i++) {{
    const t0 = performance.now();
    const w = synthText(engine, sr, evTexts[i], 42);
    wallSec += (performance.now() - t0) / 1000;
    audioSec += w.length / sr;
    writeWav(`${{eDir}}/ev_${{String(i).padStart(2, "0")}}.wav`, w, sr);
  }}
  for (let i = 0; i < rvTexts.length; i++) {{
    const t0 = performance.now();
    const w = synthText(engine, sr, rvTexts[i], 42);
    wallSec += (performance.now() - t0) / 1000;
    audioSec += w.length / sr;
    writeWav(`${{eDir}}/rv_${{String(i).padStart(2, "0")}}.wav`, w, sr);
  }}
  out[name] = {{ path: ggufPath, bytes: vBytes.length, x_rt: Number((audioSec / wallSec).toFixed(1)) }};
  engine.free();
}}
console.log("WASM_META=" + JSON.stringify(out));
"""
    proc = subprocess.run(["node", "--input-type=module", "-e", script], cwd=ROOT, capture_output=True, text=True, check=True)
    for ln in proc.stdout.splitlines():
        if ln.startswith("WASM_META="):
            return json.loads(ln[len("WASM_META=") :])
    raise RuntimeError(f"Missing WASM_META in node output:\n{proc.stdout}\n{proc.stderr}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--frontend-only", action="store_true")
    args = p.parse_args()

    stats_data = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    test_jsonl = ROOT / "data/v2_yomi_v2/test.jsonl"
    yomi_q4_gguf = ROOT / "outputs/v2/luroufan-yomi-v2-q4_1.gguf"

    print("=== Frontend baselines (42 hard TW sentences) ===", flush=True)
    dict_res = eval_dict_opencc_pypinyin(test_jsonl)
    no_ov_res = eval_yomi_cli(yomi_q4_gguf, test_jsonl, no_overrides=True)
    full_res = eval_yomi_cli(yomi_q4_gguf, test_jsonl, no_overrides=False)
    stats_data["yomi_baselines"] = {
        "dict_opencc_pypinyin_jieba": dict_res,
        "yomi_q4_1_no_overrides": no_ov_res,
        "yomi_q4_1_full_check": full_res,
    }
    for k, v in stats_data["yomi_baselines"].items():
        print(
            f"  {k:28s}: syl={v['syl']['k']}/{v['syl']['n']} ({v['syl']['acc']*100:.2f}%) "
            f"tone={v['tone']['k']}/{v['tone']['n']} ({v['tone']['acc']*100:.2f}%) "
            f"both={v['both']['k']}/{v['both']['n']} ({v['both']['acc']*100:.2f}%) "
            f"brk={v['brk']['k']}/{v['brk']['n']} ({v['brk']['acc']*100:.2f}%) h2={v['spurious_h2']}",
            flush=True,
        )
    STATS_PATH.write_text(json.dumps(stats_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.frontend_only:
        return

    # 2. Synthesize new WASM ablation models
    wasm_targets = [
        ("q2_qat400_pure", "outputs/v3_1_q2exp/v3_1-q2_qat400_pure.gguf"),
        ("q2_qat400_nodistill", "outputs/v3_1_q2exp/v3_1-q2_qat400_nodistill.gguf"),
    ]
    print("=== Synthesizing WASM relaxed N=30 for new QAT ablations ===", flush=True)
    wasm_meta = synth_wasm_systems(wasm_targets)
    print(json.dumps(wasm_meta, indent=2), flush=True)

    # 3. Accent Detective + spectral stats
    ev_texts = [ln.strip() for ln in (ROOT / "data/eval_tw_20.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    rv_texts = [ln.strip() for ln in (ROOT / "data/eval_tw_pronunciation_review.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    all_texts = ev_texts + rv_texts
    pure_zh_idx = [i for i, t in enumerate(all_texts) if not re.search(r"[0-9A-Za-z%$℃]", t)]
    refs = [normalize_asr(t) for t in all_texts]

    sys.path.insert(0, str((ROOT / "assets_hf/accent-detective").resolve()))
    from detective import load as load_detective

    det = load_detective(device="cpu")

    eval_dirs = {
        "q2_qat400_repacked": ROOT / "outputs/v3_1_q2exp/wasm_eval/q2_qat400_repacked",
        "q2_qat400_pure": ROOT / "outputs/v3_1_q2exp/wasm_eval/q2_qat400_pure",
        "q2_qat400_nodistill": ROOT / "outputs/v3_1_q2exp/wasm_eval/q2_qat400_nodistill",
        "fp32_teacher": ROOT / "outputs/v3_1/audit/ft_40500",
    }

    per_utt_accent: dict[str, np.ndarray] = {}
    new_systems: dict[str, dict] = {}
    for name, e_dir in eval_dirs.items():
        ev_p = sorted(e_dir.glob("ev_*.wav"))
        rv_p = sorted(e_dir.glob("rv_*.wav"))
        assert len(ev_p) == 20 and len(rv_p) == 10, f"{name}: bad wav counts {len(ev_p)}, {len(rv_p)}"
        ev_s = []
        rv_s = []
        for p, t in zip(ev_p, ev_texts):
            r = det.score(str(p), t)
            ev_s.append(float(r.get("taiwan_probability", r.get("probability", r.get("prob", 0.0))) if isinstance(r, dict) else r))
        for p, t in zip(rv_p, rv_texts):
            r = det.score(str(p), t)
            rv_s.append(float(r.get("taiwan_probability", r.get("probability", r.get("prob", 0.0))) if isinstance(r, dict) else r))
        comb = np.array(ev_s + rv_s, dtype=np.float64)
        per_utt_accent[name] = comb
        if name == "q2_qat400_repacked":
            print(f"  [parity check] q2_qat400_repacked n30={np.mean(comb):.4f} (stored={stats_data['systems'][name]['n30_mean']:.4f})", flush=True)
            continue
        if name == "fp32_teacher":
            fp32_path = ROOT / "runs/v3_girl_ft_v2/step_040500/model.safetensors"
            nbytes = fp32_path.stat().st_size
            gz_bytes = None
            x_rt = None
            rel_path = str(fp32_path.relative_to(ROOT))
        else:
            m = wasm_meta[name]
            nbytes = int(m["bytes"])
            gz_bytes = len(gzip.compress((ROOT / m["path"]).read_bytes(), compresslevel=9))
            x_rt = float(m["x_rt"])
            rel_path = m["path"]
        sd = float(np.std(comb, ddof=1))
        mean = float(np.mean(comb))
        t_crit = float(stats.t.ppf(0.975, 29))
        new_systems[name] = {
            "path": rel_path,
            "bytes": nbytes,
            "gz_bytes": gz_bytes,
            "x_rt": x_rt,
            "ev20_tw": round(float(np.mean(ev_s)), 4),
            "rev10_tw": round(float(np.mean(rv_s)), 4),
            "n30_mean": round(mean, 4),
            "n30_sd": round(sd, 4),
            "n30_ci95": [
                round(mean - t_crit * sd / math.sqrt(30), 4),
                round(mean + t_crit * sd / math.sqrt(30), 4),
            ],
            **spectral_batch(ev_p + rv_p),
        }
        print(f"  SYS {name:22s}: n30={mean:.4f} ev20={np.mean(ev_s):.4f} rev10={np.mean(rv_s):.4f} flat={new_systems[name]['flat_4.5_10k']:.4f} clip={new_systems[name]['clip_total']}", flush=True)

    # 4. Paired comparisons vs hero q2_qat400_repacked (outside primary m=5 Holm family)
    hero = per_utt_accent["q2_qat400_repacked"]
    paired_extra = {}
    for cmp_name in ("q2_qat400_pure", "q2_qat400_nodistill", "fp32_teacher"):
        diff = hero - per_utt_accent[cmp_name]
        w_res = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        se = float(np.std(diff, ddof=1) / math.sqrt(len(diff)))
        t_crit = float(stats.t.ppf(0.975, df=len(diff) - 1))
        entry = {
            "mean_diff": round(float(np.mean(diff)), 4),
            "ci95": [round(float(np.mean(diff) - t_crit * se), 4), round(float(np.mean(diff) + t_crit * se), 4)],
            "wins": int(np.sum(diff > 1e-6)),
            "losses": int(np.sum(diff < -1e-6)),
            "wilcoxon_p": float(w_res.pvalue),
        }
        p_tost, tost_lo, tost_hi = tost_paired(diff, margin=0.03)
        entry["tost_margin"] = 0.03
        entry["tost_p"] = float(p_tost)
        entry["tost_ci90"] = [round(tost_lo, 4), round(tost_hi, 4)]
        paired_extra[cmp_name] = entry
        print(f"  PAIRED hero vs {cmp_name:20s}: diff={entry['mean_diff']:+.4f} ({entry['wins']}/{entry['losses']}) p_wilcox={entry['wilcoxon_p']:.4g} p_tost={entry['tost_p']:.4g}", flush=True)

    # 5. Whisper large-v3-turbo CER for the 3 new systems (+ hero check)
    import whisper

    t0 = time.monotonic()
    print("=== Running Whisper large-v3-turbo CER on new systems ===", flush=True)
    wmodel = whisper.load_model("turbo", device="cpu")
    cer_extra = {}
    for name in ("q2_qat400_pure", "q2_qat400_nodistill", "fp32_teacher"):
        e_dir = eval_dirs[name]
        wavs = sorted(e_dir.glob("ev_*.wav")) + sorted(e_dir.glob("rv_*.wav"))
        edits, ref_lens, utt_cers = [], [], []
        for wav, ref in zip(wavs, refs):
            res = wmodel.transcribe(
                str(wav),
                language="zh",
                temperature=0.0,
                fp16=False,
                initial_prompt="以下是繁體中文台灣國語句子。",
                condition_on_previous_text=False,
            )
            hyp = normalize_asr(res["text"])
            ed = levenshtein(ref, hyp)
            edits.append(ed)
            ref_lens.append(len(ref))
            utt_cers.append(ed / max(len(ref), 1))
        arr = np.array(utt_cers, dtype=np.float64)
        tot_ed, tot_len = sum(edits), sum(ref_lens)
        pz_ed = sum(edits[i] for i in pure_zh_idx)
        pz_len = sum(ref_lens[i] for i in pure_zh_idx)
        cer_extra[name] = {
            "corpus_cer_pct": round(100.0 * tot_ed / tot_len, 2),
            "edits": int(tot_ed),
            "ref_chars": int(tot_len),
            "pure_zh_n": len(pure_zh_idx),
            "pure_zh_cer_pct": round(100.0 * pz_ed / pz_len, 2),
            "pure_zh_edits": int(pz_ed),
            "pure_zh_chars": int(pz_len),
            "utt_mean_pct": round(100.0 * float(np.mean(arr)), 2),
            "utt_sd_pct": round(100.0 * float(np.std(arr, ddof=1)), 2),
        }
        print(f"  CER {name:22s}: all={cer_extra[name]['corpus_cer_pct']:.2f}% ({tot_ed}/{tot_len}) | zh={cer_extra[name]['pure_zh_cer_pct']:.2f}% ({pz_ed}/{pz_len})", flush=True)
    print(f"Whisper done in {time.monotonic() - t0:.1f}s", flush=True)

    # 6. Training curve milestones for nodistill
    nd_metrics = ROOT / "runs/v3_girl_qat_nodistill/metrics.jsonl"
    nd_curve = []
    if nd_metrics.is_file():
        for ln in nd_metrics.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if "val_mel" in r:
                nd_curve.append({k: round(float(r[k]), 4) if isinstance(r.get(k), float) else r.get(k) for k in ("step", "val_mel", "val_stft", "val_pitch_st", "val_voice", "d", "adv") if k in r})

    stats_data["reviewer_ablations"] = {
        "systems": new_systems,
        "paired_vs_q2_qat400_repacked": paired_extra,
        "whisper_cer": cer_extra,
        "v3_girl_qat_nodistill_curve": nd_curve,
    }
    STATS_PATH.write_text(json.dumps(stats_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated {STATS_PATH}")


if __name__ == "__main__":
    main()
