#!/usr/bin/env python3
"""Batch synthesize 600 modern conversational EN clips each for `luroufan_girl` and `tw_spk_02`
using Apache-2.0 `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16`, then run 3-stage strict QC:
1. Audio hygiene (24 kHz mono, trim excessive silence, -1.5 dB peak norm, 1.2-11.0s)
2. Whisper `turbo` EN ASR gate (`WER <= 8%`)
3. `torchfcpe` features + MFA `english_us_arpa` alignment

Subcommands:
  synth    -- Run inside `.venv_qwen_tts/bin/python`
  qc-mfa   -- Run inside `.venv/bin/python`
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "data/v4_2_qwen"
REFS_JSON = BASE / "refs/refs.json"
PROMPTS_JSON = BASE / "prompts_en_600.json"
RAW_WAV_DIR = BASE / "wavs_raw"
CLEAN_WAV_DIR = BASE / "wavs"
QC_JSONL = BASE / "qc_passed.jsonl"
FEAT_DIR = BASE / "features"
MFA_CORPUS = BASE / "mfa_corpus"
MFA_DICT = BASE / "mfa_dict.txt"
MFA_TEXTGRIDS = BASE / "mfa_textgrids"
ALIGN_JSONL = BASE / "en_qwen_alignments.jsonl"
MFA_BIN = ROOT / "mfa_env/bin/mfa"
MFA_MODEL = ROOT / "mfa_models/english_us_arpa.zip"


def normalize_en(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9'\s]", " ", s.lower())).strip()


def lev(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1]


def cmd_synth(args: argparse.Namespace) -> None:
    from mlx_audio.tts.utils import load_model

    refs = json.loads(REFS_JSON.read_text(encoding="utf-8"))
    prompts: list[str] = json.loads(PROMPTS_JSON.read_text(encoding="utf-8"))
    if args.limit > 0:
        prompts = prompts[: args.limit]
    speakers = [s.strip() for s in args.speakers.split(",") if s.strip()]

    t0 = time.monotonic()
    print(f"Loading {args.model} (mode={args.mode}, temp={args.temperature})...", flush=True)
    model = load_model(args.model)
    sr = int(model.sample_rate)
    print(f"Model loaded in {time.monotonic() - t0:.1f}s (sr={sr})", flush=True)

    for spk in speakers:
        sdir = RAW_WAV_DIR / spk
        sdir.mkdir(parents=True, exist_ok=True)
        rwav = refs[spk]["ref_wav"]
        rtxt = refs[spk]["ref_text"] if args.mode == "icl" else None
        done = 0
        skipped = 0
        ts = time.monotonic()
        for i, txt in enumerate(prompts):
            out_wav = sdir / f"qwen_en_{i:04d}.wav"
            meta_p = sdir / f"qwen_en_{i:04d}.json"
            if out_wav.is_file() and meta_p.is_file() and out_wav.stat().st_size > 1000:
                skipped += 1
                continue
            res = list(
                model.generate(
                    text=txt,
                    lang_code="english",
                    ref_audio=rwav,
                    ref_text=rtxt,
                    temperature=args.temperature,
                    max_tokens=300,
                )
            )
            audio = np.concatenate([np.asarray(x.audio, dtype=np.float32) for x in res])
            audio = np.clip(audio, -1.0, 1.0)
            sf.write(out_wav, audio, sr)
            meta_p.write_text(
                json.dumps({"id": f"{spk}_qwen_{i:04d}", "speaker": spk, "text": txt, "mode": args.mode, "sr": sr, "dur": round(len(audio) / sr, 3)}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            done += 1
            if done % 25 == 0 or (i + 1) == len(prompts):
                dt = time.monotonic() - ts
                rate = done / max(dt, 1e-6)
                rem = (len(prompts) - i - 1) / max(rate, 1e-6)
                print(f"[{spk}] {i+1}/{len(prompts)} (new={done}, skip={skipped}) | {rate:.2f} clips/s | ETA {rem/60:.1f}m", flush=True)


def trim_silence_edges(wav: np.ndarray, sr: int, top_db: float = 38.0, pad_ms: float = 80.0) -> np.ndarray:
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-5:
        return np.zeros(0, dtype=np.float32)
    thr = peak * (10.0 ** (-top_db / 20.0))
    idx = np.flatnonzero(np.abs(wav) > thr)
    if len(idx) == 0:
        return np.zeros(0, dtype=np.float32)
    pad = int(sr * pad_ms / 1000.0)
    a = max(0, int(idx[0]) - pad)
    b = min(len(wav), int(idx[-1]) + pad + 1)
    return wav[a:b]


def cmd_qc_mfa(args: argparse.Namespace) -> None:
    import torch
    import whisper
    from luroufan_tts.acoustic.bilingual import EnFrontendClient, build_en_l1_mfa_dict, extract_en_words
    from luroufan_tts.acoustic.config import Config
    from luroufan_tts.acoustic.mfa import parse_textgrid_tiers
    from luroufan_tts.acoustic.prepare_features import _extract_one, _init_worker, atomic_json, read_jsonl

    speakers = [s.strip() for s in args.speakers.split(",") if s.strip()]
    base_cfg = Config.from_dict(json.loads((ROOT / "data/v3_tw_base/config.json").read_text(encoding="utf-8")))

    # Stage 1 + 2: Hygiene + Whisper turbo EN WER gate
    if not args.skip_qc:
        print("=== Stage 1 & 2: Audio hygiene + Whisper turbo EN WER gate ===", flush=True)
        wmodel = whisper.load_model("turbo", device="cpu")
        kept_rows = []
        stats: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for spk in speakers:
            sdir = RAW_WAV_DIR / spk
            cdir = CLEAN_WAV_DIR / spk
            cdir.mkdir(parents=True, exist_ok=True)
            metas = sorted(sdir.glob("qwen_en_*.json"))
            for k, mp in enumerate(metas, 1):
                meta = json.loads(mp.read_text(encoding="utf-8"))
                wp = mp.with_suffix(".wav")
                if not wp.is_file():
                    stats[spk]["missing"] += 1
                    continue
                wav, sr = sf.read(wp, dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                if sr != 24000:
                    import scipy.signal as sig
                    wav = sig.resample_poly(wav, 24000, sr).astype(np.float32)
                    sr = 24000
                wav = trim_silence_edges(wav, sr)
                dur = len(wav) / sr
                if not np.isfinite(wav).all() or not (1.2 <= dur <= 11.0):
                    stats[spk]["dur_hygiene"] += 1
                    continue
                pk = float(np.max(np.abs(wav)))
                if pk < 0.02:
                    stats[spk]["silent"] += 1
                    continue
                wav = wav * (10.0 ** (-1.5 / 20.0) / pk)
                cid = meta["id"]
                out_w = cdir / f"{cid}.wav"
                sf.write(out_w, np.clip(wav, -1.0, 1.0), 24000)
                tr = wmodel.transcribe(str(out_w), language="en", temperature=0.0, fp16=False, condition_on_previous_text=False)
                rw = normalize_en(meta["text"]).split()
                hw = normalize_en(tr["text"]).split()
                wer = lev(rw, hw) / max(1, len(rw))
                if wer > args.max_wer:
                    stats[spk]["wer_reject"] += 1
                    out_w.unlink(missing_ok=True)
                    continue
                stats[spk]["kept"] += 1
                kept_rows.append({
                    "id": cid,
                    "voice_id": spk,
                    "speaker": spk,
                    "text": meta["text"],
                    "text_hash": hashlib.sha256(meta["text"].encode("utf-8")).hexdigest(),
                    "audio": str(out_w.resolve()),
                    "dur": round(dur, 3),
                    "wer": round(wer, 4),
                    "hyp": tr["text"].strip(),
                })
                if k % 100 == 0 or k == len(metas):
                    print(f"  QC [{spk}] {k}/{len(metas)}: kept={stats[spk]['kept']}, wer_rej={stats[spk]['wer_reject']}, dur_rej={stats[spk]['dur_hygiene']}", flush=True)
        # Split 92/5/3 by unique text_hash so same sentence stays in same split across girl & boy!
        hashes = sorted({r["text_hash"] for r in kept_rows})
        rng = random.Random(202705)
        rng.shuffle(hashes)
        n_val = max(15, int(round(0.05 * len(hashes))))
        n_test = max(10, int(round(0.03 * len(hashes))))
        val_set = set(hashes[:n_val])
        test_set = set(hashes[n_val : n_val + n_test])
        for r in kept_rows:
            if r["text_hash"] in val_set:
                r["split"] = "validation"
            elif r["text_hash"] in test_set:
                r["split"] = "test"
            else:
                r["split"] = "train"
        QC_JSONL.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in kept_rows) + "\n", encoding="utf-8")
        print("QC Summary:", json.dumps({k: dict(v) for k, v in stats.items()}), flush=True)

    # Stage 3a: Extract acoustic features (exact v3_tw_base config + torchfcpe)
    kept_rows = [json.loads(ln) for ln in QC_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        srows = [r for r in kept_rows if r["split"] == split]
        sdir = FEAT_DIR / split
        sdir.mkdir(parents=True, exist_ok=True)
        manifest_like = []
        for r in srows:
            manifest_like.append({
                "id": r["id"],
                "voice_id": r["speaker"],
                "split": split,
                "text": r["text"],
                "text_hash": r["text_hash"],
                "audio": r["audio"],
                "source_license": "Apache-2.0",
                "origin": "qwen3_tts_1.7b_base_en",
            })
        out_rows = []
        dropped = 0
        tasks = [(item, Path("."), FEAT_DIR, split, base_cfg, "cpu", True, True) for item in manifest_like]
        with ProcessPoolExecutor(max_workers=6, initializer=_init_worker) as ex:
            for ok, res in ex.map(_extract_one, tasks, chunksize=16):
                if ok:
                    out_rows.append(res)
                else:
                    dropped += 1
        (FEAT_DIR / f"{split}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out_rows) + "\n", encoding="utf-8")
        atomic_json(FEAT_DIR / f"{split}.preparation.json", {"complete": True, "kept": len(out_rows), "dropped": dropped})
        print(f"  features [{split}]: kept={len(out_rows)}, dropped={dropped}", flush=True)

    # Stage 3b: MFA align (english_us_arpa)
    print("=== Stage 3b: MFA align (english_us_arpa) ===", flush=True)
    fe = EnFrontendClient()
    all_feat = []
    for split in ("train", "validation", "test"):
        all_feat.extend(read_jsonl(FEAT_DIR / f"{split}.jsonl"))
    distinct = {r["text_hash"]: r["text"] for r in all_feat}
    keys = list(distinct.keys())
    fe_res = fe.batch([distinct[k] for k in keys])
    word_entries = []
    words_by_hash = {}
    for k, res in zip(keys, fe_res):
        syms, sts = res.get("symbols") or [], res.get("stress") or []
        if not syms or "<unk>" in syms:
            continue
        words = extract_en_words(syms, sts)
        if words:
            words_by_hash[k] = words
            word_entries.extend(words)
    build_en_l1_mfa_dict(MFA_MODEL, MFA_DICT, word_entries)
    if MFA_CORPUS.exists():
        shutil.rmtree(MFA_CORPUS)
    MFA_CORPUS.mkdir(parents=True, exist_ok=True)
    for r in all_feat:
        words = words_by_hash.get(r["text_hash"])
        if not words:
            continue
        wsrc = CLEAN_WAV_DIR / r["speaker"] / f"{r['id']}.wav"
        if not wsrc.is_file():
            continue
        sdir = MFA_CORPUS / r["speaker"]
        sdir.mkdir(exist_ok=True)
        os.symlink(wsrc.resolve(), sdir / f"{r['id']}.wav")
        (sdir / f"{r['id']}.lab").write_text(" ".join(wk for wk, _ in words) + "\n", encoding="utf-8")

    if MFA_TEXTGRIDS.exists():
        shutil.rmtree(MFA_TEXTGRIDS)
    MFA_TEXTGRIDS.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PATH"] = f"{(ROOT / 'mfa_env/bin').resolve()}:{env.get('PATH', '')}"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    subprocess.run(
        [
            str(MFA_BIN.resolve()), "align",
            str(MFA_CORPUS.resolve()), str(MFA_DICT.resolve()), str(MFA_MODEL.resolve()), str(MFA_TEXTGRIDS.resolve()),
            "--clean", "--no_tokenization", "--use_threading", "-j", "8", "--beam", "50", "--retry_beam", "200",
        ],
        env=env,
        check=True,
    )
    n_tg = 0
    with ALIGN_JSONL.open("w", encoding="utf-8") as fh:
        for tg in sorted(MFA_TEXTGRIDS.rglob("*.TextGrid")):
            words, phones = parse_textgrid_tiers(tg)
            if not phones:
                continue
            fh.write(json.dumps({"id": tg.stem, "words": [[round(a, 5), round(b, 5), w] for a, b, w in words], "phones": [[round(a, 5), round(b, 5), p] for a, b, p in phones]}, ensure_ascii=False) + "\n")
            n_tg += 1
    print(f"Parsed {n_tg} Qwen EN TextGrids -> {ALIGN_JSONL}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("synth")
    sp.add_argument("--model", default="mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16")
    sp.add_argument("--mode", choices=("xvec", "icl"), default="xvec")
    sp.add_argument("--temperature", type=float, default=0.6)
    sp.add_argument("--speakers", default="luroufan_girl,tw_spk_02")
    sp.add_argument("--limit", type=int, default=0)

    qp = sub.add_parser("qc-mfa")
    qp.add_argument("--speakers", default="luroufan_girl,tw_spk_02")
    qp.add_argument("--max-wer", type=float, default=0.08)
    qp.add_argument("--skip-qc", action="store_true")

    args = p.parse_args()
    if args.cmd == "synth":
        cmd_synth(args)
    else:
        cmd_qc_mfa(args)


if __name__ == "__main__":
    main()
