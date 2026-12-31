#!/usr/bin/env python3
"""Prepare a 50-speaker gender-balanced English dataset from LibriTTS-R (`train.clean.100`)
for `luroufan-tts v4` bilingual (`zh-en-l1-1`) training.

Pipeline:
1. Download `mythicinfinity/libritts_r` parquet shards (10 shards first, expanding if needed).
2. Filter clean English utterances (1.5-10.0s, clean text, healthy RMS, zero bracket tags).
3. Select 25 female + 25 male speakers (median F0 separation) with 120-350 clips each.
4. Save 24 kHz mono WAVs, extract acoustic features (exact v3_tw_base config, torchfcpe),
   phonemize with `target/release/en-frontend`, align with MFA `english_us_arpa`,
   and write `zh-en-l1-1` annotations (`stress` shifted +5 into 6..8).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import time

from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

from luroufan_tts.acoustic.bilingual import (
    EN_PHONE_SET,
    ZH_EN_EN_STRESS_OFFSET,
    ZH_EN_SYMBOL_TO_ID,
    EnFrontendClient,
    build_en_l1_mfa_dict,
    extract_en_words,
    to_arpa_phone,
    zh_en_identity,
)
from luroufan_tts.acoustic.config import Config, digest
from luroufan_tts.acoustic.mfa import parse_textgrid_tiers
from luroufan_tts.acoustic.prepare_features import _extract_one, _init_worker, atomic_json, file_hash, read_jsonl

BASE = Path("data/v4_bilingual")
WAV_DIR = BASE / "en_wavs"
FEAT_DIR = BASE / "en_features"
MFA_CORPUS = BASE / "en_mfa_corpus"
MFA_DICT = BASE / "en_mfa_dict.txt"
MFA_TEXTGRIDS = BASE / "en_mfa_textgrids"
ALIGN_JSONL = BASE / "en_alignments.jsonl"
ANN_DIR = BASE / "annotations_en"
MFA_BIN = Path("mfa_env/bin/mfa")
MFA_MODEL = Path("mfa_models/english_us_arpa.zip")

CLEAN_TEXT_RE = re.compile(r"^[A-Za-z0-9 ,.!?'\"\-\—\;\:\(\)]+$")
SPEAKER_COUNT_TARGET = 50
FEMALE_TARGET = 25
MALE_TARGET = 25
MIN_CLIPS_PER_SPK = 100
MAX_CLIPS_PER_SPK = 350
VAL_PER_SPK = 12
TEST_PER_SPK = 6


def estimate_median_f0(wave: np.ndarray, sr: int) -> float | None:
    """Fast autocorrelation pitch estimate for gender balancing (no GPU needed)."""
    n = min(len(wave), int(sr * 3.0))
    w = wave[:n].astype(np.float32)
    win = int(sr * 0.04)
    hop = int(sr * 0.02)
    lo_lag = int(sr / 360.0)
    hi_lag = int(sr / 70.0)
    f0s = []
    for s in range(0, max(0, len(w) - win), hop):
        seg = w[s : s + win]
        e = float(np.mean(seg * seg))
        if e < 1e-4:
            continue
        seg = seg - np.mean(seg)
        ac = np.correlate(seg, seg, mode="full")[win - 1 :]
        if ac[0] <= 1e-8:
            continue
        sub = ac[lo_lag:hi_lag]
        pk = int(np.argmax(sub)) + lo_lag
        if ac[pk] / ac[0] > 0.45:
            f0s.append(sr / pk)
    if len(f0s) < 5:
        return None
    return float(np.median(f0s))


def clean_en_text(text: str) -> str | None:
    t = " ".join(text.strip().split())
    if not t or "[" in t or "]" in t or "{" in t or "}" in t:
        return None
    if not (8 <= len(t) <= 180):
        return None
    if not CLEAN_TEXT_RE.match(t):
        return None
    if not any(ch.isalpha() for ch in t):
        return None
    return t


def map_en_mfa_to_durations(
    symbols: list[str],
    stress: list[int],
    phones_tier: list[list],
    total_frames: int,
    hop: int,
    sample_rate: int,
    trim_offset_sec: float,
) -> tuple[list[int], dict] | str:
    """Align MFA `phones` tier onto `en-l1-1` token stream (preserving exact frame sum)."""
    non_sil = [(float(a), float(b), str(p)) for a, b, p in phones_tier if p and p not in ("", "sil", "sp", "spn")]
    phone_indices = [i for i, s in enumerate(symbols) if s in EN_PHONE_SET]
    if len(non_sil) != len(phone_indices):
        return f"phone_count_mismatch:{len(non_sil)}!={len(phone_indices)}"

    # Verify phone identity (ignoring stress digit mismatch if MFA strips it)
    for idx, (_a, _b, mp) in zip(phone_indices, non_sil):
        expected = to_arpa_phone(symbols[idx], int(stress[idx]))
        exp_base = expected[:-1] if expected[-1].isdigit() else expected
        mp_base = mp[:-1] if mp[-1].isdigit() else mp
        if exp_base != mp_base:
            return f"phone_label_mismatch:{mp}!={expected}"

    fps = sample_rate / hop
    durs = [0] * len(symbols)
    # Assign exact boundary frames from phone start/end timestamps shifted by trim offset
    starts = [max(0, min(total_frames, int(round((a - trim_offset_sec) * fps)))) for a, _b, _p in non_sil]
    ends = [max(0, min(total_frames, int(round((b - trim_offset_sec) * fps)))) for _a, b, _p in non_sil]
    if not starts or ends[-1] <= 0:
        return "empty_alignment"

    # Lead silence on <bos>
    durs[0] = max(0, starts[0])
    cursor = durs[0]
    max_phone_frames = 0
    for k, tok_idx in enumerate(phone_indices):
        next_start = starts[k + 1] if k + 1 < len(phone_indices) else ends[k]
        # Gap between previous phone end and current phone start -> attach to intervening break/punct token
        gap_start = max(cursor, starts[k])
        if gap_start > cursor:
            gap = gap_start - cursor
            prev_tok = phone_indices[k - 1] if k > 0 else 0
            intervening = [j for j in range(prev_tok + 1, tok_idx) if symbols[j] in ("#1", "#2", ",", ".", "?", "!", "—", "…")]
            if intervening:
                durs[intervening[-1]] += gap
            else:
                durs[prev_tok] += gap
            cursor = gap_start
        raw_end = max(cursor + 1, ends[k])
        if k + 1 < len(phone_indices):
            raw_end = min(raw_end, max(cursor + 1, next_start))
        dur = max(1, raw_end - cursor)
        durs[tok_idx] = dur
        max_phone_frames = max(max_phone_frames, dur)
        cursor += dur

    # Trail frames on <eos>
    rem = total_frames - cursor
    if rem < 0:
        # Gently trim longest phone(s) to match total_frames exactly
        excess = -rem
        for idx in sorted(phone_indices, key=lambda j: -durs[j]):
            take = min(excess, durs[idx] - 1)
            durs[idx] -= take
            excess -= take
            if excess == 0:
                break
        if excess > 0:
            return f"duration_overflow:{excess}"
    else:
        durs[-1] += rem

    if sum(durs) != total_frames or any(durs[i] < 1 for i in phone_indices):
        return "duration_invariant_failed"
    speech_dur = max(1e-3, ends[-1] / fps - starts[0] / fps)
    pps = len(phone_indices) / speech_dur
    return durs, {"max_phone_frames": max_phone_frames, "phones_per_second": round(pps, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=18)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--skip-features", action="store_true")
    ap.add_argument("--skip-mfa", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    rng = random.Random(42)
    BASE.mkdir(parents=True, exist_ok=True)
    base_cfg_dict = json.loads(Path("data/v3_tw_base/config.json").read_text(encoding="utf-8"))

    if not args.skip_download:
        print(f"=== Step 1: Downloading/scanning LibriTTS-R train.clean.100 shards (up to {args.shards}) ===", flush=True)
        spk_rows: dict[str, list[dict]] = defaultdict(list)
        spk_f0s: dict[str, list[float]] = defaultdict(list)

        for idx in range(args.shards):
            fname = f"data/train.clean.100/train.clean.100-{idx:05d}-of-00018.parquet"
            local_pq = hf_hub_download("mythicinfinity/libritts_r", fname, repo_type="dataset")
            table = pq.read_table(local_pq, columns=["audio", "text_normalized", "speaker_id", "id"])
            for batch in table.to_batches(max_chunksize=256):
                for row in batch.to_pylist():
                    spk = str(row["speaker_id"])
                    if len(spk_rows[spk]) >= MAX_CLIPS_PER_SPK + 40:
                        continue
                    txt = clean_en_text(row["text_normalized"] or "")
                    if not txt:
                        continue
                    ab = row["audio"]["bytes"]
                    if not ab:
                        continue
                    try:
                        w, sr = sf.read(io.BytesIO(ab), dtype="float32")
                    except Exception:
                        continue
                    if w.ndim > 1:
                        w = w.mean(axis=1)
                    if sr != 24000:
                        continue
                    dur = len(w) / sr
                    if not (1.5 <= dur <= 10.0):
                        continue
                    rms = float(np.sqrt(np.mean(w * w) + 1e-12))
                    if rms < 0.01 or float(np.max(np.abs(w))) > 0.999:
                        continue
                    if len(spk_f0s[spk]) < 12:
                        f0 = estimate_median_f0(w, sr)
                        if f0 is not None:
                            spk_f0s[spk].append(f0)
                    spk_rows[spk].append({"id": str(row["id"]), "text": txt, "audio_bytes": ab, "dur": dur})
            n_ready_f = sum(1 for s, rs in spk_rows.items() if len(rs) >= MIN_CLIPS_PER_SPK and len(spk_f0s[s]) >= 3 and np.median(spk_f0s[s]) >= 175.0)
            n_ready_m = sum(1 for s, rs in spk_rows.items() if len(rs) >= MIN_CLIPS_PER_SPK and len(spk_f0s[s]) >= 3 and np.median(spk_f0s[s]) < 160.0)
            print(f"  shard {idx+1}/{args.shards}: total_spks={len(spk_rows)}, ready_F={n_ready_f}, ready_M={n_ready_m}", flush=True)
            if n_ready_f >= FEMALE_TARGET + 5 and n_ready_m >= MALE_TARGET + 5:
                print("  Reached target balanced speakers early, stopping shard scan.", flush=True)
                break

        females = []
        males = []
        for s, rs in spk_rows.items():
            if len(rs) < MIN_CLIPS_PER_SPK or len(spk_f0s[s]) < 3:
                continue
            med_f0 = float(np.median(spk_f0s[s]))
            if med_f0 >= 175.0:
                females.append((len(rs), med_f0, s))
            elif med_f0 < 160.0:
                males.append((len(rs), med_f0, s))
        females.sort(reverse=True)
        males.sort(reverse=True)
        chosen_f = females[:FEMALE_TARGET]
        chosen_m = males[:MALE_TARGET]
        print(f"Selected {len(chosen_f)} F + {len(chosen_m)} M speakers (avail {len(females)} F / {len(males)} M)", flush=True)
        if len(chosen_f) < FEMALE_TARGET or len(chosen_m) < MALE_TARGET:
            raise RuntimeError(f"Insufficient gender-balanced speakers: {len(chosen_f)}F / {len(chosen_m)}M")

        if WAV_DIR.exists():
            shutil.rmtree(WAV_DIR)
        WAV_DIR.mkdir(parents=True, exist_ok=True)
        en_voices = []
        manifest_by_split: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
        spk_summary = []

        ordered = [(s, "female", f0, cnt) for cnt, f0, s in chosen_f] + [(s, "male", f0, cnt) for cnt, f0, s in chosen_m]
        for idx, (orig_spk, gender, med_f0, _cnt) in enumerate(ordered, 1):
            vname = f"en_spk_{idx:02d}"
            en_voices.append(vname)
            vdir = WAV_DIR / vname
            vdir.mkdir(parents=True, exist_ok=True)
            rs = list(spk_rows[orig_spk])
            rng.shuffle(rs)
            rs = rs[:MAX_CLIPS_PER_SPK]
            # Split cleanly per speaker
            for k, r in enumerate(rs):
                split = "test" if k < TEST_PER_SPK else ("validation" if k < TEST_PER_SPK + VAL_PER_SPK else "train")
                cid = f"{vname}_{r['id']}"
                wp = vdir / f"{cid}.wav"
                wp.write_bytes(r["audio_bytes"])
                manifest_by_split[split].append({
                    "id": cid,
                    "voice_id": vname,
                    "text": r["text"],
                    "text_hash": hashlib.sha256(r["text"].strip().encode()).hexdigest(),
                    "audio": str(wp.resolve()),
                    "split": split,
                    "origin": f"libritts_r:{orig_spk}",
                    "source_license": "CC-BY-4.0",
                    "accent": "en_us",
                    "gender": gender,
                })
            spk_summary.append({"voice_id": vname, "orig_spk": orig_spk, "gender": gender, "f0_median_hz": round(med_f0, 1), "clips": len(rs)})

        cfg_en = dict(base_cfg_dict)
        cfg_en["voices"] = en_voices
        cfg_en["phase_noise"] = [0.0] * len(en_voices)
        (BASE / "config_en.json").write_text(json.dumps(cfg_en, indent=2) + "\n", encoding="utf-8")
        (BASE / "en_speakers.json").write_text(json.dumps(spk_summary, indent=2) + "\n", encoding="utf-8")
        mdir = BASE / "en_manifests"
        mdir.mkdir(parents=True, exist_ok=True)
        for s, rs in manifest_by_split.items():
            (mdir / f"{s}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rs) + "\n", encoding="utf-8")
        print(f"Saved WAVs & manifests: train={len(manifest_by_split['train'])}, val={len(manifest_by_split['validation'])}, test={len(manifest_by_split['test'])}", flush=True)

    cfg_en = Config.from_dict(json.loads((BASE / "config_en.json").read_text(encoding="utf-8")))
    mdir = BASE / "en_manifests"

    if not args.skip_features:
        print("=== Step 2: Extracting 24 kHz features (torchfcpe) ===", flush=True)
        FEAT_DIR.mkdir(parents=True, exist_ok=True)
        for split in ("train", "validation", "test"):
            (FEAT_DIR / split).mkdir(exist_ok=True)
            rows = read_jsonl(mdir / f"{split}.jsonl")
            tasks = [(r, Path("."), FEAT_DIR, split, cfg_en, "cpu", True, True) for r in rows]
            kept = []
            dropped = 0
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
                for ok, res in pool.map(_extract_one, tasks, chunksize=16):
                    if ok:
                        kept.append(res)
                    else:
                        dropped += 1
            (FEAT_DIR / f"{split}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in kept) + "\n", encoding="utf-8")
            atomic_json(FEAT_DIR / f"{split}.preparation.json", {"complete": True, "kept": len(kept), "dropped": dropped})
            print(f"  features [{split}]: kept={len(kept)}, dropped={dropped}", flush=True)

    # Step 3: Phonemize with pure-Rust en-frontend
    print("=== Step 3: Phonemizing English texts with target/release/en-frontend ===", flush=True)
    fe = EnFrontendClient()
    all_feat_rows = []
    for split in ("train", "validation", "test"):
        all_feat_rows.extend(read_jsonl(FEAT_DIR / f"{split}.jsonl"))
    distinct = {}
    for r in all_feat_rows:
        if r["text_hash"] not in distinct:
            distinct[r["text_hash"]] = r["text"]
    keys = list(distinct.keys())
    fe_res = fe.batch([distinct[k] for k in keys])
    fe_by_hash = {}
    word_entries = []
    bad = 0
    for k, res in zip(keys, fe_res):
        syms = res.get("symbols") or []
        sts = res.get("stress") or []
        if not syms or "<unk>" in syms:
            bad += 1
            continue
        words = extract_en_words(syms, sts)
        if not words:
            bad += 1
            continue
        fe_by_hash[k] = (syms, sts, words)
        word_entries.extend(words)
    print(f"  phonemized OK={len(fe_by_hash):,}, skipped={bad:,}", flush=True)

    if not args.skip_mfa:
        print("=== Step 4: Running MFA align (english_us_arpa) ===", flush=True)
        n_dict = build_en_l1_mfa_dict(MFA_MODEL, MFA_DICT, word_entries)
        print(f"  wrote {MFA_DICT} ({n_dict:,} unique words)", flush=True)
        if MFA_CORPUS.exists():
            shutil.rmtree(MFA_CORPUS)
        MFA_CORPUS.mkdir(parents=True, exist_ok=True)
        linked = 0
        for r in all_feat_rows:
            entry = fe_by_hash.get(r["text_hash"])
            if not entry:
                continue
            _syms, _sts, words = entry
            wsrc = (WAV_DIR / r["speaker"] / f"{r['id']}.wav").resolve()
            if not wsrc.is_file():
                continue
            sdir = MFA_CORPUS / r["speaker"]
            sdir.mkdir(exist_ok=True)
            os.symlink(wsrc, sdir / f"{r['id']}.wav")
            (sdir / f"{r['id']}.lab").write_text(" ".join(wk for wk, _ in words) + "\n", encoding="utf-8")
            linked += 1
        print(f"  linked {linked:,} utterances into {MFA_CORPUS}", flush=True)

        if MFA_TEXTGRIDS.exists():
            shutil.rmtree(MFA_TEXTGRIDS)
        MFA_TEXTGRIDS.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["PATH"] = f"{(Path('mfa_env/bin')).resolve()}:{env.get('PATH', '')}"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        cmd = [
            str(MFA_BIN.resolve()), "align",
            str(MFA_CORPUS.resolve()), str(MFA_DICT.resolve()), str(MFA_MODEL.resolve()), str(MFA_TEXTGRIDS.resolve()),
            "--clean", "--no_tokenization", "--use_threading", "-j", str(min(8, args.workers)), "--beam", "50", "--retry_beam", "200",
        ]
        subprocess.run(cmd, env=env, check=True)

        # Parse TextGrids -> compact JSONL
        n_tg = 0
        with ALIGN_JSONL.open("w", encoding="utf-8") as fh:
            for tg in sorted(MFA_TEXTGRIDS.rglob("*.TextGrid")):
                words, phones = parse_textgrid_tiers(tg)
                if not phones:
                    continue
                fh.write(
                    json.dumps(
                        {
                            "id": tg.stem,
                            "words": [[round(a, 5), round(b, 5), w] for a, b, w in words],
                            "phones": [[round(a, 5), round(b, 5), p] for a, b, p in phones],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                n_tg += 1
        print(f"  parsed {n_tg:,} TextGrids -> {ALIGN_JSONL}", flush=True)

    # Step 5: Build zh-en-l1-1 English annotations
    print("=== Step 5: Building zh-en-l1-1 English annotations ===", flush=True)
    ANN_DIR.mkdir(parents=True, exist_ok=True)
    aligns = {}
    with ALIGN_JSONL.open(encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                obj = json.loads(ln)
                aligns[obj["id"]] = obj

    zh_en_id = zh_en_identity()
    ann_identity = {
        "annotation_version": 1,
        "acoustic": cfg_en.acoustic_fingerprint,
        "input": zh_en_id,
        "aligner": {"type": "mfa_english_us_arpa", "alignments_sha256": file_hash(ALIGN_JSONL)},
    }
    ann_fp = digest(ann_identity)
    summary = {}
    for split in ("train", "validation", "test"):
        rows = read_jsonl(FEAT_DIR / f"{split}.jsonl")
        kept = []
        rejected = defaultdict(int)
        for r in rows:
            entry = fe_by_hash.get(r["text_hash"])
            if not entry:
                rejected["frontend"] += 1
                continue
            al = aligns.get(r["id"])
            if not al:
                rejected["missing_alignment"] += 1
                continue
            syms, sts, _words = entry
            mapped = map_en_mfa_to_durations(
                syms, sts, al["phones"], r["frames"], cfg_en.hop, cfg_en.sample_rate, r.get("trim_offset_sec", 0.0)
            )
            if isinstance(mapped, str):
                rejected[mapped.split(":")[0]] += 1
                continue
            durs, qc = mapped
            if qc["max_phone_frames"] > 80 or not (4.0 <= qc["phones_per_second"] <= 34.0):
                rejected["qc_gate"] += 1
                continue
            tokens = [ZH_EN_SYMBOL_TO_ID[s] for s in syms]
            zh_en_stress = [st + ZH_EN_EN_STRESS_OFFSET if st > 0 else 0 for st in sts]
            kept.append({
                "id": r["id"],
                "split": split,
                "speaker": r["speaker"],
                "text": r["text"],
                "text_hash": r["text_hash"],
                "path": r["path"],
                "frames": r["frames"],
                "symbols": " ".join(syms),
                "tokens": tokens,
                "stress": zh_en_stress,
                "durations": durs,
                "input": zh_en_id,
                "acoustic": cfg_en.acoustic_fingerprint,
                "annotation": ann_fp,
                "lang": "en",
            })
        (ANN_DIR / f"{split}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in kept) + "\n", encoding="utf-8")
        summary[split] = {"kept": len(kept), "rejected": dict(rejected)}
        print(f"  annotations_en [{split}]: kept={len(kept):,}, rejected={dict(rejected)}", flush=True)

    atomic_json(ANN_DIR / "annotations.json", {"complete": True, "fingerprint": ann_fp, **ann_identity, "summary": summary})
    print(f"Done in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
