#!/usr/bin/env python3
"""Prepare Top-50 clean Taiwan Mandarin CV25 speakers (CC0-1.0) for pure from-scratch chibi-tts v3."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import time

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly
import soundfile as sf

OUT_DIR = Path("data/v3_tw_base")
TARGET_SR = 24000
TOP_K_SPEAKERS = 50
GIRL_PREFIX = "e541d2dbad0a"
TERMINAL_PUNCT = set("。？！…")
PUNCT_TRIM = re.compile(r"\s+")


def _normalize_text(text: str, clip_id: str) -> str:
    t = PUNCT_TRIM.sub("", (text or "").strip())
    if t and t[-1] not in TERMINAL_PUNCT:
        h = int(hashlib.sha256(clip_id.encode("utf-8")).hexdigest()[:8], 16)
        if h % 2 == 0:
            t = t + "。"
    return t


def _decode_one(args: tuple) -> tuple[bool, str, str]:
    raw_bytes, out_path_str, target_sr = args
    out_path = Path(out_path_str)
    if out_path.is_file() and out_path.stat().st_size > 1000:
        return True, out_path_str, ""
    try:
        wave, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        if sr != target_sr:
            g = math.gcd(int(sr), int(target_sr))
            wave = resample_poly(wave, target_sr // g, sr // g).astype(np.float32)
        peak = float(np.abs(wave).max()) if wave.size else 0.0
        if peak < 1e-4 or not np.isfinite(wave).all():
            return False, out_path_str, "silent_or_nan"
        if peak > 0.99:
            wave = wave * (0.99 / peak)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".wav.tmp")
        sf.write(tmp, wave, target_sr, subtype="PCM_16", format="WAV")
        tmp.replace(out_path)
        return True, out_path_str, ""
    except Exception as exc:
        return False, out_path_str, f"{type(exc).__name__}: {exc}"


def main() -> None:
    t0 = time.time()
    rng = random.Random(20261230)

    # Load held-out eval texts so they never leak into train/val/test
    eval_banned: set[str] = set()
    for p in (Path("data/eval_tw_20.txt"), Path("data/eval_tw_pronunciation_review.txt")):
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                ln = PUNCT_TRIM.sub("", ln.split("\t")[-1].strip())
                if ln:
                    eval_banned.add(ln)
                    eval_banned.add(ln.rstrip("。？！…"))

    ann = pq.read_table("data/cv25_raw/annotations/all.parquet").to_pydict()
    clean_map = {}
    for i in range(len(ann["path"])):
        if ann["clean"][i]:
            sec = float(ann["voiced_seconds"][i] or 0.0)
            tw = float(ann["taiwan_probability"][i] or 0.0)
            align = float(ann["alignment_score"][i] or 0.0)
            if tw >= 0.65 and sec >= 1.0 and align >= 0.5:
                clean_map[ann["path"][i]] = (sec, tw, align)
    print(f"Clean CV25 candidates (tw>=0.65, voiced>=1.0s, align>=0.5): {len(clean_map):,}")

    # Pass 1: count clips per speaker to pick Top 50
    spk_counts: dict[str, int] = {}
    for pf in sorted(Path("data/cv25_raw/data").glob("validated-*.parquet")):
        d = pq.read_table(pf, columns=["path", "client_id"]).to_pydict()
        for path, cid in zip(d["path"], d["client_id"]):
            if path in clean_map:
                spk_counts[cid] = spk_counts.get(cid, 0) + 1

    top_cids = [cid for cid, _ in sorted(spk_counts.items(), key=lambda kv: -kv[1])[:TOP_K_SPEAKERS]]
    girl_cid = next((c for c in top_cids if c.startswith(GIRL_PREFIX)), None)
    if girl_cid is None:
        raise RuntimeError(f"Speaker {GIRL_PREFIX} not in Top {TOP_K_SPEAKERS}!")

    ordered_cids = [girl_cid] + [c for c in top_cids if c != girl_cid]
    cid_to_voice = {girl_cid: "luroufan_girl"}
    for idx, cid in enumerate(ordered_cids[1:], 1):
        cid_to_voice[cid] = f"tw_spk_{idx:02d}"
    voices = [cid_to_voice[c] for c in ordered_cids]
    print(f"Selected {len(voices)} voices (luroufan_girl={spk_counts[girl_cid]} clips, min={spk_counts[top_cids[-1]]} clips)")

    # Pass 2: collect metadata and decode MP3 bytes directly to 24 kHz mono PCM16 WAVs
    records = []
    decode_tasks = []
    wav_root = OUT_DIR / "wavs"
    wav_root.mkdir(parents=True, exist_ok=True)
    seen_ids: set[str] = set()
    skipped_eval = 0

    for pf in sorted(Path("data/cv25_raw/data").glob("validated-*.parquet")):
        t = pq.read_table(pf, columns=["path", "client_id", "sentence", "gender", "age", "audio"])
        d = t.to_pydict()
        for i in range(t.num_rows):
            path = d["path"][i]
            cid = d["client_id"][i]
            if cid not in cid_to_voice or path not in clean_map:
                continue
            clip_id = Path(path).stem
            if clip_id in seen_ids:
                continue
            seen_ids.add(clip_id)
            raw_sent = (d["sentence"][i] or "").strip()
            if not raw_sent:
                continue
            base_sent = PUNCT_TRIM.sub("", raw_sent).rstrip("。？！…")
            if base_sent in eval_banned or PUNCT_TRIM.sub("", raw_sent) in eval_banned:
                skipped_eval += 1
                continue
            norm_text = _normalize_text(raw_sent, clip_id)
            base_text_hash = hashlib.sha256(base_sent.encode("utf-8")).hexdigest()
            text_hash = hashlib.sha256(norm_text.encode("utf-8")).hexdigest()
            voice = cid_to_voice[cid]
            wav_path = wav_root / voice / f"{clip_id}.wav"
            aud = d["audio"][i]
            if not aud or not aud.get("bytes"):
                continue
            sec, tw, align = clean_map[path]
            decode_tasks.append((aud["bytes"], str(wav_path), TARGET_SR))
            records.append({
                "id": clip_id,
                "voice_id": voice,
                "text": norm_text,
                "text_hash": text_hash,
                "group_hash": base_text_hash,
                "audio": str(wav_path.relative_to(OUT_DIR)),
                "text_id": clip_id,
                "origin": f"cv25_zh_tw:{cid[:12]}",
                "source_license": "CC0-1.0",
                "accent": "taiwan",
                "gender": d["gender"][i] or "",
                "age_group": d["age"][i] or "",
                "tw_prob": round(tw, 4),
                "voiced_seconds": round(sec, 3),
            })

    print(f"Decoding {len(decode_tasks):,} clips to 24 kHz mono PCM16 WAVs (skipped_eval={skipped_eval})...")
    ok_paths: set[str] = set()
    fail_cnt = 0
    with ProcessPoolExecutor(max_workers=10) as pool:
        for ok, pstr, err in pool.map(_decode_one, decode_tasks, chunksize=64):
            if ok:
                ok_paths.add(pstr)
            else:
                fail_cnt += 1
    records = [r for r in records if str(OUT_DIR / r["audio"]) in ok_paths]
    print(f"Decoded OK: {len(records):,} | failed: {fail_cnt} in {time.time()-t0:.1f}s")

    # Zero-leakage split by group_hash (ignoring optional trailing `。` so the same sentence never crosses splits)
    by_group: dict[str, list[dict]] = {}
    for r in records:
        by_group.setdefault(r["group_hash"], []).append(r)

    # First pick girl-containing groups for validation (~70 girl clips) and test (~60 girl clips)
    girl_groups = [gh for gh, rs in by_group.items() if any(r["voice_id"] == "luroufan_girl" for r in rs)]
    other_groups = [gh for gh in by_group if gh not in set(girl_groups)]
    rng.shuffle(girl_groups)
    rng.shuffle(other_groups)

    val_groups: set[str] = set()
    test_groups: set[str] = set()
    val_girl = test_girl = val_tot = test_tot = 0

    for gh in girl_groups:
        rs = by_group[gh]
        if len(rs) > 6:
            continue
        gc = sum(1 for r in rs if r["voice_id"] == "luroufan_girl")
        if val_girl < 70:
            val_groups.add(gh); val_girl += gc; val_tot += len(rs)
        elif test_girl < 60:
            test_groups.add(gh); test_girl += gc; test_tot += len(rs)

    for gh in other_groups:
        rs = by_group[gh]
        if len(rs) > 6:
            continue
        if val_tot < 800:
            val_groups.add(gh); val_tot += len(rs)
        elif test_tot < 400:
            test_groups.add(gh); test_tot += len(rs)
        else:
            break

    manifests = {"train": [], "validation": [], "test": []}
    for gh, rs in by_group.items():
        split = "validation" if gh in val_groups else ("test" if gh in test_groups else "train")
        for r in rs:
            item = {k: v for k, v in r.items() if k != "group_hash"}
            item["split"] = split
            item["audio"] = f"../{r['audio']}"
            manifests[split].append(item)

    # Sanity check zero cross-split overlap
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        ha = {r["text_hash"] for r in manifests[a]}
        hb = {r["text_hash"] for r in manifests[b]}
        assert not (ha & hb), f"text_hash overlap {a}/{b}: {len(ha & hb)}"

    mdir = OUT_DIR / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    for split, items in manifests.items():
        with (mdir / f"{split}.jsonl").open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    (OUT_DIR / "voices.txt").write_text("\n".join(voices) + "\n", encoding="utf-8")
    cfg = {
        "voices": voices,
        "sample_rate": 24000, "hop": 256, "n_fft": 1024, "n_mels": 80,
        "f0_min": 50.0, "f0_max": 1100.0,
        "edge_lead": 0.15, "edge_trail": 0.25, "edge_threshold_db": 40.0,
        "channels": 192, "heads": 4, "feedforward": 640, "kernel": 7,
        "encoder_layers": 4, "prosody_layers": 2, "acoustic_layers": 5,
        "dropout": 0.1, "predictor_channels": 128,
        "synth_fft": 512, "synth_hop": 128, "noise_fft": 256, "noise_hop": 64,
        "cep_causal": 80, "cep_anti": 16, "noise_cep": 32, "harmonic_limit": 0.47,
        "phase_noise": [0.0] * len(voices),
        "phase_noise_start": 500.0, "phase_noise_full": 2000.0, "phase_noise_smooth": 2,
        "max_tokens": 512, "max_frames": 3000,
        "mel_mean": -5.0, "mel_scale": 5.0, "energy_mean": -4.0, "energy_scale": 2.0,
        "pitch_reference_hz": 200.0,
    }
    (OUT_DIR / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    identity = {
        "name": "luroufan-tw-base-v3",
        "version": "v3.0",
        "license": "CC0-1.0",
        "description": "From-scratch 50-speaker Taiwan Mandarin chibi-tts base trained solely on Common Voice 25 zh-TW",
        "data": [{
            "name": "Common Voice 25 zh-TW clean Taiwan-accented speech (Top 50 speakers)",
            "source": "https://huggingface.co/datasets/JacobLinCool/common_voice_25_zh-TW_taiwan_accent",
            "license": "CC0-1.0",
        }],
    }
    (OUT_DIR / "identity.json").write_text(json.dumps(identity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Done in {time.time()-t0:.1f}s!")
    for split, items in manifests.items():
        gc = sum(1 for r in items if r["voice_id"] == "luroufan_girl")
        print(f"  {split:10s}: {len(items):6,} clips (luroufan_girl={gc})")


if __name__ == "__main__":
    main()
