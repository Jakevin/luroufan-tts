#!/usr/bin/env python3
"""Rank and curate the cleanest single Taiwan Mandarin speaker from Common Voice 25 zh-TW."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import random
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import soxr
import torch

from mili_tts.mili_tts_zh.config import Config

HANZI_RE = re.compile(r"[\u4e00-\u9fff]")
HANZI_NORM_RE = re.compile(r"[^\u4e00-\u9fff0-9A-Za-z]")
MIN_FRAMES = 32


def norm_hanzi(text: str) -> str:
    return HANZI_NORM_RE.sub("", text.strip())


def text_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def is_clean_text(text: str) -> bool:
    if not isinstance(text, str):
        return False
    s = text.strip()
    if len(s) < 2 or len(s) > 120:
        return False
    if "http://" in s or "https://" in s or "www." in s:
        return False
    hanzi = len(HANZI_RE.findall(s))
    return hanzi >= 2 and hanzi / max(1, len(s.replace(" ", ""))) >= 0.45


def decode_audio_bytes(raw_bytes: bytes, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Decode MP3/WAV bytes to mono float32 waveform using soundfile, falling back to ffmpeg."""
    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if target_sr is not None and sr != target_sr:
            wav = soxr.resample(wav, sr, target_sr, quality="HQ").astype(np.float32)
            sr = target_sr
        return wav, sr
    except Exception:
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-ac", "1"]
        if target_sr is not None:
            cmd += ["-ar", str(target_sr)]
        cmd += ["-f", "f32le", "pipe:1"]
        proc = subprocess.run(cmd, input=raw_bytes, capture_output=True, check=True)
        wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        sr = target_sr if target_sr is not None else 48000
        return wav, sr


def compute_audio_metrics(wav: np.ndarray, sr: int) -> dict:
    """Estimate clipping fraction, SNR (dB), and wideband HF energy ratio."""
    if wav.size == 0 or not np.isfinite(wav).all():
        return {"valid": False, "snr_db": -99.0, "clip_frac": 1.0, "hf_ratio_db": -99.0, "rms": 0.0, "dur_s": 0.0}
    wav = wav - float(np.mean(wav))
    clip_frac = float(np.mean(np.abs(wav) >= 0.99))
    rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    dur_s = len(wav) / float(sr)

    # Frame RMS for SNR estimation (25 ms frame, 10 ms hop)
    win = max(16, int(0.025 * sr))
    hop = max(8, int(0.010 * sr))
    if len(wav) < win * 3:
        return {"valid": False, "snr_db": -99.0, "clip_frac": clip_frac, "hf_ratio_db": -99.0, "rms": rms, "dur_s": dur_s}
    n_frames = 1 + (len(wav) - win) // hop
    idx = np.arange(win)[None, :] + np.arange(n_frames)[:, None] * hop
    frames = wav[idx]
    f_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    f_db = 20.0 * np.log10(f_rms + 1e-12)
    noise_db = float(np.percentile(f_db, 15))
    speech_db = float(np.percentile(f_db, 85))
    snr_db = speech_db - noise_db

    # Spectral energy ratio: 4-8 kHz vs 0.3-3 kHz (detects muffled/telephone mics)
    n_fft = 1024 if sr <= 24000 else 2048
    if len(wav) >= n_fft:
        # Take magnitude spectrum averaged overHann-windowed chunks
        h = n_fft // 2
        m = 1 + (len(wav) - n_fft) // h
        w_idx = np.arange(n_fft)[None, :] + np.arange(m)[:, None] * h
        window = np.hanning(n_fft).astype(np.float32)
        spec = np.abs(np.fft.rfft(wav[w_idx] * window, axis=1)) ** 2
        avg_spec = spec.mean(axis=0)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        low_band = (freqs >= 300.0) & (freqs <= 3000.0)
        high_band = (freqs >= 4000.0) & (freqs <= min(8000.0, sr * 0.48))
        e_low = float(avg_spec[low_band].mean()) + 1e-12
        e_high = float(avg_spec[high_band].mean()) + 1e-12
        hf_ratio_db = 10.0 * np.log10(e_high / e_low)
    else:
        hf_ratio_db = -99.0

    return {
        "valid": True,
        "snr_db": round(snr_db, 2),
        "clip_frac": round(clip_frac, 6),
        "hf_ratio_db": round(hf_ratio_db, 2),
        "rms": round(rms, 6),
        "dur_s": round(dur_s, 3),
    }


def normalize_wav(wav: np.ndarray, target_rms_db: float = -20.0, peak_limit_db: float = -1.0) -> np.ndarray:
    """Remove DC offset, normalize RMS to target_rms_db, and cap peak at peak_limit_db."""
    wav = wav.astype(np.float32) - float(np.mean(wav))
    rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    target_rms = 10.0 ** (target_rms_db / 20.0)
    if rms > 1e-6:
        wav = wav * (target_rms / rms)
    peak_limit = 10.0 ** (peak_limit_db / 20.0)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > peak_limit:
        wav = wav * (peak_limit / peak)
    return wav.astype(np.float32)


def extract_f0_stats(waves_24k: list[np.ndarray], device: str = "cpu") -> tuple[float, float]:
    """Compute median and IQR of voiced F0 (Hz) using torchfcpe."""
    from torchfcpe import spawn_bundled_infer_model

    model = spawn_bundled_infer_model(device=device)
    voiced_vals: list[np.ndarray] = []
    for wav in waves_24k:
        if len(wav) < 4096:
            continue
        x = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(-1).to(device)
        with torch.inference_mode():
            f0 = model.infer(
                x,
                sr=24000,
                decoder_mode="local_argmax",
                threshold=0.006,
                f0_min=50,
                f0_max=600,
                interp_uv=False,
                output_interp_target_length=max(1, len(wav) // 256),
            )
        arr = f0.squeeze().cpu().numpy()
        v = arr[arr > 40.0]
        if v.size:
            voiced_vals.append(v)
    if not voiced_vals:
        return 0.0, 0.0
    all_v = np.concatenate(voiced_vals)
    q25, q50, q75 = np.percentile(all_v, [25, 50, 75])
    return round(float(q50), 1), round(float(q75 - q25), 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/cv25_raw"))
    parser.add_argument("--audit-dir", type=Path, default=Path("outputs/speaker_audit"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/tw_speaker"))
    parser.add_argument("--min-tw-prob", type=float, default=0.85)
    parser.add_argument("--min-align", type=float, default=0.50)
    parser.add_argument("--min-voiced", type=float, default=1.5)
    parser.add_argument("--max-voiced", type=float, default=12.0)
    parser.add_argument("--top-k-audit", type=int, default=5)
    parser.add_argument("--audit-samples", type=int, default=30)
    parser.add_argument("--max-clips", type=int, default=0, help="0 = keep all clean clips of chosen speaker")
    parser.add_argument("--min-snr", type=float, default=12.0)
    parser.add_argument("--max-clip-frac", type=float, default=0.005)
    parser.add_argument("--val-count", type=int, default=100)
    parser.add_argument("--test-count", type=int, default=100)
    parser.add_argument("--voice-id", default="luroufan")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-speaker", default=None, help="Optionally override auto-selected client_id")
    args = parser.parse_args()

    args.audit_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    wavs_dir = args.out_dir / "wav24"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    shard_paths = sorted((args.raw_dir / "data").glob("*.parquet"))
    if not shard_paths:
        raise FileNotFoundError(f"no parquet shards found in {args.raw_dir / 'data'}")
    print(f"Found {len(shard_paths)} parquet shards: {[p.name for p in shard_paths]}")

    # Pass 1: Read metadata columns ONLY (no audio bytes!) to rank speakers fast.
    meta_frames = []
    available_cols = pq.read_schema(shard_paths[0]).names
    print("Parquet columns:", available_cols)
    wanted = [
        c for c in [
            "path", "client_id", "sentence", "gender", "age",
            "voiced_seconds", "alignment_score", "taiwan_logit", "taiwan_probability",
            "speaker_flagged", "up_votes", "down_votes", "accents",
        ] if c in available_cols
    ]
    for sp in shard_paths:
        split_name = "validated" if sp.name.startswith("validated-") else "other"
        tbl = pq.read_table(sp, columns=wanted)
        df = tbl.to_pandas()
        df["cv_split"] = split_name
        df["shard"] = sp.name
        meta_frames.append(df)
    all_df = pd.concat(meta_frames, ignore_index=True)
    print(f"Loaded metadata for {len(all_df):,} clips, {all_df['client_id'].nunique():,} speakers")

    # Apply metadata quality filters
    mask = (
        (~all_df["speaker_flagged"].fillna(True))
        & (all_df["taiwan_probability"].fillna(0.0) >= args.min_tw_prob)
        & (all_df["voiced_seconds"].fillna(0.0) >= args.min_voiced)
        & (all_df["voiced_seconds"].fillna(0.0) <= args.max_voiced)
        & (all_df["alignment_score"].fillna(1.0) >= args.min_align)
        & (all_df["sentence"].apply(is_clean_text))
    )
    filt = all_df[mask].copy()
    filt["norm_text"] = filt["sentence"].apply(norm_hanzi)
    print(f"After metadata filter: {len(filt):,} clips, {filt['client_id'].nunique():,} speakers")

    # Rank speakers by total clean voiced seconds (unique texts preferred)
    rows = []
    for cid, g in filt.groupby("client_id"):
        g_uniq = g.drop_duplicates(subset=["norm_text"])
        total_voiced_s = float(g_uniq["voiced_seconds"].sum())
        if len(g_uniq) < 100:
            continue
        gender_mode = str(g["gender"].dropna().mode().iloc[0]) if "gender" in g and not g["gender"].dropna().empty else "unknown"
        age_mode = str(g["age"].dropna().mode().iloc[0]) if "age" in g and not g["age"].dropna().empty else "unknown"
        rows.append({
            "client_id": cid,
            "client_prefix": cid[:12],
            "unique_clips": int(len(g_uniq)),
            "total_clips": int(len(g)),
            "voiced_hours": round(total_voiced_s / 3600.0, 3),
            "voiced_minutes": round(total_voiced_s / 60.0, 1),
            "mean_tw_prob": round(float(g_uniq["taiwan_probability"].mean()), 4),
            "mean_tw_logit": round(float(g_uniq["taiwan_logit"].mean()), 3),
            "mean_align": round(float(g_uniq["alignment_score"].dropna().mean()), 4),
            "gender": gender_mode,
            "age": age_mode,
            "validated_clips": int((g_uniq["cv_split"] == "validated").sum()),
            "other_clips": int((g_uniq["cv_split"] == "other").sum()),
            "shards": sorted(g_uniq["shard"].unique().tolist()),
        })
    rows.sort(key=lambda r: (r["voiced_hours"], r["mean_tw_prob"]), reverse=True)
    top15 = rows[:15]
    (args.audit_dir / "speaker_ranking.json").write_text(json.dumps(top15, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nTop 15 Taiwan CV25 speakers (unique clean clips):")
    for idx, r in enumerate(top15, 1):
        print(
            f"  {idx:2d}. {r['client_prefix']} | {r['unique_clips']:4d} clips | {r['voiced_hours']:.2f}h "
            f"| tw_p={r['mean_tw_prob']:.3f} | aln={r['mean_align']:.3f} | {r['gender']}/{r['age']} | val={r['validated_clips']}"
        )

    # Pass 2: Audio quality audit of top K candidates
    audit_candidates = top15[: args.top_k_audit]
    if args.force_speaker and all(r["client_id"] != args.force_speaker for r in audit_candidates):
        extra = [r for r in rows if r["client_id"] == args.force_speaker]
        if extra:
            audit_candidates.append(extra[0])
    target_cids = {r["client_id"] for r in audit_candidates}

    rng = random.Random(args.seed)
    sample_paths_by_cid: dict[str, set[str]] = {}
    for r in audit_candidates:
        cid = r["client_id"]
        paths = filt[filt["client_id"] == cid].drop_duplicates(subset=["norm_text"])["path"].tolist()
        rng.shuffle(paths)
        sample_paths_by_cid[cid] = set(paths[: args.audit_samples])

    needed_audit_paths = set().union(*sample_paths_by_cid.values())
    cid_by_path = dict(zip(filt["path"], filt["client_id"]))
    sent_by_path = dict(zip(filt["path"], filt["sentence"]))
    audio_metrics_by_cid: dict[str, list[dict]] = defaultdict(list)
    audio_samples_24k: dict[str, list[tuple[str, np.ndarray, str]]] = defaultdict(list)

    print(f"\nAuditing audio quality of top {len(audit_candidates)} speakers ({args.audit_samples} clips each)...")
    for sp in shard_paths:
        tbl = pq.read_table(sp, columns=["path", "audio"])
        paths_col = tbl["path"].to_pylist()
        audio_col = tbl["audio"]
        for i, p in enumerate(paths_col):
            if p not in needed_audit_paths:
                continue
            cid = cid_by_path[p]
            item = audio_col[i].as_py()
            raw_bytes = item["bytes"] if isinstance(item, dict) else item
            try:
                wav, sr = decode_audio_bytes(raw_bytes, target_sr=None)
                m = compute_audio_metrics(wav, sr)
                m["native_sr"] = sr
                m["path"] = p
                audio_metrics_by_cid[cid].append(m)
                if len(audio_samples_24k[cid]) < 8 and m["valid"]:
                    wav24 = soxr.resample(wav, sr, 24000, quality="HQ").astype(np.float32) if sr != 24000 else wav
                    audio_samples_24k[cid].append((p, wav24, sent_by_path[p]))
            except Exception as err:
                audio_metrics_by_cid[cid].append({"valid": False, "path": p, "error": str(err)})

    audit_report = []
    cand_dir = args.audit_dir / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    for rank, r in enumerate(audit_candidates, 1):
        cid = r["client_id"]
        ms = [m for m in audio_metrics_by_cid[cid] if m.get("valid")]
        if not ms:
            continue
        snr_med = float(np.median([m["snr_db"] for m in ms]))
        snr_p25 = float(np.percentile([m["snr_db"] for m in ms], 25))
        hf_med = float(np.median([m["hf_ratio_db"] for m in ms]))
        clip_max = float(max(m["clip_frac"] for m in ms))
        clip_mean = float(np.mean([m["clip_frac"] for m in ms]))
        dur_med = float(np.median([m["dur_s"] for m in ms]))
        srs = sorted({m["native_sr"] for m in ms})
        f0_med, f0_iqr = extract_f0_stats([w for _, w, _ in audio_samples_24k[cid]], device="cpu")
        # Composite quality score: cap SNR at 40 dB (avoid noise-gated digital-zero bias),
        # reward wideband HF & voiced hours, penalize muffled mics (hf_med < -24 dB) and clipping.
        snr_capped = min(snr_med, 40.0)
        hours_bonus = min(r["voiced_hours"], 3.0) * 12.0
        clip_penalty = 20.0 if clip_mean > 0.002 else (clip_mean * 2000.0)
        muffled_penalty = max(0.0, (-24.0 - hf_med) * 1.5)
        hf_score = max(-10.0, min(10.0, (hf_med + 25.0) * 0.5))
        score = snr_capped + hf_score + hours_bonus + (r["mean_tw_prob"] - 0.9) * 100.0 - clip_penalty - muffled_penalty
        entry = {
            **r,
            "audit_n": len(ms),
            "native_srs": srs,
            "snr_median_db": round(snr_med, 2),
            "snr_p25_db": round(snr_p25, 2),
            "hf_ratio_median_db": round(hf_med, 2),
            "clip_frac_mean": round(clip_mean, 6),
            "clip_frac_max": round(clip_max, 6),
            "dur_median_s": round(dur_med, 2),
            "f0_median_hz": f0_med,
            "f0_iqr_hz": f0_iqr,
            "quality_score": round(score, 2),
        }
        audit_report.append(entry)
        print(
            f"  cand {rank} ({r['client_prefix']}): SNR={snr_med:.1f}dB (p25={snr_p25:.1f}), "
            f"HF={hf_med:.1f}dB, clip={clip_mean:.5f}, F0={f0_med:.0f}Hz (IQR={f0_iqr:.0f}), "
            f"hrs={r['voiced_hours']:.2f}, score={score:.2f}"
        )
        # Export listening samples for top 3
        if rank <= 3:
            cdir = cand_dir / f"{rank}_{r['client_prefix']}"
            cdir.mkdir(parents=True, exist_ok=True)
            for j, (p, w24, txt) in enumerate(audio_samples_24k[cid]):
                wn = normalize_wav(w24)
                sf.write(cdir / f"sample_{j:02d}.wav", wn, 24000, subtype="PCM_16")
            (cdir / "transcripts.txt").write_text(
                "\n".join(f"sample_{j:02d}.wav\t{txt}" for j, (_, _, txt) in enumerate(audio_samples_24k[cid])) + "\n",
                encoding="utf-8",
            )

    audit_report.sort(key=lambda x: x["quality_score"], reverse=True)
    (args.audit_dir / "audio_quality_report.json").write_text(
        json.dumps(audit_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if not audit_report:
        raise RuntimeError("no valid audio candidates found")

    if args.force_speaker:
        chosen = next((x for x in audit_report if x["client_id"] == args.force_speaker), None)
        if chosen is None:
            raise ValueError(f"--force-speaker {args.force_speaker} not found in audit candidates")
    else:
        chosen = audit_report[0]
    chosen_cid = chosen["client_id"]
    print(f"\nSelected speaker: {chosen['client_prefix']} ({chosen['gender']}/{chosen['age']}, "
          f"SNR={chosen['snr_median_db']}dB, HF={chosen['hf_ratio_median_db']}dB, "
          f"F0={chosen['f0_median_hz']}Hz, est {chosen['voiced_hours']}h)")

    # Pass 3: Extract, filter, deduplicate, and resample ALL clean clips of the chosen speaker
    cfg = Config(voices=(args.voice_id,))
    spk_meta = filt[filt["client_id"] == chosen_cid].copy()
    spk_meta_by_path = {row["path"]: row for _, row in spk_meta.iterrows()}
    target_paths = set(spk_meta_by_path.keys())
    target_shards = set(spk_meta["shard"].unique().tolist())

    # Collect best clip per normalized text
    best_by_norm: dict[str, dict] = {}
    dropped = defaultdict(int)

    print(f"Extracting and cleaning clips from {len(target_shards)} shards for {chosen['client_prefix']}...")
    for sp in shard_paths:
        if sp.name not in target_shards:
            continue
        tbl = pq.read_table(sp, columns=["path", "audio"])
        paths_col = tbl["path"].to_pylist()
        audio_col = tbl["audio"]
        for i, p in enumerate(paths_col):
            if p not in target_paths:
                continue
            row = spk_meta_by_path[p]
            item = audio_col[i].as_py()
            raw_bytes = item["bytes"] if isinstance(item, dict) else item
            try:
                wav24, _ = decode_audio_bytes(raw_bytes, target_sr=cfg.sample_rate)
            except Exception:
                dropped["decode_error"] += 1
                continue
            m = compute_audio_metrics(wav24, cfg.sample_rate)
            if not m["valid"]:
                dropped["invalid_audio"] += 1
                continue
            if m["clip_frac"] > args.max_clip_frac:
                dropped["clipping"] += 1
                continue
            if m["snr_db"] < args.min_snr:
                dropped["low_snr"] += 1
                continue
            frames = int(np.ceil(len(wav24) / cfg.hop))
            if not MIN_FRAMES <= frames <= cfg.max_frames:
                dropped["bad_length"] += 1
                continue

            nt = row["norm_text"]
            rank_key = (m["snr_db"], float(row["alignment_score"]) if pd.notna(row["alignment_score"]) else 0.0)
            prev = best_by_norm.get(nt)
            if prev is not None and prev["rank_key"] >= rank_key:
                dropped["duplicate_text"] += 1
                continue

            stem = Path(p).stem
            wav_path = wavs_dir / f"{stem}.wav"
            wn = normalize_wav(wav24)
            sf.write(wav_path, wn, cfg.sample_rate, subtype="PCM_16")
            if prev is not None:
                # remove replaced lower-quality wav
                try:
                    Path(prev["audio"]).unlink(missing_ok=True)
                except OSError:
                    pass
                dropped["duplicate_text"] += 1

            best_by_norm[nt] = {
                "rank_key": rank_key,
                "id": stem,
                "text": str(row["sentence"]).strip(),
                "text_hash": text_hash(str(row["sentence"]).strip()),
                "norm_text": nt,
                "voice_id": args.voice_id,
                "audio": str(wav_path.resolve()),
                "dur_s": m["dur_s"],
                "snr_db": m["snr_db"],
                "clip_frac": m["clip_frac"],
                "hf_ratio_db": m["hf_ratio_db"],
                "tw_prob": round(float(row["taiwan_probability"]), 4),
                "align_score": round(float(row["alignment_score"]), 4) if pd.notna(row["alignment_score"]) else None,
            }

    kept = list(best_by_norm.values())
    kept.sort(key=lambda x: x["snr_db"], reverse=True)
    if args.max_clips > 0 and len(kept) > args.max_clips:
        kept = kept[: args.max_clips]
    print(f"Kept {len(kept)} unique clean clips (dropped={dict(dropped)})")
    total_dur_s = sum(x["dur_s"] for x in kept)
    print(f"Total curated duration: {total_dur_s / 3600.0:.2f} h ({total_dur_s / 60.0:.1f} min)")

    # Deterministic split with zero text overlap
    rng.shuffle(kept)
    val_n = min(args.val_count, max(20, len(kept) // 10))
    test_n = min(args.test_count, max(20, len(kept) // 10))
    val_rows = kept[:val_n]
    test_rows = kept[val_n : val_n + test_n]
    train_rows = kept[val_n + test_n :]

    # Verify zero leakage
    assert not ({r["text_hash"] for r in train_rows} & {r["text_hash"] for r in val_rows})
    assert not ({r["text_hash"] for r in train_rows} & {r["text_hash"] for r in test_rows})
    assert not ({r["text_hash"] for r in val_rows} & {r["text_hash"] for r in test_rows})
    assert not ({r["norm_text"] for r in train_rows} & {r["norm_text"] for r in val_rows})
    assert not ({r["norm_text"] for r in train_rows} & {r["norm_text"] for r in test_rows})

    gender = chosen["gender"] if chosen["gender"] in ("male", "female", "male_masculine", "female_feminine") else "unknown"
    if gender == "male_masculine":
        gender = "male"
    elif gender == "female_feminine":
        gender = "female"

    manifest_path = args.out_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for split_name, bucket in [("train", train_rows), ("validation", val_rows), ("test", test_rows)]:
            for r in bucket:
                rec = {
                    "id": r["id"],
                    "text": r["text"],
                    "voice_id": args.voice_id,
                    "audio": r["audio"],
                    "split": split_name,
                    "text_id": r["id"],
                    "origin": f"cv25_zh_tw:{chosen['client_prefix']}",
                    "source_license": "CC0-1.0",
                    "accent": "taiwan",
                    "gender": gender,
                    "age_group": chosen["age"],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "voice_id": args.voice_id,
        "client_id_prefix": chosen["client_prefix"],
        "gender": gender,
        "age": chosen["age"],
        "f0_median_hz": chosen["f0_median_hz"],
        "f0_iqr_hz": chosen["f0_iqr_hz"],
        "kept_clips": len(kept),
        "split_counts": {"train": len(train_rows), "validation": len(val_rows), "test": len(test_rows)},
        "total_duration_minutes": round(total_dur_s / 60.0, 2),
        "total_duration_hours": round(total_dur_s / 3600.0, 3),
        "snr_median_db": round(float(np.median([x["snr_db"] for x in kept])), 2),
        "hf_ratio_median_db": round(float(np.median([x["hf_ratio_db"] for x in kept])), 2),
        "mean_tw_prob": round(float(np.mean([x["tw_prob"] for x in kept])), 4),
        "dropped": dict(dropped),
        "manifest": str(manifest_path.resolve()),
    }
    (args.out_dir / "speaker_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path} and speaker_summary.json")


if __name__ == "__main__":
    main()
