#!/usr/bin/env python3
"""Prepare Taiwan Mandarin M2 dataset: features, MFA alignment, tone_gate audit, annotations, anchors, and ~10% replay."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import time

import numpy as np
import soundfile as sf
import torch

from mili_tts.mili_tts_zh.config import Config
from mili_tts.mili_tts_zh.mfa_zh import (
    build_zh_l1_mfa_dict,
    extract_syllables,
    map_mfa_to_durations,
    parse_textgrid_tiers,
)
from mili_tts.mili_tts_zh.prepare_zh_dataset import build_zh_annotations, load_alignments_jsonl
from mili_tts.mili_tts_zh.prepare_zh_features import atomic_json, prepare_features, read_jsonl
from mili_tts.mili_tts_zh.text import ZhFrontendClient
from mili_tts.mili_tts_zh.tone_gate import check_utterance_tones, f0_from_prosody

MFA_ENV_BIN = Path("mfa_env/bin")
MFA_ACOUSTIC = Path("mfa_models/mandarin_mfa.zip")
YOMI_GGUF = Path("assets_hf/mili-tts/mili-yomi-zh/mili-yomi-zh-q8_0.gguf")
BASE_CKPT = Path("assets_hf/mili-tts/base/last.pt")
REPLAY_DIR = Path("assets_hf/mili-tts/base/replay")
SPLITS = ("train", "validation", "test")
HANZI_NORM_RE = re.compile(r"[^\u4e00-\u9fff0-9A-Za-z]")


def norm_hanzi(text: str) -> str:
    return HANZI_NORM_RE.sub("", text.strip())


def write_split_sources(manifest_path: Path, sources_dir: Path) -> dict[str, int]:
    sources_dir.mkdir(parents=True, exist_ok=True)
    buckets: dict[str, list[dict]] = {sp: [] for sp in SPLITS}
    for row in read_jsonl(manifest_path):
        buckets[row["split"]].append(row)
    counts = {}
    for sp, rows in buckets.items():
        if not rows:
            continue
        p = sources_dir / f"{sp}.jsonl"
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        counts[sp] = len(rows)
    return counts


def run_mfa_single_speaker(
    sources_dir: Path,
    out_dir: Path,
    frontend: ZhFrontendClient,
    jobs: int = 8,
    single_speaker: bool = True,
    beam: int = 100,
    retry_beam: int = 400,
    mfa_env_bin: Path = MFA_ENV_BIN,
    mfa_acoustic: Path = MFA_ACOUSTIC,
) -> dict:
    t0 = time.perf_counter()
    mfa_work = out_dir / "mfa_work"
    if mfa_work.exists():
        shutil.rmtree(mfa_work)
    corpus_dir = mfa_work / "corpus"
    tg_dir = mfa_work / "tg"
    tmp_dir = mfa_work / "tmp"
    for d in (corpus_dir, tg_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    rows = []
    for sp in SPLITS:
        sp_path = sources_dir / f"{sp}.jsonl"
        if sp_path.exists():
            rows.extend(read_jsonl(sp_path))
    rows.sort(key=lambda r: r["id"])

    fe_results = frontend.phonemize_batch([r["text"] for r in rows])
    used_syllables: set[tuple[str, str, int]] = set()
    skipped_m0 = 0
    prepared = 0
    for row, res in zip(rows, fe_results):
        try:
            syls = extract_syllables(res.symbols, res.tones)
        except ValueError:
            skipped_m0 += 1
            continue
        if not syls:
            skipped_m0 += 1
            continue
        for s in syls:
            used_syllables.add((s.initial, s.final, s.tone))
        spk_dir = corpus_dir / row["voice_id"]
        spk_dir.mkdir(exist_ok=True)
        audio_p = Path(row["audio"])
        if not audio_p.is_absolute():
            audio_p = (sources_dir / audio_p).resolve()
        os.symlink(audio_p, spk_dir / f"{row['id']}.wav")
        (spk_dir / f"{row['id']}.lab").write_text(" ".join(s.mfa_word for s in syls) + "\n", encoding="utf-8")
        prepared += 1

    dict_path = mfa_work / "zh_l1_mfa.dict"
    n_dict = build_zh_l1_mfa_dict(mfa_acoustic, dict_path, syllables=used_syllables)
    cfg_path = mfa_work / "align_cfg.yaml"
    cfg_path.write_text(f"beam: {beam}\nretry_beam: {retry_beam}\n", encoding="utf-8")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PATH"] = f"{mfa_env_bin.resolve()}:{env.get('PATH', '')}"
    env["MFA_ROOT_DIR"] = str(tmp_dir.resolve())
    env["TMPDIR"] = str(tmp_dir.resolve())
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    cmd = [
        str((mfa_env_bin / "mfa").resolve()),
        "align",
        "--clean",
        "--no_use_postgres",
        "--no_tokenization",
        "-j", str(jobs),
        "--config_path", str(cfg_path.resolve()),
        "-t", str(tmp_dir.resolve()),
    ]
    if single_speaker:
        cmd.append("--single_speaker")
    cmd += [
        str(corpus_dir.resolve()),
        str(dict_path.resolve()),
        str(mfa_acoustic.resolve()),
        str(tg_dir.resolve()),
    ]
    print(f"Running MFA align ({prepared} utts, single_speaker={single_speaker}, jobs={jobs})...", flush=True)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"MFA align failed (rc={proc.returncode})\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )

    align_path = out_dir / "alignments.jsonl"
    aligned = 0
    with align_path.with_suffix(".jsonl.tmp").open("w", encoding="utf-8") as f:
        for tg in sorted(tg_dir.rglob("*.TextGrid")):
            words, phones = parse_textgrid_tiers(tg)
            if not words or not phones:
                continue
            rec = {
                "id": tg.stem,
                "speaker": tg.parent.name,
                "words": [[round(a, 4), round(b, 4), w] for a, b, w in words],
                "phones": [[round(a, 4), round(b, 4), p] for a, b, p in phones],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            aligned += 1
    os.replace(align_path.with_suffix(".jsonl.tmp"), align_path)
    shutil.rmtree(mfa_work, ignore_errors=True)

    summary = {
        "prepared": prepared,
        "skipped_m0": skipped_m0,
        "aligned": aligned,
        "failed": prepared - aligned,
        "pass_rate": round(aligned / max(1, prepared), 4),
        "dict_entries": n_dict,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    atomic_json(out_dir / "mfa_summary.json", summary)
    print(f"MFA done: {summary}", flush=True)
    return summary


def _extract_hanzi_chars(text: str) -> list[str]:
    return [ch for ch in text if "\u4e00" <= ch <= "\u9fff"]


def run_tone_gate_audit(
    out_dir: Path,
    config: Config,
    frontend: ZhFrontendClient,
    report_path: Path,
    splits: tuple[str, ...] = SPLITS,
) -> tuple[set[str], dict]:
    """Run tone_gate.py on aligned features, save report, return set of failed clip IDs."""
    features_dir = out_dir / "features"
    alignments = load_alignments_jsonl(out_dir / "alignments.jsonl")
    all_rows = []
    for sp in splits:
        p = features_dir / f"{sp}.jsonl"
        if p.exists():
            all_rows.extend(read_jsonl(p))

    # Phonemize distinct texts with the exact same frontend
    distinct = {}
    for r in all_rows:
        distinct.setdefault(r["text_hash"], r["text"])
    keys = list(distinct.keys())
    fe_res = frontend.phonemize_batch([distinct[k] for k in keys])
    fe_by_hash = dict(zip(keys, fe_res))

    failed_ids: set[str] = set()
    passed = 0
    errors = 0
    flag_counter: Counter = Counter()
    flag_examples: dict[tuple, list[str]] = defaultdict(list)
    total_checked_syls = 0
    total_flagged_syls = 0

    for row in all_rows:
        aln = alignments.get(row["id"])
        if aln is None:
            continue
        res = fe_by_hash[row["text_hash"]]
        try:
            feat = torch.load(features_dir / row["path"], map_location="cpu", weights_only=True)
            f0 = f0_from_prosody(feat["prosody"], pitch_reference_hz=config.pitch_reference_hz)
            durations, _ = map_mfa_to_durations(
                symbols=list(res.symbols),
                tones=list(res.tones),
                word_intervals=aln["words"],
                phone_intervals=aln["phones"],
                total_frames=row["frames"],
                hop=config.hop,
                sample_rate=config.sample_rate,
                trim_offset_sec=float(row.get("trim_offset_sec", 0.0)),
            )
            tg = check_utterance_tones(res.symbols, res.tones, durations, f0)
        except ValueError:
            errors += 1
            continue

        total_checked_syls += tg.checked_syllables
        total_flagged_syls += len(tg.flagged_syllables)
        hchars = _extract_hanzi_chars(row["text"])
        for v in tg.flagged_syllables:
            ch = hchars[v.syllable_index] if v.syllable_index < len(hchars) and len(hchars) == (tg.checked_syllables + tg.skipped_syllables) else "?"
            key = (v.mfa_word, ch, v.tone, v.reason)
            flag_counter[key] += 1
            if len(flag_examples[key]) < 3:
                flag_examples[key].append(row["text"][:40])

        if tg.passed:
            passed += 1
        else:
            failed_ids.add(row["id"])

    total = passed + len(failed_ids)
    top_flagged = [
        {"mfa_word": k[0], "hanzi": k[1], "expected_tone": k[2], "reason": k[3], "count": cnt, "examples": flag_examples[k]}
        for k, cnt in flag_counter.most_common(30)
    ]
    report = {
        "total_evaluated": total,
        "passed": passed,
        "failed": len(failed_ids),
        "pass_rate": round(passed / max(1, total), 4),
        "align_or_parse_errors": errors,
        "total_checked_syllables": total_checked_syls,
        "total_flagged_syllables": total_flagged_syls,
        "syllable_flag_rate": round(total_flagged_syls / max(1, total_checked_syls), 4),
        "top_30_flagged": top_flagged,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(report_path, report)
    # Also save failed_ids list for filtering annotations
    atomic_json(out_dir / "tone_gate_failed_ids.json", {"failed_ids": sorted(failed_ids)})
    print(
        f"Tone gate: passed={passed}/{total} ({report['pass_rate']*100:.2f}%), "
        f"syllable_flag_rate={report['syllable_flag_rate']*100:.2f}% -> {report_path}",
        flush=True,
    )
    return failed_ids, report


def filter_features_by_ids(features_dir: Path, failed_ids: set[str], splits: tuple[str, ...] = SPLITS) -> dict:
    """Create a filtered view (symlinks) inside features_filtered/ excluding tone-gate failed IDs."""
    # NOTE: preserve exact .pt paths relative to features_dir by symlinking split subdirs
    dst = features_dir.parent / "features_filtered"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(features_dir / "features.json", dst / "features.json")
    counts = {}
    for sp in splits:
        os.symlink((features_dir / sp).resolve(), dst / sp)
        src_jsonl = features_dir / f"{sp}.jsonl"
        if not src_jsonl.exists():
            continue
        rows = read_jsonl(src_jsonl)
        # Only filter train split aggressively; keep val/test clean too? Filter all so metrics reflect clean data
        kept = [r for r in rows if r["id"] not in failed_ids]
        (dst / f"{sp}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8"
        )
        meta = json.loads((features_dir / f"{sp}.preparation.json").read_text(encoding="utf-8"))
        meta["accepted"] = len(kept)
        meta["tone_gate_removed"] = len(rows) - len(kept)
        atomic_json(dst / f"{sp}.preparation.json", meta)
        counts[sp] = {"kept": len(kept), "removed": len(rows) - len(kept)}
    return counts


def compute_f0_anchors(tw_features_dir: Path, replay_manifest: Path, base_ckpt: Path, k: int = 4, voice_id: str = "luroufan") -> dict:
    """Find k base AISHELL-3 speakers with median voiced F0 closest to the Taiwan speaker."""
    state = torch.load(base_ckpt, map_location="cpu", weights_only=True)
    base_voices = set(state["config"]["voices"])

    # Compute Taiwan speaker median voiced F0 from extracted prosody
    tw_f0s = []
    for r in read_jsonl(tw_features_dir / "train.jsonl")[:200]:
        feat = torch.load(tw_features_dir / r["path"], map_location="cpu", weights_only=True)
        f0 = f0_from_prosody(feat["prosody"], pitch_reference_hz=float(state["config"]["pitch_reference_hz"]))
        v = f0[f0 > 40.0]
        if v.size:
            tw_f0s.append(v)
    tw_median = float(np.median(np.concatenate(tw_f0s)))

    # Group replay wavs by base speaker and estimate F0 using torchfcpe
    from torchfcpe import spawn_bundled_infer_model
    model = spawn_bundled_infer_model(device="cpu")

    by_spk: dict[str, list[Path]] = defaultdict(list)
    for r in read_jsonl(replay_manifest):
        vid = r["voice_id"]
        if vid in base_voices:
            p = replay_manifest.parent / r["audio"]
            if p.is_file():
                by_spk[vid].append(p)

    spk_f0 = []
    print(f"Computing median F0 for {len(by_spk)} base replay speakers (target tw_f0={tw_median:.1f} Hz)...", flush=True)
    for vid, paths in sorted(by_spk.items()):
        vals = []
        for p in paths[:3]:
            wav, sr = sf.read(p, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if len(wav) < 4096:
                continue
            x = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(-1)
            with torch.inference_mode():
                f0 = model.infer(
                    x, sr=sr, decoder_mode="local_argmax", threshold=0.006,
                    f0_min=50, f0_max=600, interp_uv=False,
                    output_interp_target_length=max(1, len(wav) // 256),
                )
            arr = f0.squeeze().cpu().numpy()
            v = arr[arr > 40.0]
            if v.size:
                vals.append(v)
        if vals:
            med = float(np.median(np.concatenate(vals)))
            spk_f0.append((abs(med - tw_median), med, vid))
    spk_f0.sort()
    top = [{"voice_id": v, "f0_hz": round(m, 1), "diff_hz": round(d, 1)} for d, m, v in spk_f0[:k]]
    anchor_spec = f"{voice_id}=" + ",".join(x["voice_id"] for x in top)
    out = {"tw_f0_hz": round(tw_median, 1), "anchors": top, "anchor_spec": anchor_spec}
    print(f"F0-nearest anchors: {out}", flush=True)
    return out


def prepare_replay_dataset(
    tw_m2_dir: Path,
    replay_manifest: Path,
    replay_out: Path,
    merged_out: Path,
    base_ckpt: Path,
    frontend: ZhFrontendClient,
    ratio: float = 0.10,
    seed: int = 42,
    jobs: int = 8,
) -> dict:
    """Sample ~10% of TW train clips from base/replay (balanced across speakers), align, and merge."""
    state = torch.load(base_ckpt, map_location="cpu", weights_only=True)
    base_voices = set(state["config"]["voices"])

    tw_train_rows = read_jsonl(tw_m2_dir / "annotations" / "train.jsonl")
    tw_all_norms = set()
    for sp in SPLITS:
        p = tw_m2_dir / "annotations" / f"{sp}.jsonl"
        if p.exists():
            for r in read_jsonl(p):
                tw_all_norms.add(norm_hanzi(r["text"]))

    n_replay_train = max(60, int(round(len(tw_train_rows) * ratio)))
    n_replay_val = max(16, int(round(n_replay_train * 0.15)))

    pool_by_spk: dict[str, list[dict]] = defaultdict(list)
    seen_norm = set(tw_all_norms)
    for r in read_jsonl(replay_manifest):
        vid = r["voice_id"]
        if vid not in base_voices:
            continue
        nt = norm_hanzi(r["text"])
        if nt in seen_norm:
            continue
        audio_p = (replay_manifest.parent / r["audio"]).resolve()
        if not audio_p.is_file():
            continue
        seen_norm.add(nt)
        rec = dict(r)
        rec["audio"] = str(audio_p)
        pool_by_spk[vid].append(rec)

    rng = random.Random(seed)
    for spk in pool_by_spk:
        rng.shuffle(pool_by_spk[spk])

    # Round-robin sample across base speakers for maximum speaker diversity
    selected = []
    spks = sorted(pool_by_spk.keys())
    idx = 0
    while len(selected) < n_replay_train + n_replay_val:
        progressed = False
        for spk in spks:
            if idx < len(pool_by_spk[spk]):
                selected.append(pool_by_spk[spk][idx])
                progressed = True
                if len(selected) >= n_replay_train + n_replay_val:
                    break
        if not progressed:
            break
        idx += 1

    rng.shuffle(selected)
    val_rows = []
    for r in selected[:n_replay_val]:
        rr = dict(r)
        rr["split"] = "validation"
        val_rows.append(rr)
    train_rows = []
    for r in selected[n_replay_val:]:
        rr = dict(r)
        rr["split"] = "train"
        train_rows.append(rr)

    replay_sources = replay_out / "sources"
    replay_sources.mkdir(parents=True, exist_ok=True)
    (replay_sources / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows), encoding="utf-8")
    (replay_sources / "validation.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val_rows), encoding="utf-8")
    # Provide an empty test.jsonl placeholder or only process ("train", "validation")
    replay_voices = tuple(sorted({r["voice_id"] for r in train_rows + val_rows}))
    cfg = Config(voices=replay_voices)

    for sp in ("train", "validation"):
        prepare_features(replay_sources / f"{sp}.jsonl", replay_out / "features", sp, cfg, device="cpu", trim=True, compact=True, workers=jobs)

    run_mfa_single_speaker(replay_sources, replay_out, frontend, jobs=jobs, single_speaker=False)
    build_zh_annotations(replay_out / "features", replay_out / "alignments.jsonl", replay_out / "annotations", cfg, frontend, splits=("train", "validation"))
    (replay_out / "voices.txt").write_text("\n".join(replay_voices) + "\n", encoding="utf-8")
    atomic_json(replay_out / "identity.json", {
        "name": "aishell3-replay-10pct",
        "version": "v1",
        "license": "Apache-2.0",
        "data": [{"name": "AISHELL-3 replay subset", "source": "https://www.openslr.org/93/", "license": "Apache-2.0", "clips": len(train_rows) + len(val_rows)}],
    })

    # Merge TW + replay using scripts/merge_m2_datasets.py (on train & validation splits)
    merge_script = Path("scripts/merge_m2_datasets.py").resolve()
    cmd = [
        str(Path(".venv/bin/python").absolute()),
        str(merge_script),
        "--inputs", str(tw_m2_dir.resolve()), str(replay_out.resolve()),
        "--output", str(merged_out.resolve()),
        "--splits", "train,validation",
        "--name", "luroufan-tw-plus-replay10",
    ]
    print("Merging datasets:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"merge_m2_datasets failed:\n{proc.stdout}\n{proc.stderr}")
    print(proc.stdout[-1000:], flush=True)
    return {"replay_train": len(train_rows), "replay_val": len(val_rows), "replay_speakers": len(replay_voices)}


def write_config_and_recipe(base_ckpt: Path, voice_id: str, out_config: Path, out_recipe: Path) -> None:
    state = torch.load(base_ckpt, map_location="cpu", weights_only=True)
    cfg = dict(state["config"])
    if voice_id not in cfg["voices"]:
        cfg["voices"] = list(cfg["voices"]) + [voice_id]
        pn = list(cfg.get("phase_noise", []))
        if pn:
            pn.append(pn[0])
            cfg["phase_noise"] = pn
    atomic_json(out_config, cfg)
    recipe = {
        "batch_frames": 9000,
        "max_batch": 32,
        "learning_rate": 1e-4,
        "warmup": 300,
        "lr_half_life": 100000,
        "lr_schedule": "cosine",
        "min_lr_ratio": 0.05,
        "grad_clip": 10.0,
        "gan_start": 6000,
        "gan_ratio": 0.7,
        "gan_ramp": 3000,
        "gan_scale_every": 4,
        "feature_matching": 30.0,
        "gan_scale_max": 2000.0,
        "crop_samples": 8192,
        "crops": 1,
        "vocoder_crop_frames": 64,
        "validation_size": 64,
        "seed": 20261230,
    }
    atomic_json(out_recipe, recipe)
    print(f"Wrote {out_config} (voices={len(cfg['voices'])}) and {out_recipe}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=("all", "features", "mfa", "tone_gate", "annotations", "anchors", "replay", "config"))
    parser.add_argument("--manifest", type=Path, default=Path("data/tw_speaker/manifest.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/m2_tw_speaker"))
    parser.add_argument("--replay-out", type=Path, default=Path("data/m2_replay"))
    parser.add_argument("--merged-out", type=Path, default=Path("data/m2_tw_plus_replay10"))
    parser.add_argument("--voice-id", default="luroufan")
    parser.add_argument("--yomi", type=Path, default=YOMI_GGUF)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--replay-ratio", type=float, default=0.10)
    parser.add_argument("--tone-gate-report", type=Path, default=Path("outputs/speaker_audit/tone_gate_report.json"))
    parser.add_argument("--out-config", type=Path, default=Path("data/config_tw.json"))
    parser.add_argument("--out-recipe", type=Path, default=Path("data/recipe_tw.json"))
    args = parser.parse_args()

    cfg = Config(voices=(args.voice_id,))
    fe = ZhFrontendClient(yomi_model=args.yomi if args.yomi.is_file() else None)
    print(f"Using zh-frontend={fe.binary} yomi={fe.yomi_model}", flush=True)

    sources_dir = args.out_dir / "sources"
    if args.stage in ("all", "features"):
        counts = write_split_sources(args.manifest, sources_dir)
        print("Split source counts:", counts, flush=True)
        for sp in SPLITS:
            if (sources_dir / f"{sp}.jsonl").exists():
                prepare_features(sources_dir / f"{sp}.jsonl", args.out_dir / "features", sp, cfg, device="cpu", trim=True, compact=True, workers=args.jobs)

    if args.stage in ("all", "mfa"):
        if not (sources_dir / "train.jsonl").exists():
            write_split_sources(args.manifest, sources_dir)
        run_mfa_single_speaker(sources_dir, args.out_dir, fe, jobs=args.jobs, single_speaker=True)

    if args.stage in ("all", "tone_gate"):
        run_tone_gate_audit(args.out_dir, cfg, fe, args.tone_gate_report)

    if args.stage in ("all", "annotations"):
        failed_path = args.out_dir / "tone_gate_failed_ids.json"
        failed_ids = set(json.loads(failed_path.read_text(encoding="utf-8"))["failed_ids"]) if failed_path.exists() else set()
        fcounts = filter_features_by_ids(args.out_dir / "features", failed_ids, SPLITS)
        print("Filtered feature counts:", fcounts, flush=True)
        summary = build_zh_annotations(args.out_dir / "features_filtered", args.out_dir / "alignments.jsonl", args.out_dir / "annotations", cfg, fe, splits=SPLITS)
        print("Annotation summary:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        (args.out_dir / "voices.txt").write_text(f"{args.voice_id}\n", encoding="utf-8")
        atomic_json(args.out_dir / "identity.json", {
            "name": "luroufan-tts-tw",
            "version": "v1",
            "license": "CC0-1.0",
            "description": "Taiwan Mandarin single-speaker adaptation of mili-tts trained on Common Voice 25 zh-TW clean Taiwan-accented speech",
            "data": [{
                "name": "Common Voice 25 zh-TW clean Taiwan-accented speech (single speaker)",
                "source": "https://huggingface.co/datasets/JacobLinCool/common_voice_25_zh-TW_taiwan_accent",
                "license": "CC0-1.0",
                "voice_id": args.voice_id,
            }],
        })

    if args.stage in ("all", "anchors"):
        anchors = compute_f0_anchors(args.out_dir / "features", REPLAY_DIR / "manifest.jsonl", BASE_CKPT, k=4, voice_id=args.voice_id)
        atomic_json(args.out_dir / "anchors.json", anchors)

    if args.stage in ("all", "replay"):
        rinfo = prepare_replay_dataset(args.out_dir, REPLAY_DIR / "manifest.jsonl", args.replay_out, args.merged_out, BASE_CKPT, fe, ratio=args.replay_ratio, jobs=args.jobs)
        atomic_json(args.out_dir / "replay_info.json", rinfo)

    if args.stage in ("all", "config"):
        write_config_and_recipe(BASE_CKPT, args.voice_id, args.out_config, args.out_recipe)


if __name__ == "__main__":
    main()
