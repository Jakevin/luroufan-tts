#!/usr/bin/env python3
"""Rebuild unified `v4.2` bilingual (`zh-en-l1-1`) dataset with exact Mili v0.3.1 `#1` English word boundaries:
1. Remaps existing 8,241 LibriTTS-R clips (`data/v4_bilingual/en_alignments.jsonl`, zero MFA rerun).
2. Maps new Qwen3-TTS same-speaker modern EN clips (`data/v4_2_qwen/en_qwen_alignments.jsonl`).
3. Merges via hardlinks with all 36,740 real human CV25 Taiwan Mandarin clips.
"""
from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import subprocess

from luroufan_tts.acoustic.bilingual import EN_PHONE_SET, ZH_EN_SYMBOL_TO_ID, to_arpa_phone, zh_en_identity
from luroufan_tts.acoustic.config import Config, digest
from luroufan_tts.acoustic.data import AnnotatedDataset
from luroufan_tts.acoustic.prepare_features import atomic_json, read_jsonl

ROOT = Path(__file__).resolve().parent.parent
ZH_ANN = ROOT / "data/v3_tw_base/annotations"
ZH_FEAT = ROOT / "data/v3_tw_base/annotations/features"
LIBRI_FEAT = ROOT / "data/v4_bilingual/en_features"
LIBRI_ALIGN = ROOT / "data/v4_bilingual/en_alignments.jsonl"
QWEN_FEAT = ROOT / "data/v4_2_qwen/features"
QWEN_ALIGN = ROOT / "data/v4_2_qwen/en_qwen_alignments.jsonl"
OUT_BASE = ROOT / "data/v4_2_bilingual"
OUT_ANN = OUT_BASE / "annotations_mix"
OUT_FEAT = OUT_BASE / "features"


def _ensure_hardlink(src: Path, dst: Path) -> None:
    src_r = src.resolve()
    if dst.exists() or dst.is_symlink():
        if not dst.is_symlink() and os.path.samefile(src_r, dst):
            return
        dst.unlink()
    os.link(src_r, dst)


def bilingual_read_batch(texts: list[str]) -> list[dict]:
    """Phonemize English texts via `luroufan-yomi --bilingual` so training & WASM match bit-for-bit (`#1` boundaries!)."""
    payload = "\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in texts) + "\n"
    proc = subprocess.run(
        [
            str(ROOT / "target/release/luroufan-yomi"),
            "--yomi", str(ROOT / "outputs/v2/luroufan-yomi-v2-q4_1.gguf"),
            "--bilingual", "--batch-jsonl",
        ],
        input=payload, capture_output=True, text=True, check=True,
    )
    return [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]


def map_en_mfa_with_boundaries(
    symbols: list[str],
    tones: list[int],
    phones_tier: list[list],
    total_frames: int,
    hop: int,
    sample_rate: int,
    trim_offset_sec: float,
) -> tuple[list[int], dict] | str:
    """Align MFA `phones` tier onto `#1`-delimited `zh-en-l1-1` English token stream."""
    non_sil = [(float(a), float(b), str(p)) for a, b, p in phones_tier if p and p not in ("", "sil", "sp", "spn")]
    phone_indices = [i for i, s in enumerate(symbols) if s in EN_PHONE_SET]
    if len(non_sil) != len(phone_indices):
        return f"phone_count_mismatch:{len(non_sil)}!={len(phone_indices)}"

    for idx, (_a, _b, mp) in zip(phone_indices, non_sil):
        raw_st = max(0, tones[idx] - 5) if tones[idx] >= 6 else 0
        expected = to_arpa_phone(symbols[idx], raw_st)
        exp_base = expected[:-1] if expected[-1].isdigit() else expected
        mp_base = mp[:-1] if mp[-1].isdigit() else mp
        if exp_base != mp_base:
            return f"phone_label_mismatch:{mp}!={expected}"

    fps = sample_rate / hop
    durs = [0] * len(symbols)
    starts = [max(0, min(total_frames, int(round((a - trim_offset_sec) * fps)))) for a, _b, _p in non_sil]
    ends = [max(0, min(total_frames, int(round((b - trim_offset_sec) * fps)))) for _a, b, _p in non_sil]
    if not starts or ends[-1] <= 0:
        return "empty_alignment"

    durs[0] = max(0, starts[0])
    cursor = durs[0]
    max_phone_frames = 0
    for k, tok_idx in enumerate(phone_indices):
        next_start = starts[k + 1] if k + 1 < len(phone_indices) else ends[k]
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
            cap_end = max(cursor + 1, next_start)
            end = min(raw_end, cap_end)
        else:
            end = min(raw_end, total_frames)
        dur = max(1, end - cursor)
        durs[tok_idx] = dur
        if dur > max_phone_frames:
            max_phone_frames = dur
        cursor += dur

    # Trailing silence onto <eos>
    rem = total_frames - sum(durs)
    if rem < 0:
        return f"overflow:{rem}"
    durs[-1] += rem
    dur_s = max(total_frames * hop / sample_rate, 0.1)
    qc = {
        "n_phones": len(phone_indices),
        "max_phone_frames": max_phone_frames,
        "phones_per_second": round(len(phone_indices) / dur_s, 2),
    }
    return durs, qc


def load_aligns(path: Path) -> dict[str, dict]:
    out = {}
    with path.open(encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                obj = json.loads(ln)
                out[obj["id"]] = obj
    return out


def process_en_source(
    source_tag: str,
    feat_dir: Path,
    align_path: Path,
    cfg: Config,
    zh_en_id: dict,
    ann_fp: str,
    split_dst_dirs: dict[str, Path],
) -> tuple[dict[str, list[dict]], dict]:
    aligns = load_aligns(align_path)
    all_rows_by_split = {sp: read_jsonl(feat_dir / f"{sp}.jsonl") for sp in ("train", "validation", "test")}
    distinct = {}
    for rows in all_rows_by_split.values():
        for r in rows:
            if r["text_hash"] not in distinct:
                distinct[r["text_hash"]] = r["text"]
    keys = list(distinct.keys())
    print(f"[{source_tag}] Phonemizing {len(keys):,} unique English texts with `#1` word boundaries...", flush=True)
    fe_by_hash = {}
    # Batch in chunks of 1000 so stdout stays compact
    for s in range(0, len(keys), 1000):
        chunk = keys[s : s + 1000]
        outs = bilingual_read_batch([distinct[k] for k in chunk])
        for k, res in zip(chunk, outs):
            syms = res.get("symbols") or []
            tones = res.get("tones") or []
            if syms and "<unk>" not in syms and len(syms) == len(tones) and len(syms) <= cfg.max_tokens:
                fe_by_hash[k] = (syms, tones)

    out_by_split: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    stats = {}
    for sp in ("train", "validation", "test"):
        rej = defaultdict(int)
        for r in all_rows_by_split[sp]:
            fe_val = fe_by_hash.get(r["text_hash"])
            if not fe_val:
                rej["frontend"] += 1
                continue
            al = aligns.get(r["id"])
            if not al:
                rej["missing_align"] += 1
                continue
            syms, tones = fe_val
            mapped = map_en_mfa_with_boundaries(syms, tones, al["phones"], r["frames"], cfg.hop, cfg.sample_rate, float(r.get("trim_offset_sec", 0.0)))
            if isinstance(mapped, str):
                rej[mapped.split(":")[0]] += 1
                continue
            durs, qc = mapped
            if qc["max_phone_frames"] > 80 or not (4.0 <= qc["phones_per_second"] <= 34.0):
                rej["qc_gate"] += 1
                continue
            src_f = (feat_dir / r["path"]).resolve()
            dst_name = f"{source_tag}_{Path(r['path']).name}"
            _ensure_hardlink(src_f, split_dst_dirs[sp] / dst_name)
            out_by_split[sp].append({
                "id": r["id"],
                "split": sp,
                "speaker": r["speaker"],
                "text": r["text"],
                "text_hash": r["text_hash"],
                "path": f"{sp}/{dst_name}",
                "frames": r["frames"],
                "symbols": " ".join(syms),
                "tokens": [ZH_EN_SYMBOL_TO_ID[s] for s in syms],
                "stress": tones,
                "durations": durs,
                "qc": qc,
                "input": zh_en_id,
                "acoustic": cfg.acoustic_fingerprint,
                "annotation": ann_fp,
                "lang": "en",
                "source": source_tag,
            })
        stats[sp] = {"kept": len(out_by_split[sp]), "rejected": dict(rej)}
        print(f"  [{source_tag} {sp}]: kept={len(out_by_split[sp]):,}, rejected={dict(rej)}", flush=True)
    return out_by_split, stats


def main() -> None:
    mix_cfg_dict = json.loads((ROOT / "data/v4_bilingual/config.json").read_text(encoding="utf-8"))
    mix_cfg = Config.from_dict(mix_cfg_dict)
    zh_en_id = zh_en_identity()

    if OUT_FEAT.exists():
        shutil.rmtree(OUT_FEAT)
    OUT_ANN.mkdir(parents=True, exist_ok=True)
    OUT_FEAT.mkdir(parents=True, exist_ok=True)
    (OUT_BASE / "config.json").write_text(json.dumps(mix_cfg_dict, indent=2) + "\n", encoding="utf-8")

    ann_meta = {
        "annotation_version": 2,
        "en_word_boundaries": "#1",
        "acoustic": mix_cfg.acoustic_fingerprint,
        "input": zh_en_id,
        "sources": ["zh_cv25", "en_libritts", "en_qwen_tw"],
    }
    ann_fp = digest(ann_meta)
    split_dst_dirs = {}
    for sp in ("train", "validation", "test"):
        d = OUT_FEAT / sp
        d.mkdir(parents=True, exist_ok=True)
        split_dst_dirs[sp] = d

    libri_out, libri_stats = process_en_source("en_libritts", LIBRI_FEAT, LIBRI_ALIGN, mix_cfg, zh_en_id, ann_fp, split_dst_dirs)
    qwen_out, qwen_stats = process_en_source("en_qwen_tw", QWEN_FEAT, QWEN_ALIGN, mix_cfg, zh_en_id, ann_fp, split_dst_dirs)

    summary = {"en_libritts": libri_stats, "en_qwen_tw": qwen_stats, "zh_cv25": {}}
    for sp in ("train", "validation", "test"):
        zh_rows = read_jsonl(ZH_ANN / f"{sp}.jsonl")
        merged = []
        for r in zh_rows:
            src_f = (ZH_FEAT / r["path"]).resolve()
            dst_name = f"zh_{Path(r['path']).name}"
            _ensure_hardlink(src_f, split_dst_dirs[sp] / dst_name)
            row = dict(r)
            row["path"] = f"{sp}/{dst_name}"
            row["input"] = zh_en_id
            row["annotation"] = ann_fp
            row["lang"] = "zh"
            row["source"] = "zh_cv25"
            merged.append(row)
        merged.extend(libri_out[sp])
        merged.extend(qwen_out[sp])
        (OUT_ANN / f"{sp}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in merged) + "\n", encoding="utf-8")
        summary["zh_cv25"][sp] = len(zh_rows)
        print(f"Merged [{sp}]: zh={len(zh_rows):,}, libri={len(libri_out[sp]):,}, qwen={len(qwen_out[sp]):,}, total={len(merged):,}", flush=True)

    atomic_json(OUT_ANN / "annotations.json", {"complete": True, "fingerprint": ann_fp, **ann_meta, "summary": summary})
    identity = {
        "name": "luroufan-tts-v4_2-bilingual-trunk",
        "version": "4.2.0",
        "license": "Apache-2.0",
        "input": zh_en_id,
        "data": [
            {"name": "Common Voice 25 zh-TW (Taiwan accent top-50)", "license": "CC0-1.0"},
            {"name": "LibriTTS-R train-clean-100 (50 speakers, 25F/25M, #1 word boundaries)", "license": "CC-BY-4.0"},
            {"name": "Qwen3-TTS-12Hz-1.7B-Base modern conversational EN (luroufan_girl + tw_spk_02, #1 word boundaries)", "license": "Apache-2.0"},
        ],
    }
    (OUT_BASE / "identity.json").write_text(json.dumps(identity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Sanity check AnnotatedDataset + verify `#1` exists in EN rows!
    for sp in ("train", "validation", "test"):
        ds = AnnotatedDataset(OUT_ANN / f"{sp}.jsonl", mix_cfg, cache_max_items=8)
        sample_en = next(r for r in ds.rows if r["source"] == "en_qwen_tw")
        assert "#1" in sample_en["symbols"], f"missing #1 in {sample_en['symbols']}"
        assert ds[0]["tokens"].max().item() < 111
        assert ds[0]["stress"].max().item() < 9
        print(f"Verified [{sp}]: len={len(ds):,}, sample qwen EN symbols={sample_en['symbols'][:80]}", flush=True)


if __name__ == "__main__":
    main()
