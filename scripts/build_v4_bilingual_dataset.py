#!/usr/bin/env python3
"""Merge existing 50-speaker Taiwan Mandarin (`v3_tw_base`) + 50-speaker English (`en_libritts`)
into the unified bilingual `zh-en-l1-1` dataset (`data/v4_bilingual/annotations_mix/`).

Zero re-extraction or re-alignment for Taiwan Mandarin (token IDs 0..71 & tones 0..5 are bit-identical!).
Uses symlinks inside `annotations_mix/features/{train,validation,test}` so disk cost is ~0 and
`AnnotatedDataset`'s `is_relative_to` check passes cleanly.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

from luroufan_tts.acoustic.bilingual import zh_en_identity
from luroufan_tts.acoustic.config import Config, digest
from luroufan_tts.acoustic.data import AnnotatedDataset
from luroufan_tts.acoustic.prepare_features import atomic_json, read_jsonl

ZH_BASE = Path("data/v3_tw_base")
ZH_ANN = ZH_BASE / "annotations"
ZH_FEAT = ZH_BASE / "annotations" / "features"
EN_BASE = Path("data/v4_bilingual")
EN_ANN = EN_BASE / "annotations_en"
EN_FEAT = EN_BASE / "en_features"
OUT_ANN = EN_BASE / "annotations_mix"
OUT_FEAT = EN_BASE / "features"


def _ensure_hardlink(src: Path, dst: Path) -> None:
    src_r = src.resolve()
    if dst.exists() or dst.is_symlink():
        if not dst.is_symlink() and os.path.samefile(src_r, dst):
            return
        dst.unlink()
    os.link(src_r, dst)


def main() -> None:
    zh_cfg = json.loads((ZH_BASE / "config.json").read_text(encoding="utf-8"))
    en_cfg = json.loads((EN_BASE / "config_en.json").read_text(encoding="utf-8"))

    # Verify acoustic configs match exactly
    c_zh = Config.from_dict(zh_cfg)
    c_en = Config.from_dict(en_cfg)
    assert c_zh.acoustic_fingerprint == c_en.acoustic_fingerprint, "ZH and EN acoustic fingerprints differ!"

    all_voices = list(zh_cfg["voices"]) + list(en_cfg["voices"])
    assert len(all_voices) == len(set(all_voices)), "duplicate voice names!"
    mix_cfg_dict = dict(zh_cfg)
    mix_cfg_dict["voices"] = all_voices
    mix_cfg_dict["phase_noise"] = [0.0] * len(all_voices)
    mix_cfg = Config.from_dict(mix_cfg_dict)
    (EN_BASE / "config.json").write_text(json.dumps(mix_cfg_dict, indent=2) + "\n", encoding="utf-8")

    zh_en_id = zh_en_identity()
    ann_meta = {
        "annotation_version": 1,
        "acoustic": mix_cfg.acoustic_fingerprint,
        "input": zh_en_id,
        "sources": {"zh": str(ZH_ANN), "en": str(EN_ANN)},
    }
    ann_fp = digest(ann_meta)

    if OUT_FEAT.exists():
        shutil.rmtree(OUT_FEAT)
    OUT_ANN.mkdir(parents=True, exist_ok=True)
    OUT_FEAT.mkdir(parents=True, exist_ok=True)

    summary = {}
    for split in ("train", "validation", "test"):
        sdir = OUT_FEAT / split
        sdir.mkdir(parents=True, exist_ok=True)
        zh_rows = read_jsonl(ZH_ANN / f"{split}.jsonl")
        en_rows = read_jsonl(EN_ANN / f"{split}.jsonl")
        merged = []
        for r in zh_rows:
            src = (ZH_FEAT / r["path"]).resolve()
            dst_name = f"zh_{Path(r['path']).name}"
            _ensure_hardlink(src, sdir / dst_name)
            row = dict(r)
            row["path"] = f"{split}/{dst_name}"
            row["input"] = zh_en_id
            row["annotation"] = ann_fp
            row["lang"] = "zh"
            merged.append(row)
        for r in en_rows:
            src = (EN_FEAT / r["path"]).resolve()
            dst_name = f"en_{Path(r['path']).name}"
            _ensure_hardlink(src, sdir / dst_name)
            row = dict(r)
            row["path"] = f"{split}/{dst_name}"
            row["input"] = zh_en_id
            row["annotation"] = ann_fp
            row["lang"] = "en"
            merged.append(row)
        (OUT_ANN / f"{split}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in merged) + "\n", encoding="utf-8")
        summary[split] = {"zh": len(zh_rows), "en": len(en_rows), "total": len(merged)}
        print(f"Merged [{split}]: zh={len(zh_rows):,}, en={len(en_rows):,}, total={len(merged):,}", flush=True)

    atomic_json(OUT_ANN / "annotations.json", {"complete": True, "fingerprint": ann_fp, **ann_meta, "summary": summary})

    identity = {
        "name": "luroufan-tts-v4-bilingual-trunk",
        "version": "4.0.0",
        "license": "Apache-2.0",
        "input": zh_en_id,
        "data": [
            {"name": "Common Voice 25 zh-TW (Taiwan accent top-50)", "license": "CC0-1.0"},
            {"name": "LibriTTS-R train-clean-100 (50 speakers, 25F/25M)", "license": "CC-BY-4.0"},
        ],
    }
    (EN_BASE / "identity.json").write_text(json.dumps(identity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    recipe = {
        "batch_frames": 9000,
        "max_batch": 32,
        "learning_rate": 2.5e-4,
        "warmup": 400,
        "lr_schedule": "cosine",
        "min_lr_ratio": 0.15,
        "gan_start": 0,
        "gan_ratio": 0.7,
        "gan_ramp": 1000,
        "gan_scale_every": 4,
        "crops": 1,
        "reuse_d_real": True,
        "vocoder_crop_frames": 96,
        "amp": "bf16",
        "teacher_hold": 0,
        "teacher_ramp": 0,
        "teacher_final": 0.0,
        "validation_size": 64,
    }
    (EN_BASE / "recipe_v4_trunk.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")

    # Smoke-validate with AnnotatedDataset across all splits
    for split in ("train", "validation", "test"):
        ds = AnnotatedDataset(OUT_ANN / f"{split}.jsonl", mix_cfg, cache_max_items=16)
        item = ds[0]
        assert item["tokens"].max().item() < 111
        assert item["stress"].max().item() < 9
        print(f"Verified AnnotatedDataset [{split}]: len={len(ds):,}, sample frames={item['mel'].shape[0]}", flush=True)


if __name__ == "__main__":
    main()
