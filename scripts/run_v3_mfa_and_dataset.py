#!/usr/bin/env python3
"""Prepare MFA corpus from feature-accepted v3 clips, align with MFA, parse TextGrids, and build annotations."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from luroufan_tts.acoustic.config import Config
from luroufan_tts.acoustic.mfa import build_zh_l1_mfa_dict, extract_syllables, parse_textgrid_tiers
from luroufan_tts.acoustic.prepare_dataset import build_zh_annotations
from luroufan_tts.acoustic.prepare_features import read_jsonl
from luroufan_tts.acoustic.text import LuroufanYomiClient

BASE = Path("data/v3_tw_base")
FEATURES = BASE / "features"
CORPUS = BASE / "mfa_corpus"
TEXTGRIDS = BASE / "mfa_textgrids"
DICT_PATH = BASE / "mfa_dict.txt"
ALIGNMENTS_JSONL = BASE / "alignments.jsonl"
ANNOTATIONS = BASE / "annotations"
ANNOTATIONS_GIRL = BASE / "annotations_girl"
MFA_BIN = Path("mfa_env/bin/mfa")
MFA_MODEL = Path("mfa_models/mandarin_mfa.zip")
YOMI_MODEL = Path("outputs/v2/luroufan-yomi-v2-q4_1.gguf")
SPLITS = ("train", "validation", "test")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-corpus", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    voices = tuple(v.strip() for v in (BASE / "voices.txt").read_text(encoding="utf-8").splitlines() if v.strip())
    cfg = Config.from_dict(json.loads((BASE / "config.json").read_text(encoding="utf-8")))
    assert cfg.voices == voices

    fe = LuroufanYomiClient(yomi_model=YOMI_MODEL)

    if not args.skip_corpus:
        # 1. Collect all feature-accepted clips
        all_rows = []
        for s in SPLITS:
            all_rows.extend(read_jsonl(FEATURES / f"{s}.jsonl"))
        print(f"Total feature-accepted clips: {len(all_rows):,}")

        # 2. Batch-phonemize distinct texts with Taiwan-native luroufan-yomi v2.1
        distinct_texts: dict[str, str] = {}
        for r in all_rows:
            if r["text_hash"] not in distinct_texts:
                distinct_texts[r["text_hash"]] = r["text"]
        keys = list(distinct_texts.keys())
        print(f"Phonemizing {len(keys):,} distinct texts with luroufan-yomi v2.1...")
        results = fe.batch([distinct_texts[k] for k in keys])

        syl_words_by_hash: dict[str, str] = {}
        used_syllables: set[tuple[str, str, int]] = set()
        unreadable = 0
        for k, res in zip(keys, results):
            syms = res.get("symbols") or []
            tones = res.get("tones") or []
            if not syms:
                unreadable += 1
                continue
            try:
                specs = extract_syllables(syms, tones)
            except ValueError:
                unreadable += 1
                continue
            if not specs:
                unreadable += 1
                continue
            syl_words_by_hash[k] = " ".join(sp.mfa_word for sp in specs)
            for sp in specs:
                used_syllables.add((sp.initial, sp.final, sp.tone))
        print(f"Phonemized OK: {len(syl_words_by_hash):,} | unreadable: {unreadable} | unique syls: {len(used_syllables):,}")

        # 3. Build deterministic zero-OOV MFA dictionary
        n_entries = build_zh_l1_mfa_dict(MFA_MODEL, DICT_PATH, syllables=used_syllables)
        print(f"Wrote MFA dictionary: {DICT_PATH} ({n_entries:,} pronunciations)")

        # 4. Populate MFA corpus symlinks + .lab files
        if CORPUS.exists():
            shutil.rmtree(CORPUS)
        CORPUS.mkdir(parents=True, exist_ok=True)
        linked = 0
        missing_wav = 0
        for r in all_rows:
            lab_text = syl_words_by_hash.get(r["text_hash"])
            if not lab_text:
                continue
            wav_src = (BASE / "wavs" / r["speaker"] / f"{r['id']}.wav").resolve()
            if not wav_src.is_file():
                missing_wav += 1
                continue
            spk_dir = CORPUS / r["speaker"]
            spk_dir.mkdir(exist_ok=True)
            os.symlink(wav_src, spk_dir / f"{r['id']}.wav")
            (spk_dir / f"{r['id']}.lab").write_text(lab_text + "\n", encoding="utf-8")
            linked += 1
        print(f"Linked MFA corpus: {linked:,} utterances (missing_wav={missing_wav}) in {time.time()-t0:.1f}s")
    else:
        print("Skipping corpus rebuild; reusing existing data/v3_tw_base/mfa_corpus and mfa_dict.txt")

    # 5. Run MFA align
    if TEXTGRIDS.exists():
        shutil.rmtree(TEXTGRIDS)
    TEXTGRIDS.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PATH"] = f"{(Path('mfa_env/bin')).resolve()}:{env.get('PATH', '')}"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    cmd = [
        str(MFA_BIN.resolve()), "align",
        str(CORPUS.resolve()), str(DICT_PATH.resolve()), str(MFA_MODEL.resolve()), str(TEXTGRIDS.resolve()),
        "--clean", "--no_tokenization", "--use_threading", "-j", "8", "--beam", "50", "--retry_beam", "200",
    ]
    print("Running MFA:", " ".join(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)

    # 6. Parse TextGrids -> alignments.jsonl
    tgs = sorted(TEXTGRIDS.rglob("*.TextGrid"))
    print(f"Parsing {len(tgs):,} TextGrids -> {ALIGNMENTS_JSONL}...")
    tmp_aln = ALIGNMENTS_JSONL.with_suffix(".jsonl.tmp")
    with tmp_aln.open("w", encoding="utf-8") as fh:
        for tg in tgs:
            words, phones = parse_textgrid_tiers(tg)
            obj = {
                "id": tg.stem,
                "words": [[round(a, 5), round(b, 5), w] for a, b, w in words],
                "phones": [[round(a, 5), round(b, 5), p] for a, b, p in phones],
            }
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
    tmp_aln.replace(ALIGNMENTS_JSONL)

    # 7. Build full 50-speaker annotations
    print("Building 50-speaker annotations...")
    summary = build_zh_annotations(FEATURES, ALIGNMENTS_JSONL, ANNOTATIONS, cfg, fe, splits=SPLITS)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # 8. Build luroufan_girl-only subset (shares features/ with zero duplication)
    ANNOTATIONS_GIRL.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ANNOTATIONS / "annotations.json", ANNOTATIONS_GIRL / "annotations.json")
    for s in SPLITS:
        rows = [ln for ln in (ANNOTATIONS / f"{s}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        girl_rows = [ln for ln in rows if json.loads(ln)["speaker"] == "luroufan_girl"]
        (ANNOTATIONS_GIRL / f"{s}.jsonl").write_text("\n".join(girl_rows) + ("\n" if girl_rows else ""), encoding="utf-8")
        print(f"  annotations_girl/{s}.jsonl: {len(girl_rows)} clips")
    # Point annotations_girl/features -> ../features symlink so AnnotatedDataset finds feature files
    feat_link = ANNOTATIONS_GIRL / "features"
    if feat_link.is_symlink() or feat_link.exists():
        feat_link.unlink()
    os.symlink(FEATURES.resolve(), feat_link)

    # Also ensure annotations/features -> ../features symlink!
    main_feat_link = ANNOTATIONS / "features"
    if main_feat_link.is_symlink() or main_feat_link.exists():
        main_feat_link.unlink()
    os.symlink(FEATURES.resolve(), main_feat_link)

    print(f"ALL DONE in {(time.time()-t0)/60:.1f} min!")


if __name__ == "__main__":
    main()
