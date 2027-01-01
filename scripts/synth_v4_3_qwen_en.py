#!/usr/bin/env python3
"""Studio-warm Qwen3-TTS-12Hz-1.7B-Base same-speaker EN cloning for `luroufan-tts v4.3`.

Uses mastered Taiwan CV25 reference clips (`data/v4_3_studio/refs/*_mastered_ref.wav`) in `xvec` mode,
masters generated EN clips to `-16 LUFS` (preserving natural studio body), runs Whisper `turbo` QC
(`WER <= 6%`), extracts `torchfcpe` 24 kHz features, and MFA-aligns via `english_us_arpa.zip`.

Subcommands:
  smoke    -- Run inside `.venv_qwen_tts/bin/python` (3 EN prompts per voice + `-16 LUFS` master)
  synth    -- Run inside `.venv_qwen_tts/bin/python` (all 600 prompts x 2 voices)
  qc-mfa   -- Run inside `.venv/bin/python` (hygiene + `-16 LUFS` + Whisper WER<=6% + features + MFA)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
STUDIO = ROOT / "data/v4_3_studio"
BASE = STUDIO / "qwen_en"
REFS_DIR = STUDIO / "refs"
PROMPTS_JSON = ROOT / "data/v4_2_qwen/prompts_en_600.json"
RAW_WAV_DIR = BASE / "wavs_raw"
CLEAN_WAV_DIR = BASE / "wavs"
SMOKE_DIR = BASE / "smoke"
QC_JSONL = BASE / "qc_passed.jsonl"
FEAT_DIR = BASE / "features"
MFA_CORPUS = BASE / "mfa_corpus"
MFA_DICT = BASE / "mfa_dict.txt"
MFA_TEXTGRIDS = BASE / "mfa_textgrids"
ALIGN_JSONL = BASE / "en_qwen_alignments.jsonl"
MFA_BIN = ROOT / "mfa_env/bin/mfa"
MFA_MODEL = ROOT / "mfa_models/english_us_arpa.zip"

SR = 24000
FILTER_EN_MASTER = "highpass=f=60,lowpass=f=11200,loudnorm=I=-16:TP=-1.5:LRA=7"


def ffmpeg_master(wave: np.ndarray, af: str = FILTER_EN_MASTER, sr: int = SR) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "in.wav"
        outp = Path(td) / "out.wav"
        sf.write(inp, np.clip(wave.astype(np.float32), -1.0, 1.0), sr, subtype="PCM_16")
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(inp), "-af", af, "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le", str(outp)],
            check=True,
        )
        y, rsr = sf.read(outp, dtype="float32")
        assert rsr == sr
    if y.ndim > 1:
        y = y[:, 0]
    pk = float(np.max(np.abs(y))) if len(y) else 0.0
    if pk > 0.98:
        y = y * (0.96 / pk)
    return y.astype(np.float32)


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


def spectral_line(label: str, w: np.ndarray, sr: int = SR) -> str:
    spec = np.abs(np.fft.rfft(w)) ** 2
    f = np.fft.rfftfreq(len(w), 1.0 / sr)
    tot = float(spec.sum() + 1e-12)
    b0 = 100.0 * spec[f < 500].sum() / tot
    b1 = 100.0 * spec[(f >= 500) & (f < 2000)].sum() / tot
    b2 = 100.0 * spec[(f >= 2000) & (f < 4000)].sum() / tot
    b3 = 100.0 * spec[(f >= 4000) & (f < 8000)].sum() / tot
    rms = float(np.sqrt(np.mean(w ** 2) + 1e-12))
    return f"{label:28s} dur={len(w)/sr:4.2f}s dBFS={20*np.log10(rms):5.1f} <500:{b0:4.1f}% .5-2k:{b1:4.1f}% 2-4k:{b2:4.1f}% 4-8k:{b3:4.1f}%"


def cmd_smoke(args: argparse.Namespace) -> None:
    from mlx_audio.tts.utils import load_model

    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    smoke_prompts = [
        "Good morning, welcome to the live demo of our browser speech synthesizer.",
        "Just so you know, your laptop lets you preview changes live before shipping.",
        "Please check the Wi-Fi connection before joining the afternoon meeting.",
    ]
    print(f"Loading {args.model} (xvec mode)...", flush=True)
    model = load_model(args.model)
    sr = int(model.sample_rate)
    for spk, ref_name in (("luroufan_girl", "luroufan_girl_mastered_ref.wav"), ("luroufan_boy", "luroufan_boy_mastered_ref.wav")):
        ref_wav = str(REFS_DIR / ref_name)
        for i, txt in enumerate(smoke_prompts):
            res = list(
                model.generate(
                    text=txt,
                    lang_code="english",
                    ref_audio=ref_wav,
                    ref_text=None,
                    temperature=args.temperature,
                    max_tokens=300,
                )
            )
            audio = np.concatenate([np.array(r.audio, dtype=np.float32).reshape(-1) for r in res])
            if sr != SR:
                import scipy.signal
                from math import gcd
                g = gcd(SR, sr)
                audio = scipy.signal.resample_poly(audio, SR // g, sr // g).astype(np.float32)
            m = ffmpeg_master(audio, FILTER_EN_MASTER, SR)
            outp = SMOKE_DIR / f"{spk}_smoke_{i}.wav"
            sf.write(outp, m, SR, subtype="PCM_16")
            print(spectral_line(outp.stem, m))


def cmd_synth(args: argparse.Namespace) -> None:
    from mlx_audio.tts.utils import load_model

    prompts: list[str] = json.loads(PROMPTS_JSON.read_text(encoding="utf-8"))
    if args.limit > 0:
        prompts = prompts[: args.limit]
    speakers = [s.strip() for s in args.speakers.split(",") if s.strip()]

    t0 = time.monotonic()
    print(f"Loading {args.model} (xvec, temp={args.temperature})...", flush=True)
    model = load_model(args.model)
    sr = int(model.sample_rate)
    print(f"Loaded in {time.monotonic() - t0:.1f}s (sr={sr})", flush=True)

    for spk in speakers:
        sdir = RAW_WAV_DIR / spk
        sdir.mkdir(parents=True, exist_ok=True)
        ref_wav = str(REFS_DIR / f"{spk}_mastered_ref.wav")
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
                    ref_audio=ref_wav,
                    ref_text=None,
                    temperature=args.temperature,
                    max_tokens=300,
                )
            )
            audio = np.concatenate([np.array(r.audio, dtype=np.float32).reshape(-1) for r in res])
            if sr != SR:
                import scipy.signal
                from math import gcd
                g = gcd(SR, sr)
                audio = scipy.signal.resample_poly(audio, SR // g, sr // g).astype(np.float32)
            sf.write(out_wav, np.clip(audio, -1.0, 1.0), SR, subtype="PCM_16")
            meta_p.write_text(
                json.dumps({"id": f"{spk}_qwen_{i:04d}", "speaker": spk, "text": txt, "dur": round(len(audio) / SR, 3)}, ensure_ascii=False),
                encoding="utf-8",
            )
            done += 1
            if done % 25 == 0 or (done + skipped) == len(prompts):
                dt = time.monotonic() - ts
                print(f"[{spk}] {done + skipped}/{len(prompts)} (new={done}, skip={skipped}) {dt:.1f}s ({done/max(dt,1e-6):.2f} clips/s)", flush=True)


def _trim_silence(wav: np.ndarray, sr: int = SR) -> np.ndarray:
    hop = 256
    hops = len(wav) // hop
    if hops < 2:
        return wav
    rms = np.sqrt(np.mean(wav[: hops * hop].reshape(hops, hop) ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)
    loud = np.nonzero(db > db.max() - 40.0)[0]
    if loud.size == 0:
        return wav
    s = max(0, int(loud[0]) * hop - int(0.12 * sr))
    e = min(len(wav), (int(loud[-1]) + 1) * hop + int(0.20 * sr))
    return wav[s:e]


def cmd_qc_mfa(args: argparse.Namespace) -> None:
    import os
    import shutil
    sys.path.insert(0, str(ROOT / "scripts"))
    from prepare_v4_en_libritts import (
        EnFrontendClient,
        _extract_one,
        _init_worker,
        build_en_l1_mfa_dict,
        extract_en_words,
        parse_textgrid_tiers,
    )
    from luroufan_tts.acoustic.config import Config
    from luroufan_tts.acoustic.prepare_features import atomic_json, read_jsonl
    import whisper

    CLEAN_WAV_DIR.mkdir(parents=True, exist_ok=True)
    FEAT_DIR.mkdir(parents=True, exist_ok=True)

    if not args.skip_qc:
        w_model = whisper.load_model("turbo", device="cpu")
        kept: list[dict] = []
        stats: dict[str, dict[str, int]] = {"luroufan_girl": defaultdict(int), "luroufan_boy": defaultdict(int)}
        for spk in ("luroufan_girl", "luroufan_boy"):
            sdir = RAW_WAV_DIR / spk
            out_dir = CLEAN_WAV_DIR / spk
            out_dir.mkdir(parents=True, exist_ok=True)
            files = sorted(sdir.glob("qwen_en_*.wav"))
            for idx, wf in enumerate(files, 1):
                mp = wf.with_suffix(".json")
                if not mp.is_file():
                    continue
                meta = json.loads(mp.read_text(encoding="utf-8"))
                txt = meta["text"]
                audio, sr = sf.read(wf, dtype="float32")
                if sr != SR or not np.isfinite(audio).all():
                    stats[spk]["bad_audio"] += 1
                    continue
                audio = _trim_silence(audio, SR)
                dur = len(audio) / SR
                if dur < 1.2 or dur > 11.0:
                    stats[spk]["dur_reject"] += 1
                    continue
                mastered = ffmpeg_master(audio, FILTER_EN_MASTER, SR)
                out_wav = out_dir / f"{meta['id']}.wav"
                sf.write(out_wav, mastered, SR, subtype="PCM_16")
                tr = w_model.transcribe(str(out_wav), language="en", temperature=0.0, fp16=False, condition_on_previous_text=False)
                hyp = tr["text"].strip()
                rw, hw = normalize_en(txt).split(), normalize_en(hyp).split()
                wer = lev(rw, hw) / max(1, len(rw))
                if wer > args.max_wer:
                    stats[spk]["wer_reject"] += 1
                    out_wav.unlink(missing_ok=True)
                    continue
                stats[spk]["kept"] += 1
                kept.append({
                    "id": meta["id"],
                    "voice_id": spk,
                    "speaker": spk,
                    "text": txt,
                    "text_hash": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
                    "audio": str(out_wav.resolve()),
                    "dur": round(dur, 3),
                    "wer": round(wer, 4),
                    "hyp": hyp,
                })
                if idx % 100 == 0 or idx == len(files):
                    print(f"[QC {spk}] {idx}/{len(files)} kept={stats[spk]['kept']} wer_rej={stats[spk]['wer_reject']} dur_rej={stats[spk]['dur_reject']}", flush=True)

        # Split 92/5/3 by unique text_hash so same sentence stays in same split across girl & boy
        hashes = sorted({r["text_hash"] for r in kept})
        rng = random.Random(202743)
        rng.shuffle(hashes)
        n_val = max(15, int(round(0.05 * len(hashes))))
        n_test = max(10, int(round(0.03 * len(hashes))))
        val_set = set(hashes[:n_val])
        test_set = set(hashes[n_val : n_val + n_test])
        for r in kept:
            r["split"] = "validation" if r["text_hash"] in val_set else ("test" if r["text_hash"] in test_set else "train")
        QC_JSONL.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in kept) + "\n", encoding="utf-8")
        print("QC Summary:", json.dumps({k: dict(v) for k, v in stats.items()}), flush=True)

    # Feature extraction (using exact v4_3 studio config)
    kept_rows = [json.loads(ln) for ln in QC_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cfg_src = STUDIO / "config.json" if (STUDIO / "config.json").exists() else ROOT / "data/v4_2_bilingual/config.json"
    base_cfg = Config.from_dict(json.loads(cfg_src.read_text(encoding="utf-8")))
    for split in ("train", "validation", "test"):
        srows = [r for r in kept_rows if r["split"] == split]
        (FEAT_DIR / split).mkdir(parents=True, exist_ok=True)
        manifest_like = [
            {
                "id": r["id"],
                "voice_id": r["speaker"],
                "split": split,
                "text": r["text"],
                "text_hash": r["text_hash"],
                "audio": r["audio"],
                "source_license": "Apache-2.0",
                "origin": "qwen3_tts_1.7b_base_xvec_studio",
            }
            for r in srows
        ]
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

    # MFA align (english_us_arpa) — identical to synth_v4_2_qwen_en.py
    print("=== MFA align (english_us_arpa) ===", flush=True)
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
    sm = sub.add_parser("smoke")
    sm.add_argument("--model", default="mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16")
    sm.add_argument("--temperature", type=float, default=0.7)

    sy = sub.add_parser("synth")
    sy.add_argument("--model", default="mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16")
    sy.add_argument("--speakers", default="luroufan_girl,luroufan_boy")
    sy.add_argument("--limit", type=int, default=0)
    sy.add_argument("--temperature", type=float, default=0.7)

    qm = sub.add_parser("qc-mfa")
    qm.add_argument("--max-wer", type=float, default=0.06)
    qm.add_argument("--skip-qc", action="store_true")

    args = p.parse_args()
    if args.cmd == "smoke":
        cmd_smoke(args)
    elif args.cmd == "synth":
        cmd_synth(args)
    else:
        cmd_qc_mfa(args)


if __name__ == "__main__":
    main()
