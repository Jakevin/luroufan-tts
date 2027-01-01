#!/usr/bin/env python3
"""Prepare studio-mastered `luroufan-tts v4.3` bilingual dataset (4 voices:
`luroufan_girl`, `luroufan_boy`, `anchor_suqing`, `anchor_linxi`).

Subcommands:
  master-refs    -- Master the reference clips + 2 CV25 samples per voice for Audio Gate #1.
  master-cv25    -- Master ALL luroufan_girl splits & crispest 75% tw_spk_02 train (full val/test),
                    preserving EXACT sample lengths so existing MFA `durations` stay 100% aligned.
  synth-mili-en  -- Generate 200 pure-EN anchor_suqing + 200 pure-EN anchor_linxi self-replay clips
                    from Apache-2.0 mili-tts v0.3.0 F16 trunk (ZERO Mandarin, zero accent bleed!).
  build-dataset  -- Combine mastered CV25 + Qwen3-TTS EN + Mili pure-EN anchors into
                    `data/v4_3_studio/annotations/{train,validation,test}.jsonl`.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_v4_trunk import bilingual_read
from luroufan_tts.acoustic import audio as audio_mod
from luroufan_tts.acoustic.bilingual import ZH_EN_LAYOUT, ZH_EN_SYMBOL_TO_ID, zh_en_identity
from luroufan_tts.acoustic.config import Config
from luroufan_tts.acoustic.data import AnnotatedDataset
from luroufan_tts.acoustic.dequant import load_gguf_as_chibi

ROOT = Path(__file__).resolve().parent.parent
SRC_ANN = ROOT / "data/v4_2_bilingual/annotations_mix"
SRC_FEAT = ROOT / "data/v4_2_bilingual/features"
OUT = ROOT / "data/v4_3_studio"
MILI_F16 = ROOT / "assets_hf/mili-tts-bilingual/mili-tts-zh-en-v0.3.0-trunk-pn1p0-f16.gguf"

SR = 24000
FILTER_GIRL = (
    "highpass=f=75,"
    "equalizer=f=240:t=q:w=0.8:g=5.5,"
    "equalizer=f=2400:t=q:w=1.2:g=-4.0,"
    "lowpass=f=11200,"
    "acompressor=threshold=-20dB:ratio=2.5:attack=10:release=80:makeup=2,"
    "loudnorm=I=-16:TP=-1.5:LRA=7"
)
FILTER_BOY = (
    "highpass=f=65,"
    "equalizer=f=180:t=q:w=0.9:g=2.5,"
    "equalizer=f=2600:t=q:w=1.4:g=-2.0,"
    "lowpass=f=11200,"
    "acompressor=threshold=-20dB:ratio=2.5:attack=10:release=80:makeup=2,"
    "loudnorm=I=-16:TP=-1.5:LRA=7"
)
FILTER_LOUDNORM_ONLY = "loudnorm=I=-16:TP=-1.5:LRA=7"

VOICES = ("luroufan_girl", "luroufan_boy", "anchor_suqing", "anchor_linxi")


def ffmpeg_master(wave: np.ndarray, af: str, target_len: int | None = None, sr: int = SR) -> np.ndarray:
    """Apply an ffmpeg filter chain to 24 kHz mono float32 wave and preserve exact sample length."""
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "in.wav"
        outp = Path(td) / "out.wav"
        sf.write(inp, np.clip(wave.astype(np.float32), -1.0, 1.0), sr, subtype="PCM_16")
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(inp), "-af", af, "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le", str(outp),
        ]
        subprocess.run(cmd, check=True)
        y, rsr = sf.read(outp, dtype="float32")
        assert rsr == sr
    if y.ndim > 1:
        y = y[:, 0]
    if target_len is not None:
        if len(y) > target_len:
            y = y[:target_len]
        elif len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
    # Ensure safe peak headroom <= 0.99 for audio.extract
    pk = float(np.max(np.abs(y))) if len(y) else 0.0
    if pk > 0.99:
        y = y * (0.98 / pk)
    return y.astype(np.float32)


def measure_lufs(wav_path: Path) -> float:
    res = subprocess.run(
        ["ffmpeg", "-i", str(wav_path), "-af", "ebur128", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    for ln in reversed(res.stderr.splitlines()):
        if "I:" in ln and "LUFS" in ln:
            m = re.search(r"I:\s*([-\d.]+)\s*LUFS", ln)
            if m:
                return float(m.group(1))
    return float("nan")


def spectral_report(label: str, wav: np.ndarray, wav_path: Path | None = None, sr: int = SR) -> str:
    spec = np.abs(np.fft.rfft(wav)) ** 2
    f = np.fft.rfftfreq(len(wav), 1.0 / sr)
    tot = float(spec.sum() + 1e-12)
    b0 = 100.0 * spec[f < 500].sum() / tot
    b1 = 100.0 * spec[(f >= 500) & (f < 2000)].sum() / tot
    b2 = 100.0 * spec[(f >= 2000) & (f < 4000)].sum() / tot
    b3 = 100.0 * spec[(f >= 4000) & (f < 8000)].sum() / tot
    rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
    lufs_str = f" lufs={measure_lufs(wav_path):.1f}" if wav_path and wav_path.exists() else ""
    return (
        f"{label:32s} dur={len(wav)/sr:4.2f}s dBFS={20*np.log10(rms):5.1f}{lufs_str}"
        f" <500:{b0:4.1f}% .5-2k:{b1:4.1f}% 2-4k:{b2:4.1f}% 4-8k:{b3:4.1f}% pk={np.max(np.abs(wav)):.3f}"
    )


def make_studio_config() -> Config:
    return Config(
        voices=VOICES,
        sample_rate=24000,
        hop=256,
        n_fft=1024,
        n_mels=80,
        f0_min=50.0,
        f0_max=1100.0,
        edge_lead=0.15,
        edge_trail=0.25,
        edge_threshold_db=40.0,
        channels=192,
        heads=4,
        feedforward=640,
        kernel=7,
        encoder_layers=4,
        prosody_layers=2,
        acoustic_layers=5,
        dropout=0.1,
        predictor_channels=128,
        synth_fft=512,
        synth_hop=128,
        noise_fft=256,
        noise_hop=64,
        cep_causal=80,
        cep_anti=16,
        noise_cep=32,
        harmonic_limit=0.47,
        phase_noise=(1.0, 1.0, 1.0, 1.0),
        phase_noise_start=500.0,
        phase_noise_full=2000.0,
        phase_noise_smooth=2,
        max_tokens=512,
        max_frames=3000,
        mel_mean=-5.0,
        mel_scale=5.0,
        energy_mean=-4.0,
        energy_scale=2.0,
        pitch_reference_hz=200.0,
    )


def load_pt_wave(pt_path: Path) -> np.ndarray:
    pt = torch.load(pt_path, weights_only=True)
    w = pt["wave"]
    if w.dtype == torch.int16 or float(w.abs().max().item()) > 2.0:
        return (w.float().numpy() / 32767.0).astype(np.float32)
    return w.float().numpy().astype(np.float32)


def cmd_master_refs(args: argparse.Namespace) -> None:
    rdir = OUT / "refs"
    sdir = OUT / "samples_gate1"
    rdir.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)

    girl_af = args.girl_af or FILTER_GIRL
    boy_af = args.boy_af or FILTER_BOY

    for spk, out_name, src_ref, af in (
        ("luroufan_girl", "luroufan_girl", ROOT / "data/v4_2_qwen/refs/luroufan_girl_ref.wav", girl_af),
        ("tw_spk_02", "luroufan_boy", ROOT / "data/v4_2_qwen/refs/luroufan_boy_ref.wav", boy_af),
    ):
        w, sr = sf.read(src_ref, dtype="float32")
        assert sr == SR
        m = ffmpeg_master(w, af, target_len=len(w), sr=SR)
        out_ref = rdir / f"{out_name}_mastered_ref.wav"
        sf.write(out_ref, m, SR, subtype="PCM_16")
        print(spectral_report(f"{out_name}_ref BEFORE", w, src_ref))
        print(spectral_report(f"{out_name}_ref AFTER", m, out_ref))

        # 2 sample CV25 clips from train
        cnt = 0
        for ln in (SRC_ANN / "train.jsonl").open(encoding="utf-8"):
            r = json.loads(ln)
            if r["speaker"] == spk and r["source"] == "zh_cv25":
                ow = load_pt_wave(SRC_FEAT / r["path"])
                mw = ffmpeg_master(ow, af, target_len=len(ow), sr=SR)
                bp = sdir / f"{out_name}_sample{cnt}_before.wav"
                ap = sdir / f"{out_name}_sample{cnt}_after.wav"
                sf.write(bp, np.clip(ow, -1.0, 1.0), SR, subtype="PCM_16")
                sf.write(ap, mw, SR, subtype="PCM_16")
                print(spectral_report(f"{out_name}_s{cnt} BEFORE", ow, bp) + f"  [{r['text']}]")
                print(spectral_report(f"{out_name}_s{cnt} AFTER", mw, ap))
                cnt += 1
                if cnt >= 2:
                    break


def cmd_master_cv25(args: argparse.Namespace) -> None:
    cfg = make_studio_config()
    girl_af = args.girl_af or FILTER_GIRL
    boy_af = args.boy_af or FILTER_BOY

    feat_root = OUT / "features"
    wav_root = OUT / "wavs_zh"
    ann_tmp = OUT / "cv25_mastered_rows.jsonl"

    # Compute phone-rate p25 for tw_spk_02 train (drop slowest 25% sluggish clips)
    boy_rates = []
    for ln in (SRC_ANN / "train.jsonl").open(encoding="utf-8"):
        r = json.loads(ln)
        if r["speaker"] == "tw_spk_02" and r["source"] == "zh_cv25":
            dur = sum(r["durations"]) * 256 / SR
            ntoks = len([s for s in r["symbols"] if s not in ("<bos>", "<eos>", "#1", "#2", ",", ".", "?", "!", "—", "…")])
            boy_rates.append(ntoks / max(dur, 0.1))
    boy_p25 = float(np.percentile(boy_rates, 25))
    print(f"tw_spk_02 train phone_rate p25 = {boy_p25:.2f} /s (median={np.median(boy_rates):.2f})", flush=True)

    kept_rows = []
    dropped_slow = 0
    for split in ("train", "validation", "test"):
        (feat_root / split).mkdir(parents=True, exist_ok=True)
        for spk in ("luroufan_girl", "tw_spk_02"):
            (wav_root / spk / split).mkdir(parents=True, exist_ok=True)

        rows = [json.loads(ln) for ln in (SRC_ANN / f"{split}.jsonl").open(encoding="utf-8")]
        sub = [r for r in rows if r["source"] == "zh_cv25" and r["speaker"] in ("luroufan_girl", "tw_spk_02")]
        print(f"Mastering {split}: {len(sub)} CV25 clips...", flush=True)
        for i, r in enumerate(sub):
            spk = r["speaker"]
            if split == "train" and spk == "tw_spk_02":
                dur = sum(r["durations"]) * 256 / SR
                ntoks = len([s for s in r["symbols"] if s not in ("<bos>", "<eos>", "#1", "#2", ",", ".", "?", "!", "—", "…")])
                if (ntoks / max(dur, 0.1)) < boy_p25:
                    dropped_slow += 1
                    continue
            ow = load_pt_wave(SRC_FEAT / r["path"])
            af = girl_af if spk == "luroufan_girl" else boy_af
            mw = ffmpeg_master(ow, af, target_len=len(ow), sr=SR)
            assert len(mw) == len(ow), f"length mismatch {len(mw)} != {len(ow)}"

            out_spk = "luroufan_girl" if spk == "luroufan_girl" else "luroufan_boy"
            wav_p = wav_root / spk / split / f"{r['id']}.wav"
            sf.write(wav_p, mw, SR, subtype="PCM_16")
            feats = audio_mod.extract(mw, cfg, device=args.device)
            assert feats["mel"].shape[0] == r["frames"], f"frames mismatch {feats['mel'].shape[0]} != {r['frames']}"

            rel_pt = f"{split}/zh_m_{out_spk}_{r['id']}.pt"
            torch.save(feats, feat_root / rel_pt)
            nr = dict(r)
            nr["speaker"] = out_spk
            nr["path"] = rel_pt
            nr["acoustic"] = cfg.acoustic_fingerprint
            nr["source"] = "zh_tw_girl" if out_spk == "luroufan_girl" else "zh_tw_boy"
            nr["lang"] = "zh"
            kept_rows.append(nr)
            if (i + 1) % 250 == 0 or (i + 1) == len(sub):
                print(f"  [{split}] {i+1}/{len(sub)} done", flush=True)

    with ann_tmp.open("w", encoding="utf-8") as fh:
        for r in kept_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(kept_rows)} mastered CV25 rows (dropped {dropped_slow} slow tw_spk_02 train clips).", flush=True)
    print("Counts:", Counter((r["split"], r["speaker"]) for r in kept_rows))


def _load_clean_english_prompts(limit: int) -> list[str]:
    """Gather diverse pure-English sentences from LibriTTS-R train + v4_2 prompts (zero overlap with eval)."""
    eval_texts = set()
    for p in (ROOT / "scripts/eval_v4_trunk.py",):
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            for m in re.findall(r'"([A-Za-z][^"]{15,})"', txt):
                eval_texts.add(re.sub(r"\s+", " ", m.lower()).strip())

    cands: list[str] = []
    seen = set()
    # First mix modern conversational prompts (indices from v4_2 prompts_en_600.json)
    p600 = ROOT / "data/v4_2_qwen/prompts_en_600.json"
    if p600.exists():
        for t in json.loads(p600.read_text(encoding="utf-8")):
            k = re.sub(r"\s+", " ", t.lower()).strip()
            if k not in seen and k not in eval_texts and 25 <= len(t) <= 130:
                seen.add(k)
                cands.append(t)
    # Also draw LibriTTS-R EN texts for prosody diversity (questions, narratives)
    for ln in (SRC_ANN / "train.jsonl").open(encoding="utf-8"):
        r = json.loads(ln)
        if r.get("source") == "en_libritts":
            t = r["text"].strip()
            k = re.sub(r"\s+", " ", t.lower()).strip()
            if k not in seen and k not in eval_texts and 25 <= len(t) <= 120:
                seen.add(k)
                cands.append(t)
                if len(cands) >= limit * 3:
                    break
    rng = random.Random(202743)
    rng.shuffle(cands)
    return cands[:limit]


@torch.no_grad()
def cmd_synth_mili_en(args: argparse.Namespace) -> None:
    cfg = make_studio_config()
    model, _keys = load_gguf_as_chibi(MILI_F16, device=args.device)
    model.eval()

    prompts = _load_clean_english_prompts(args.per_voice)
    fes = bilingual_read(prompts)
    feat_root = OUT / "features"
    wav_root = OUT / "wavs_mili_anchor"
    ann_tmp = OUT / "mili_anchor_rows.jsonl"
    for sp in ("train", "validation"):
        (feat_root / sp).mkdir(parents=True, exist_ok=True)
    wav_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for vid, vname in ((0, "anchor_suqing"), (1, "anchor_linxi")):
        for i, (txt, fe) in enumerate(zip(prompts, fes)):
            syms = fe["symbols"]
            tones = fe["tones"]
            if len(syms) > 220 or len(syms) < 6:
                continue
            if any(s not in ZH_EN_SYMBOL_TO_ID for s in syms):
                continue
            tok_ids = [ZH_EN_SYMBOL_TO_ID[s] for s in syms]
            ids = torch.tensor([tok_ids], dtype=torch.long, device=args.device)
            st = torch.tensor([tones], dtype=torch.long, device=args.device)
            lens = torch.tensor([len(syms)], dtype=torch.long, device=args.device)
            v = torch.tensor([vid], dtype=torch.long, device=args.device)
            spd = 0.94  # crisp modern English pace matching Mili EN calibration
            h, m = model.encode(ids, st, lens, v)
            durs = model.predict_durations(h, m, ids, speed=spd)
            d_list = [int(x) for x in durs[0].tolist()]
            frames_n = sum(d_list)
            if frames_n < 40 or frames_n > 1100:
                continue
            frames, fm, fl = model.expand(h, durs, m, v)
            ph, pr = model.predict_prosody(frames, fm)
            pr_adj = pr.float().clone()
            is_vowel = model.vowel_tokens[ids]
            owner = torch.repeat_interleave(torch.arange(len(syms), device=args.device), durs[0])
            pr_adj[0, is_vowel[0, owner], 1] = pr_adj[0, is_vowel[0, owner], 1].clamp_min(2.0)
            cond = model.hard_prosody(pr_adj).to(ph.dtype)
            ac = model.decode(ph, cond, fm)
            f0 = model.frequency(cond[..., 0])
            torch.manual_seed(42 + i)
            wave = model.vocoder(ac, f0, fl, harmonic_phase=None)  # clean deterministic target wave
            ow = wave[0, : frames_n * cfg.hop].float().cpu().numpy()
            if not np.isfinite(ow).all() or np.max(np.abs(ow)) < 1e-3:
                continue
            mw = ffmpeg_master(ow, FILTER_LOUDNORM_ONLY, target_len=len(ow), sr=SR)
            wav_p = wav_root / f"{vname}_{i:04d}.wav"
            sf.write(wav_p, mw, SR, subtype="PCM_16")
            feats = audio_mod.extract(mw, cfg, device=args.device)
            if feats["mel"].shape[0] != frames_n:
                continue
            split = "validation" if (i % 10 == 0 and len([r for r in rows if r["speaker"] == vname and r["split"] == "validation"]) < 16) else "train"
            rid = f"{vname}_en_{i:04d}"
            rel_pt = f"{split}/en_mili_{rid}.pt"
            torch.save(feats, feat_root / rel_pt)
            rows.append({
                "id": rid,
                "split": split,
                "speaker": vname,
                "text": txt,
                "text_hash": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
                "path": rel_pt,
                "frames": frames_n,
                "symbols": syms,
                "tokens": tok_ids,
                "stress": tones,
                "durations": d_list,
                "acoustic": cfg.acoustic_fingerprint,
                "input": zh_en_identity(),
                "lang": "en",
                "source": "en_mili_anchor",
                "provenance": {"origin": "mili_tts_v0_3_0_f16_pure_en", "source_license": "Apache-2.0"},
            })
        print(f"Synthesized {vname}: {len([r for r in rows if r['speaker']==vname])} pure-EN clips", flush=True)

    with ann_tmp.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} pure-EN Mili anchor rows to {ann_tmp}", flush=True)


def cmd_build_dataset(args: argparse.Namespace) -> None:
    cfg = make_studio_config()
    ann_dir = OUT / "annotations"
    feat_root = OUT / "features"
    ann_dir.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "validation", "test"):
        (feat_root / sp).mkdir(parents=True, exist_ok=True)

    ident = {
        "name": "luroufan-tts-v4_3-studio-bilingual",
        "version": "4.3.0",
        "license": "Apache-2.0",
        "data": [
            {"name": "Common Voice 25 zh-TW (Taiwan accent, studio-mastered)", "license": "CC0-1.0"},
            {"name": "Qwen3-TTS-12Hz-1.7B-Base same-speaker EN (luroufan_girl + luroufan_boy, #1 word boundaries)", "license": "Apache-2.0"},
            {"name": "mili-tts v0.3.0 bilingual F16 trunk & pure-EN self-replay anchors (anchor_suqing + anchor_linxi)", "license": "Apache-2.0"},
        ],
        "input": zh_en_identity(),
    }
    (OUT / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
    (OUT / "identity.json").write_text(json.dumps(ident, indent=2) + "\n", encoding="utf-8")

    ann_fp = hashlib.sha256(json.dumps({"v": "4.3.0", "layout": ZH_EN_LAYOUT}).encode("utf-8")).hexdigest()
    (ann_dir / "annotations.json").write_text(
        json.dumps({"complete": True, "fingerprint": ann_fp, "input": zh_en_identity()}, indent=2) + "\n",
        encoding="utf-8",
    )

    by_split: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}

    def add_row(r: dict) -> None:
        sp = r["split"]
        if sp not in by_split:
            return
        nr = dict(r)
        nr["input"] = zh_en_identity()
        nr["annotation"] = ann_fp
        nr["acoustic"] = cfg.acoustic_fingerprint
        # Validate duration invariant strictly
        pids = set(range(13, 111)) | {4}
        if len(nr["tokens"]) != len(nr["durations"]) or len(nr["tokens"]) != len(nr["stress"]):
            return
        if sum(nr["durations"]) != nr["frames"] or min(nr["durations"]) < 0:
            return
        if any(d < 1 for t, d in zip(nr["tokens"], nr["durations"]) if t in pids):
            return
        by_split[sp].append(nr)

    # 1. Mastered CV25 Taiwan Mandarin
    for ln in (OUT / "cv25_mastered_rows.jsonl").open(encoding="utf-8"):
        add_row(json.loads(ln))

    # 2. Studio-warm Qwen3-TTS EN alignments (exact `#1` word boundaries via `rebuild_v4_2_dataset`)
    qwen_feat_dir = OUT / "qwen_en/features"
    qwen_align = args.qwen_alignments
    if qwen_align and qwen_align.exists() and (qwen_feat_dir / "train.jsonl").exists():
        from rebuild_v4_2_dataset import process_en_source
        split_dst_dirs = {sp: feat_root / sp for sp in ("train", "validation", "test")}
        q_rows, q_stats = process_en_source(
            "en_qwen_studio",
            qwen_feat_dir,
            qwen_align,
            cfg,
            zh_en_identity(),
            ann_fp,
            split_dst_dirs,
        )
        print("Qwen EN studio stats:", q_stats, flush=True)
        for sp, rlist in q_rows.items():
            for r in rlist:
                spk_raw = r["speaker"]
                out_spk = "luroufan_girl" if spk_raw == "luroufan_girl" else "luroufan_boy"
                r["speaker"] = out_spk
                r["source"] = "en_qwen_girl" if out_spk == "luroufan_girl" else "en_qwen_boy"
                by_split[sp].append(r)

    # 3. Pure-EN Mili anchor self-replay
    mili_tmp = OUT / "mili_anchor_rows.jsonl"
    if mili_tmp.exists():
        for ln in mili_tmp.open(encoding="utf-8"):
            add_row(json.loads(ln))

    rng = random.Random(202743)
    for sp, rows in by_split.items():
        rng.shuffle(rows)
        out_p = ann_dir / f"{sp}.jsonl"
        with out_p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{sp:10s}: {len(rows):5d}  {dict(Counter(r['source'] for r in rows))}")
        # Verify AnnotatedDataset loads cleanly
        ds = AnnotatedDataset(out_p, cfg, cache_max_items=64)
        sample = ds[0]
        assert sample["mel"].shape[0] == sample["durations"].sum().item()
    print("Dataset validation PASSED via AnnotatedDataset!")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    mr = sub.add_parser("master-refs")
    mr.add_argument("--girl-af", default=None)
    mr.add_argument("--boy-af", default=None)

    mc = sub.add_parser("master-cv25")
    mc.add_argument("--girl-af", default=None)
    mc.add_argument("--boy-af", default=None)
    mc.add_argument("--device", default="cpu")

    sm = sub.add_parser("synth-mili-en")
    sm.add_argument("--per-voice", type=int, default=200)
    sm.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")

    bd = sub.add_parser("build-dataset")
    bd.add_argument("--qwen-alignments", type=Path, default=OUT / "qwen_en/en_qwen_alignments.jsonl")

    args = p.parse_args()
    if args.cmd == "master-refs":
        cmd_master_refs(args)
    elif args.cmd == "master-cv25":
        cmd_master_cv25(args)
    elif args.cmd == "synth-mili-en":
        cmd_synth_mili_en(args)
    else:
        cmd_build_dataset(args)


if __name__ == "__main__":
    main()
