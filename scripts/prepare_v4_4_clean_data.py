#!/usr/bin/env python3
"""Build zero-buzz studio bilingual dataset `data/v4_4_clean/` (ZERO Qwen3-TTS-12Hz audio, ZERO Mainland Mandarin).

8 voices (`phase_noise=[1.0]*8`):
  0: luroufan_girl  -- studio-mastered CV25 TW girl + real LibriTTS-R en_spk_23 (226.6 Hz, hf_flat=0.204)
                       + 200 non-overlapping modern tech/conv EN synthesized from Mili suqing WITH phase_noise=1.0
  1: luroufan_boy   -- studio-mastered CV25 TW boy  + real LibriTTS-R en_spk_45 (105.4 Hz) + en_spk_28 (117.5 Hz)
  2: anchor_suqing  -- 200 pure-EN Mili suqing anchors WITH phase_noise=1.0
  3: anchor_linxi   -- 200 pure-EN Mili linxi anchors WITH phase_noise=1.0
  4: en_spk_18      -- real LibriTTS-R female (238.2 Hz)
  5: en_spk_06      -- real LibriTTS-R female (211.7 Hz)
  6: en_spk_31      -- real LibriTTS-R male (122.4 Hz)
  7: en_spk_47      -- real LibriTTS-R male (121.7 Hz)
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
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
from luroufan_tts.acoustic.config import Config, check_identity, source as cfg_source
from luroufan_tts.acoustic.data import AnnotatedDataset
from luroufan_tts.acoustic.dequant import load_gguf_as_chibi
from luroufan_tts.acoustic.infer import harmonic_phase

ROOT = Path(__file__).resolve().parent.parent
V43_ANN = ROOT / "data/v4_3_studio/annotations"
V43_FEAT = ROOT / "data/v4_3_studio/features"
V42_ANN = ROOT / "data/v4_2_bilingual/annotations_mix"
V42_FEAT = ROOT / "data/v4_2_bilingual/features"
MILI_F16 = ROOT / "assets_hf/mili-tts-bilingual/mili-tts-zh-en-v0.3.0-trunk-pn1p0-f16.gguf"
OUT = ROOT / "data/v4_4_clean"

SR = 24000
FILTER_LOUDNORM = "loudnorm=I=-16:TP=-1.5:LRA=7"
VOICES = (
    "luroufan_girl",
    "luroufan_boy",
    "anchor_suqing",
    "anchor_linxi",
    "en_spk_18",
    "en_spk_06",
    "en_spk_31",
    "en_spk_47",
)
LIBRI_TO_VOICE = {
    "en_spk_23": ("luroufan_girl", "en_girl_clean"),
    "en_spk_45": ("luroufan_boy", "en_boy_clean"),
    "en_spk_28": ("luroufan_boy", "en_boy_clean"),
    "en_spk_18": ("en_spk_18", "en_libri_aux"),
    "en_spk_06": ("en_spk_06", "en_libri_aux"),
    "en_spk_31": ("en_spk_31", "en_libri_aux"),
    "en_spk_47": ("en_spk_47", "en_libri_aux"),
}


def make_config() -> Config:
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
        phase_noise=(1.0,) * len(VOICES),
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


def ensure_hardlink(src: Path, dst: Path) -> None:
    src_r = src.resolve()
    if dst.exists() or dst.is_symlink():
        if not dst.is_symlink() and os.path.samefile(src_r, dst):
            return
        dst.unlink()
    os.link(src_r, dst)


def load_pt_wave(pt_path: Path) -> np.ndarray:
    pt = torch.load(pt_path, weights_only=True)
    w = pt["wave"]
    if w.dtype == torch.int16 or float(w.abs().max().item()) > 2.0:
        return (w.float().numpy() / 32767.0).astype(np.float32)
    return w.float().numpy().astype(np.float32)


def ffmpeg_loudnorm_exact(wave: np.ndarray, target_len: int, sr: int = SR) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "in.wav"
        outp = Path(td) / "out.wav"
        sf.write(inp, np.clip(wave.astype(np.float32), -1.0, 1.0), sr, subtype="PCM_16")
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(inp), "-af", FILTER_LOUDNORM, "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le", str(outp)],
            check=True,
        )
        y, rsr = sf.read(outp, dtype="float32")
        assert rsr == sr
    if y.ndim > 1:
        y = y[:, 0]
    if len(y) > target_len:
        y = y[:target_len]
    elif len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    pk = float(np.max(np.abs(y))) if len(y) else 0.0
    if pk > 0.99:
        y = y * (0.98 / pk)
    return y.astype(np.float32)


def load_disjoint_en_prompts(n_total: int) -> list[str]:
    eval_texts = set()
    ep = ROOT / "scripts/eval_v4_trunk.py"
    if ep.exists():
        for m in re.findall(r'"([A-Za-z][^"]{15,})"', ep.read_text(encoding="utf-8")):
            eval_texts.add(re.sub(r"\s+", " ", m.lower()).strip())

    # Prioritize modern conversational & tech prompts from prompts_en_600.json (zero eval overlap!)
    seen = set()
    modern: list[str] = []
    p600 = ROOT / "data/v4_2_qwen/prompts_en_600.json"
    for t in json.loads(p600.read_text(encoding="utf-8")):
        k = re.sub(r"\s+", " ", t.lower()).strip()
        if k not in seen and k not in eval_texts and 20 <= len(t) <= 135:
            seen.add(k)
            modern.append(t)

    # Supplement with LibriTTS-R sentences if more needed
    extra: list[str] = []
    for ln in (V42_ANN / "train.jsonl").open(encoding="utf-8"):
        r = json.loads(ln)
        if r.get("source") == "en_libritts":
            t = r["text"].strip()
            k = re.sub(r"\s+", " ", t.lower()).strip()
            if k not in seen and k not in eval_texts and 25 <= len(t) <= 120:
                seen.add(k)
                extra.append(t)
                if len(modern) + len(extra) >= n_total + 100:
                    break
    rng = random.Random(202744)
    rng.shuffle(modern)
    rng.shuffle(extra)
    out = (modern + extra)[:n_total]
    assert len(out) == n_total, f"Only found {len(out)} prompts, wanted {n_total}"
    return out


@torch.no_grad()
def synth_mili_pn1_batch(
    model,
    cfg: Config,
    prompts: list[str],
    mili_vid: int,
    dst_speaker: str,
    dst_source: str,
    feat_root: Path,
    wav_dir: Path,
    ann_fp: str,
    device: str,
    seed_base: int,
    n_val: int = 16,
) -> list[dict]:
    fes = bilingual_read(prompts)
    rows = []
    for i, (txt, fe) in enumerate(zip(prompts, fes)):
        syms = fe["symbols"]
        tones = fe["tones"]
        if len(syms) > 220 or len(syms) < 6 or any(s not in ZH_EN_SYMBOL_TO_ID for s in syms):
            continue
        tok_ids = [ZH_EN_SYMBOL_TO_ID[s] for s in syms]
        ids = torch.tensor([tok_ids], dtype=torch.long, device=device)
        st = torch.tensor([tones], dtype=torch.long, device=device)
        lens = torch.tensor([len(syms)], dtype=torch.long, device=device)
        v = torch.tensor([mili_vid], dtype=torch.long, device=device)
        spd = 0.94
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
        owner = torch.repeat_interleave(torch.arange(len(syms), device=device), durs[0])
        pr_adj[0, is_vowel[0, owner], 1] = pr_adj[0, is_vowel[0, owner], 1].clamp_min(2.0)
        cond = model.hard_prosody(pr_adj).to(ph.dtype)
        ac = model.decode(ph, cond, fm)
        f0 = model.frequency(cond[..., 0])
        # CRITICAL FIX vs v4.3: synthesize WITH phase_noise=1.0 (NOT harmonic_phase=None!)
        hp = harmonic_phase(model.config, v, fl.cpu(), ac.shape[1], seed_base + i, (1.0, 1.0))
        torch.manual_seed(seed_base + i)
        wave = model.vocoder(ac, f0, fl, harmonic_phase=hp)
        ow = wave[0, : frames_n * cfg.hop].float().cpu().numpy()
        if not np.isfinite(ow).all() or np.max(np.abs(ow)) < 1e-3:
            continue
        mw = ffmpeg_loudnorm_exact(ow, target_len=frames_n * cfg.hop, sr=SR)
        feats = audio_mod.extract(mw, cfg, device="cpu")
        if feats["mel"].shape[0] != frames_n:
            continue
        n_cur_val = sum(1 for r in rows if r["split"] == "validation")
        split = "validation" if (i % 10 == 0 and n_cur_val < n_val) else "train"
        rid = f"mili_pn1_{dst_speaker}_{i:04d}"
        sf.write(wav_dir / f"{rid}.wav", mw, SR, subtype="PCM_16")
        rel_pt = f"{split}/{rid}.pt"
        torch.save(feats, feat_root / rel_pt)
        rows.append({
            "id": rid,
            "split": split,
            "speaker": dst_speaker,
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
            "annotation": ann_fp,
            "lang": "en",
            "source": dst_source,
            "provenance": {"origin": "mili_tts_v0_3_0_f16_pure_en_pn1p0", "source_license": "Apache-2.0"},
        })
    print(f"Synthesized {dst_speaker} ({dst_source}): {len(rows)} pure-EN pn=1.0 clips", flush=True)
    return rows


def main() -> None:
    cfg = make_config()
    feat_root = OUT / "features"
    ann_dir = OUT / "annotations"
    wav_mili = OUT / "wavs_mili_pn1"
    for sp in ("train", "validation", "test"):
        (feat_root / sp).mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    wav_mili.mkdir(parents=True, exist_ok=True)

    ident = {
        "name": "luroufan-tts-v4_4-zero-buzz-bilingual",
        "version": "4.4.0",
        "license": "Apache-2.0",
        "data": [
            {"name": "Common Voice 25 zh-TW (Taiwan accent, studio-mastered)", "license": "CC0-1.0"},
            {"name": "LibriTTS-R train-clean-100 (7 real studio 24kHz speakers, -16 LUFS)", "license": "CC-BY-4.0"},
            {"name": "mili-tts v0.3.0 bilingual F16 trunk & pure-EN pn=1.0 anchors", "license": "Apache-2.0"},
        ],
        "input": zh_en_identity(),
    }
    check_identity({**ident, "source": cfg_source()})
    (OUT / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
    (OUT / "identity.json").write_text(json.dumps(ident, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    ann_fp = hashlib.sha256(json.dumps({"v": "4.4.0", "layout": ZH_EN_LAYOUT}).encode("utf-8")).hexdigest()
    (ann_dir / "annotations.json").write_text(
        json.dumps({"complete": True, "fingerprint": ann_fp, "input": zh_en_identity()}, indent=2) + "\n",
        encoding="utf-8",
    )

    by_split: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}

    # 1. Hardlink studio-mastered CV25 Taiwan Mandarin from v4.3 (0 re-extraction)
    for sp in ("train", "validation", "test"):
        for ln in (V43_ANN / f"{sp}.jsonl").open(encoding="utf-8"):
            r = json.loads(ln)
            if r.get("source") in ("zh_tw_girl", "zh_tw_boy"):
                src_pt = V43_FEAT / r["path"]
                dst_pt = feat_root / r["path"]
                ensure_hardlink(src_pt, dst_pt)
                nr = dict(r)
                nr["annotation"] = ann_fp
                nr["acoustic"] = cfg.acoustic_fingerprint
                nr["input"] = zh_en_identity()
                by_split[sp].append(nr)
    print("Hardlinked CV25 TW rows:", {sp: len(v) for sp, v in by_split.items()}, flush=True)

    # 2. Pure-EN Mili v0.3.0 pn=1.0 modern conversational/tech clips (disjoint 200+200+200)
    # ZERO Mandarin! ZERO Qwen3-TTS!
    prompts_600 = load_disjoint_en_prompts(600)
    device = "cpu"
    print(f"Loading Mili F16 trunk on {device} for 600 pure-EN pn=1.0 clips...", flush=True)
    mili_model, _ = load_gguf_as_chibi(MILI_F16, device=device)
    mili_model.eval()
    for (mili_vid, dst_spk, dst_src, p_slice, seed_b) in (
        (0, "luroufan_girl", "en_girl_clean", prompts_600[0:200], 1000),
        (0, "anchor_suqing", "en_mili_anchor", prompts_600[200:400], 2000),
        (1, "anchor_linxi", "en_mili_anchor", prompts_600[400:600], 3000),
    ):
        gen_rows = synth_mili_pn1_batch(
            mili_model, cfg, p_slice, mili_vid, dst_spk, dst_src, feat_root, wav_mili, ann_fp, device, seed_b, n_val=16
        )
        for r in gen_rows:
            by_split[r["split"]].append(r)
    del mili_model

    # 3. Real Human Studio 24 kHz LibriTTS-R (-16 LUFS loudnorm, exact length preserved!)
    n_libri = 0
    for sp in ("train", "validation", "test"):
        rows = [
            json.loads(ln)
            for ln in (V42_ANN / f"{sp}.jsonl").open(encoding="utf-8")
            if '"en_libritts"' in ln
        ]
        sub = [r for r in rows if r["speaker"] in LIBRI_TO_VOICE]
        print(f"Mastering real LibriTTS-R [{sp}]: {len(sub)} clips...", flush=True)
        for i, r in enumerate(sub, 1):
            dst_spk, dst_src = LIBRI_TO_VOICE[r["speaker"]]
            ow = load_pt_wave(V42_FEAT / r["path"])
            mw = ffmpeg_loudnorm_exact(ow, target_len=len(ow), sr=SR)
            feats = audio_mod.extract(mw, cfg, device="cpu")
            if feats["mel"].shape[0] != r["frames"]:
                continue
            rel_pt = f"{sp}/libri_{dst_spk}_{r['id']}.pt"
            torch.save(feats, feat_root / rel_pt)
            nr = dict(r)
            nr["speaker"] = dst_spk
            nr["source"] = dst_src
            nr["path"] = rel_pt
            nr["annotation"] = ann_fp
            nr["acoustic"] = cfg.acoustic_fingerprint
            nr["input"] = zh_en_identity()
            nr["lang"] = "en"
            by_split[sp].append(nr)
            n_libri += 1
            if i % 200 == 0 or i == len(sub):
                print(f"  [{sp}] {i}/{len(sub)}", flush=True)
    print(f"Total mastered real LibriTTS-R clips: {n_libri}", flush=True)

    # 4. Write splits and validate strictly with AnnotatedDataset
    rng = random.Random(202744)
    for sp, rows in by_split.items():
        rng.shuffle(rows)
        out_p = ann_dir / f"{sp}.jsonl"
        with out_p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{sp:10s}: {len(rows):5d}  {dict(Counter(r['source'] for r in rows))}")
        ds = AnnotatedDataset(out_p, cfg, cache_max_items=64)
        sample = ds[0]
        assert sample["mel"].shape[0] == sample["durations"].sum().item()
    print("v4.4 clean dataset PASSED AnnotatedDataset validation!")


if __name__ == "__main__":
    main()
