#!/usr/bin/env python3
"""Prepare studio-brightened, #1-aligned, F0-matched bilingual FiLM datasets for `luroufan-tts v4.5`.

Outputs:
  data/v4_5_film/girl/{config.json,identity.json,annotations/{train,validation}.jsonl,features/...}
  data/v4_5_film/boy/{config.json,identity.json,annotations/{train,validation}.jsonl,features/...}
  data/v4_5_film/samples_listen/{girl_zh_*.wav,girl_en_*.wav,boy_zh_*.wav,boy_en_*.wav}
  data/v4_5_film/stats.json
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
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
from luroufan_tts.acoustic.export_gguf import read_gguf
from luroufan_tts.acoustic.film import FiLMConfig, FiLMTrunkWrapper, FiLMVoiceAdapter
from luroufan_tts.acoustic.infer import harmonic_phase
from luroufan_tts.acoustic.model import ChibiTTS

ROOT = Path(__file__).resolve().parent.parent
RAW_ANN = ROOT / "data/v4_2_bilingual/annotations_mix"
RAW_FEAT = ROOT / "data/v4_2_bilingual/features"
TRUNK_PT = ROOT / "assets_hf/mili-tts-bilingual/trunk/last.pt"
LUCHUAN_FILM = Path("/tmp/mili_v031/luchuan.film.gguf")
OUT = ROOT / "data/v4_5_film"

SR = 24000
FILTER_GIRL = (
    "highpass=f=85,"
    "equalizer=f=380:t=q:w=1.2:g=-2.5,"
    "equalizer=f=3200:t=q:w=1.0:g=2.5,"
    "treble=g=2.5:f=5500,"
    "acompressor=threshold=-20dB:ratio=2.2:attack=8:release=80:makeup=1.5,"
    "loudnorm=I=-16:TP=-1.5:LRA=6"
)
FILTER_BOY = (
    "highpass=f=65,"
    "equalizer=f=240:t=q:w=1.2:g=-3.0,"
    "equalizer=f=2800:t=q:w=1.0:g=2.5,"
    "treble=g=2.0:f=5000,"
    "acompressor=threshold=-20dB:ratio=2.2:attack=8:release=80:makeup=1.5,"
    "loudnorm=I=-16:TP=-1.5:LRA=6"
)
FILTER_LOUDNORM = "loudnorm=I=-16:TP=-1.5:LRA=6"


def load_pt_wave(pt_path: Path) -> np.ndarray:
    pt = torch.load(pt_path, weights_only=True)
    w = pt["wave"]
    if w.dtype == torch.int16 or float(w.abs().max().item()) > 2.0:
        return (w.float().numpy() / 32767.0).astype(np.float32)
    return w.float().numpy().astype(np.float32)


def ffmpeg_filter_exact(wave: np.ndarray, af: str, target_len: int, sr: int = SR) -> np.ndarray:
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
    if len(y) > target_len:
        y = y[:target_len]
    elif len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    pk = float(np.max(np.abs(y))) if len(y) else 0.0
    if pk > 0.99:
        y = y * (0.98 / pk)
    return y.astype(np.float32)


def measure_voiced_f0_stats(feats: dict[str, torch.Tensor], pitch_ref_hz: float = 200.0) -> tuple[float, float]:
    """Return (median_hz, f0_std_semitones) over trusted voiced frames."""
    p = feats["prosody"].float()
    tr = feats["pitch_trusted"].float() if "pitch_trusted" in feats else torch.ones_like(p[:, 0])
    mask = (p[:, 1] > 0.5) & (tr > 0.5)
    if int(mask.sum().item()) < 5:
        mask = p[:, 1] > 0.5
    if int(mask.sum().item()) < 5:
        return 0.0, 0.0
    log_r = p[mask, 0]
    hz = pitch_ref_hz * torch.exp(log_r)
    st = log_r * (12.0 / math.log(2.0))
    return float(hz.median().item()), float(st.std().item())


def align_new_breaks(old_syms: list[str], old_durs: list[int], new_syms: list[str]) -> tuple[list[str], list[int]] | None:
    """Align updated `#1` break positions from fixed `luroufan-yomi` onto existing MFA durations.

    Preserves exact frame sum and exact phoneme alignment:
      - Removed `#1` with dur == 0: dropped cleanly.
      - Removed `#1` with 1 <= dur <= 4: merged into preceding token.
      - Removed `#1` with dur > 4: kept (genuine speaker pause > 42 ms).
      - Extra `#1` in new_syms: skipped (speaker didn't pause there).
      - Any non-`#1` mismatch: returns None (clip skipped for safety).
    """
    oi, ni = 0, 0
    out_s: list[str] = []
    out_d: list[int] = []
    while oi < len(old_syms) or ni < len(new_syms):
        osym = old_syms[oi] if oi < len(old_syms) else None
        nsym = new_syms[ni] if ni < len(new_syms) else None
        if osym == nsym and osym is not None:
            out_s.append(osym)
            out_d.append(int(old_durs[oi]))
            oi += 1
            ni += 1
        elif osym == "#1":
            d = int(old_durs[oi])
            if d == 0:
                pass
            elif d <= 4 and out_d:
                out_d[-1] += d
            else:
                out_s.append("#1")
                out_d.append(d)
            oi += 1
        elif nsym == "#1":
            ni += 1
        else:
            return None
    if sum(out_d) != sum(old_durs):
        return None
    return out_s, out_d


def load_eval_texts_lower() -> set[str]:
    eval_set: set[str] = set()
    for p in (ROOT / "scripts/eval_v4_trunk.py", ROOT / "data/eval_tw_20.txt", ROOT / "data/eval_tw_pronunciation_review.txt"):
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8")
        if p.suffix == ".txt":
            for ln in txt.splitlines():
                s = re.sub(r"\s+", " ", ln.strip().lower())
                if s:
                    eval_set.add(s)
        else:
            for m in re.findall(r'"([^"]{6,})"', txt):
                eval_set.add(re.sub(r"\s+", " ", m.strip().lower()))
    return eval_set


def load_disjoint_en_prompts(n_total: int, eval_texts: set[str], seed: int = 202745) -> list[str]:
    seen = set()
    modern: list[str] = []
    p600 = ROOT / "data/v4_2_qwen/prompts_en_600.json"
    for t in json.loads(p600.read_text(encoding="utf-8")):
        k = re.sub(r"\s+", " ", t.lower()).strip()
        if k not in seen and k not in eval_texts and 20 <= len(t) <= 135:
            seen.add(k)
            modern.append(t)
    extra: list[str] = []
    for ln in (RAW_ANN / "train.jsonl").open(encoding="utf-8"):
        r = json.loads(ln)
        if r.get("source") == "en_libritts":
            t = r["text"].strip()
            k = re.sub(r"\s+", " ", t.lower()).strip()
            if k not in seen and k not in eval_texts and 25 <= len(t) <= 120:
                seen.add(k)
                extra.append(t)
                if len(modern) + len(extra) >= n_total + 150:
                    break
    rng = random.Random(seed)
    rng.shuffle(modern)
    rng.shuffle(extra)
    out = (modern + extra)[:n_total]
    assert len(out) == n_total, f"Only found {len(out)} EN prompts, wanted {n_total}"
    return out


def load_frozen_mili_trunk() -> tuple[ChibiTTS, Config]:
    state = torch.load(TRUNK_PT, map_location="cpu", weights_only=False)
    cfg_dict = dict(state["config"])
    cfg_dict["dropout"] = 0.0
    for k, v in list(cfg_dict.items()):
        if isinstance(v, list):
            cfg_dict[k] = tuple(v)
    cfg = Config(**cfg_dict)
    model = ChibiTTS(cfg, input_layout=ZH_EN_LAYOUT)
    model_sd = {k[6:]: v for k, v in state["system"].items() if k.startswith("model.")}
    model.load_state_dict(model_sd, strict=True)
    model.eval()
    return model, cfg


def load_luchuan_wrapper(trunk: ChibiTTS) -> FiLMTrunkWrapper:
    """Load Mili's v0.3.1 `luchuan.film.gguf` (`base_voice_index=-1`) onto frozen trunk for boy EN anchors."""
    keys, tensors = read_gguf(LUCHUAN_FILM)
    fc = FiLMConfig(
        channels=int(keys["film.channels"]),
        predictor_channels=int(keys["film.predictor_channels"]),
        encoder_layers=int(keys["film.encoder_layers"]),
        prosody_layers=int(keys["film.prosody_layers"]),
        acoustic_layers=int(keys["film.acoustic_layers"]),
        harmonic_out_dim=int(keys["film.harmonic_out_dim"]),
        noise_out_dim=int(keys["film.noise_out_dim"]),
        encoder_rank=int(keys["film.encoder_rank"]),
        prosody_rank=int(keys["film.prosody_rank"]),
        acoustic_rank=int(keys["film.acoustic_rank"]),
        vocoder_rank=int(keys["film.vocoder_rank"]),
    )
    adapter = FiLMVoiceAdapter(fc)
    sd: dict[str, torch.Tensor] = {}
    q8_dt = np.dtype([("d", "<f2"), ("qs", "i1", 32)])
    for name, (shape, kind, raw) in tensors.items():
        if kind == "f32":
            arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        elif kind == "f16":
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape).copy()
        elif kind == "q8":
            blks = np.frombuffer(raw, dtype=q8_dt)
            arr = (blks["d"].astype(np.float32)[:, None] * blks["qs"].astype(np.float32)).reshape(shape).copy()
        else:
            raise ValueError(f"unsupported tensor kind {kind!r} for {name}")
        sd[name] = torch.from_numpy(arr)
    adapter.load_state_dict(sd, strict=True)
    # Match Mili's base_voice_index=-1 by folding (mean_voice - voice[0]) into token/frame voice deltas
    with torch.no_grad():
        tok_mean = trunk.voices.weight.mean(dim=0)
        frm_mean = trunk.frame_voices.weight.mean(dim=0)
        adapter.token_voice_delta.add_(tok_mean - trunk.voices.weight[0])
        adapter.frame_voice_delta.add_(frm_mean - trunk.frame_voices.weight[0])
    wrapper = FiLMTrunkWrapper(trunk, adapter, anchor_voice=0)
    wrapper.eval()
    return wrapper


@torch.no_grad()
def synth_en_clip(
    runner,
    cfg: Config,
    fe: dict,
    pitch_shift: float,
    seed: int,
    speed: float = 0.94,
    is_film: bool = False,
) -> tuple[np.ndarray, list[int], list[int], list[str], float] | None:
    syms = fe["symbols"]
    tones = fe["tones"]
    if len(syms) > 220 or len(syms) < 6 or any(s not in ZH_EN_SYMBOL_TO_ID for s in syms):
        return None
    tok_ids = [ZH_EN_SYMBOL_TO_ID[s] for s in syms]
    ids = torch.tensor([tok_ids], dtype=torch.long)
    st = torch.tensor([tones], dtype=torch.long)
    lens = torch.tensor([len(syms)], dtype=torch.long)
    v = torch.tensor([0], dtype=torch.long)

    if is_film:
        h, m = runner.encode(ids, st, lens)
        raw_d = runner.duration(h, m)
        durs = runner.trunk._durations_from_logits(raw_d, ids, speed) if hasattr(runner.trunk, "_durations_from_logits") else None
        if durs is None:
            est = torch.expm1(raw_d[..., 0].clamp(0.0, math.log1p(400.0))) / speed
            d_raw = torch.round(est).clamp_min(1).long()
            keep = runner.trunk.phone_tokens[ids] | runner.trunk.edge_tokens[ids] | (raw_d[..., 1] > 0)
            durs = torch.where(keep, d_raw, torch.zeros_like(d_raw))
        frames, fm, fl = runner.expand(h, durs, m)
        ph, pr = runner.predict_prosody(frames, fm)
        base_m = runner.trunk
    else:
        h, m = runner.encode(ids, st, lens, v)
        durs = runner.predict_durations(h, m, ids, speed=speed)
        frames, fm, fl = runner.expand(h, durs, m, v)
        ph, pr = runner.predict_prosody(frames, fm)
        base_m = runner

    d_list = [int(x) for x in durs[0].tolist()]
    frames_n = sum(d_list)
    if frames_n < 40 or frames_n > 1100:
        return None

    pr_adj = pr.float().clone()
    is_vowel = base_m.vowel_tokens[ids]
    owner = torch.repeat_interleave(torch.arange(len(syms)), durs[0])
    pr_adj[0, is_vowel[0, owner], 1] = pr_adj[0, is_vowel[0, owner], 1].clamp_min(2.0)
    if abs(pitch_shift) > 1e-6:
        pr_adj[0, :, 0] = pr_adj[0, :, 0] + pitch_shift
    cond = base_m.hard_prosody(pr_adj).to(ph.dtype)
    ac = runner.decode(ph, cond, fm)
    f0 = base_m.frequency(cond[..., 0])
    hp = harmonic_phase(cfg, v, fl, ac.shape[1], seed, (1.0,) * len(cfg.voices))
    torch.manual_seed(seed)
    if is_film:
        wave = runner.vocode(ac, f0, fl, harmonic_phase=hp)
    else:
        wave = runner.vocoder(ac, f0, fl, harmonic_phase=hp)
    ow = wave[0, : frames_n * cfg.hop].float().cpu().numpy()
    if not np.isfinite(ow).all() or np.max(np.abs(ow)) < 1e-3:
        return None
    voiced = cond[0, :, 1] > 0.5
    med_hz = float(f0[0, voiced].median().item()) if int(voiced.sum().item()) > 3 else 0.0
    return ow, tok_ids, d_list, syms, med_hz


def prepare_zh_speaker(
    raw_spk: str,
    dst_spk: str,
    af: str,
    cfg: Config,
    ann_fp: str,
    out_dir: Path,
    eval_texts: set[str],
    listen_dir: Path,
) -> tuple[list[dict], list[dict], float]:
    """Filter fluent+expressive CV25 clips, apply Studio Presence EQ once, align `#1` breaks."""
    cand_rows = []
    for sp in ("train", "validation"):
        for ln in (RAW_ANN / f"{sp}.jsonl").open(encoding="utf-8"):
            r = json.loads(ln)
            if r.get("speaker") != raw_spk:
                continue
            tk = re.sub(r"\s+", " ", r["text"].strip().lower())
            if tk in eval_texts:
                continue
            cand_rows.append((sp, r))
    print(f"[{dst_spk}] Loaded {len(cand_rows)} raw CV25 rows from {raw_spk}", flush=True)

    # Batch re-tokenize with fixed luroufan-yomi
    fes = bilingual_read([r["text"] for _, r in cand_rows])

    # First pass: align tokens and gather pace/expressiveness stats from raw features
    aligned = []
    skipped_align = 0
    for (orig_sp, r), fe in zip(cand_rows, fes):
        if fe["language"] != "zh":
            continue
        old_syms = r["symbols"].split() if isinstance(r["symbols"], str) else list(r["symbols"])
        res = align_new_breaks(old_syms, r["durations"], fe["symbols"])
        if res is None:
            skipped_align += 1
            continue
        new_syms, new_durs = res
        if any(s not in ZH_EN_SYMBOL_TO_ID for s in new_syms):
            skipped_align += 1
            continue
        n_han = max(1, sum(1 for ch in r["text"] if "\u4e00" <= ch <= "\u9fff"))
        pace = r["frames"] / n_han
        raw_pt = torch.load(RAW_FEAT / r["path"], weights_only=True)
        _, f0_std_st = measure_voiced_f0_stats(raw_pt, cfg.pitch_reference_hz)
        aligned.append((orig_sp, r, new_syms, new_durs, pace, f0_std_st))
    print(f"[{dst_spk}] Aligned {len(aligned)} clips (skipped {skipped_align} non-#1 diffs)", flush=True)

    # Filter out slowest 15% and flattest 10% on TRAIN only (keep clean val set intact)
    train_paces = [x[4] for x in aligned if x[0] == "train"]
    train_stds = [x[5] for x in aligned if x[0] == "train"]
    pace_p85 = float(np.percentile(train_paces, 85))
    std_p10 = float(np.percentile(train_stds, 10))
    kept = [
        x for x in aligned
        if (x[0] == "validation" or (x[4] <= pace_p85 and x[5] >= std_p10))
    ]
    print(f"[{dst_spk}] Fluent/expressive filter: pace<= {pace_p85:.2f} fr/ch, f0_std>= {std_p10:.2f} st -> kept {len(kept)} clips", flush=True)

    feat_root = out_dir / "features"
    (feat_root / "train").mkdir(parents=True, exist_ok=True)
    (feat_root / "validation").mkdir(parents=True, exist_ok=True)

    def _process_one(item):
        orig_sp, r, new_syms, new_durs, _pace, _std = item
        ow = load_pt_wave(RAW_FEAT / r["path"])
        mw = ffmpeg_filter_exact(ow, af, target_len=len(ow), sr=SR)
        feats = audio_mod.extract(mw, cfg, device="cpu")
        if feats["mel"].shape[0] != r["frames"]:
            return None
        med_hz, _ = measure_voiced_f0_stats(feats, cfg.pitch_reference_hz)
        old_syms = r["symbols"].split() if isinstance(r["symbols"], str) else list(r["symbols"])
        old_n1 = old_syms.count("#1")
        new_n1 = new_syms.count("#1")
        rid = f"zh_{dst_spk}_{r['id']}"
        rel_pt = f"{orig_sp}/{rid}.pt"
        torch.save(feats, feat_root / rel_pt)
        # Since only #1 can differ (and #1 always has stress 0), align old stress cleanly
        row = {
            "id": rid,
            "split": orig_sp,
            "speaker": cfg.voices[0],
            "text": r["text"],
            "text_hash": hashlib.sha256(r["text"].encode("utf-8")).hexdigest(),
            "path": rel_pt,
            "frames": r["frames"],
            "symbols": new_syms,
            "tokens": [ZH_EN_SYMBOL_TO_ID[s] for s in new_syms],
            "stress": _align_stress(old_syms, r["stress"], new_syms),
            "durations": new_durs,
            "acoustic": cfg.acoustic_fingerprint,
            "input": zh_en_identity(),
            "annotation": ann_fp,
            "lang": "zh",
            "source": f"zh_tw_{dst_spk}",
            "provenance": {"origin": "common_voice_25_zh_tw_studio_eq_v4_5", "source_license": "CC0-1.0"},
        }
        return row, med_hz, old_n1, new_n1, mw

    rows_tr, rows_va = [], []
    hz_list = []
    old_n1_tot = new_n1_tot = 0
    saved_listen = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_process_one, kept):
            if res is None:
                continue
            row, med_hz, on1, nn1, mw = res
            if med_hz > 50.0:
                hz_list.append(med_hz)
            old_n1_tot += on1
            new_n1_tot += nn1
            if row["split"] == "validation":
                rows_va.append(row)
            else:
                rows_tr.append(row)
            if saved_listen < 2 and row["split"] == "validation" and 180 <= row["frames"] <= 550:
                sf.write(listen_dir / f"{dst_spk}_zh_{saved_listen}.wav", mw, SR, subtype="PCM_16")
                saved_listen += 1

    # Cap validation to 50 for balanced fast eval
    rng = random.Random(202745)
    rng.shuffle(rows_va)
    if len(rows_va) > 50:
        rows_tr.extend(rows_va[50:])
        for x in rows_va[50:]:
            x["split"] = "train"
        rows_va = rows_va[:50]

    med_f0 = float(np.median(hz_list)) if hz_list else 0.0
    print(
        f"[{dst_spk}] ZH done: train={len(rows_tr)}, val={len(rows_va)}, median_F0={med_f0:.1f} Hz, "
        f"#1 breaks: {old_n1_tot} -> {new_n1_tot} ({100.0*(1 - new_n1_tot/max(1,old_n1_tot)):.1f}% reduction)",
        flush=True,
    )
    return rows_tr, rows_va, med_f0


def _align_stress(old_syms: list[str], old_stress: list[int], out_syms: list[str]) -> list[int]:
    oi, ni = 0, 0
    out_st: list[int] = []
    while ni < len(out_syms):
        if oi < len(old_syms) and old_syms[oi] == out_syms[ni]:
            out_st.append(int(old_stress[oi]))
            oi += 1
            ni += 1
        elif oi < len(old_syms) and old_syms[oi] == "#1":
            oi += 1
        else:
            out_st.append(0)
            ni += 1
    assert len(out_st) == len(out_syms)
    return out_st


def write_dataset_meta(out_dir: Path, cfg: Config, name: str, zh_tr, zh_va, en_tr, en_va, ann_fp: str) -> dict:
    ann_dir = out_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    ident = {
        "name": name,
        "version": "4.5.0",
        "license": "Apache-2.0",
        "data": [
            {"name": "Common Voice 25 zh-TW (raw un-EQ'd -> studio presence EQ v4.5)", "license": "CC0-1.0"},
            {"name": "mili-tts v0.3.0 frozen bilingual trunk & F0-matched EN anchors", "license": "Apache-2.0"},
            {"name": "LibriTTS-R en_spk_45 (boy F0-matched real human studio EN)", "license": "CC-BY-4.0"},
        ],
        "input": zh_en_identity(),
    }
    check_identity({**ident, "source": cfg_source()})
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
    (out_dir / "identity.json").write_text(json.dumps(ident, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (ann_dir / "annotations.json").write_text(
        json.dumps({"complete": True, "fingerprint": ann_fp, "input": zh_en_identity()}, indent=2) + "\n",
        encoding="utf-8",
    )
    rng = random.Random(202745)
    tr_all = list(zh_tr) + list(en_tr)
    va_all = list(zh_va) + list(en_va)
    rng.shuffle(tr_all)
    rng.shuffle(va_all)
    for sp, rows in (("train", tr_all), ("validation", va_all)):
        p = ann_dir / f"{sp}.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        ds = AnnotatedDataset(p, cfg, cache_max_items=32)
        s0 = ds[0]
        assert s0["mel"].shape[0] == s0["durations"].sum().item()
    return {
        "train": dict(Counter(r["source"] for r in tr_all)),
        "validation": dict(Counter(r["source"] for r in va_all)),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    listen_dir = OUT / "samples_listen"
    listen_dir.mkdir(parents=True, exist_ok=True)
    eval_texts = load_eval_texts_lower()
    ann_fp = hashlib.sha256(json.dumps({"v": "4.5.0", "layout": ZH_EN_LAYOUT}).encode("utf-8")).hexdigest()

    # Load frozen official Mili trunk (matching trunk config!)
    trunk, cfg = load_frozen_mili_trunk()
    print(f"Loaded frozen Mili trunk: voices={cfg.voices}, pn={cfg.phase_noise}, ref_hz={cfg.pitch_reference_hz}", flush=True)

    # 1. Prepare Taiwan Mandarin CV25 (raw -> Studio Presence EQ, fluent+expressive, #1 aligned)
    girl_dir = OUT / "girl"
    boy_dir = OUT / "boy"
    g_zh_tr, g_zh_va, f0_girl_zh = prepare_zh_speaker(
        "luroufan_girl", "girl", FILTER_GIRL, cfg, ann_fp, girl_dir, eval_texts, listen_dir
    )
    b_zh_tr, b_zh_va, f0_boy_zh = prepare_zh_speaker(
        "tw_spk_02", "boy", FILTER_BOY, cfg, ann_fp, boy_dir, eval_texts, listen_dir
    )

    # 2. Measure suqing EN median F0 -> exact pitch_shift for luroufan_girl
    prompts_650 = load_disjoint_en_prompts(650, eval_texts)
    fes_650 = bilingual_read(prompts_650)
    probe_hz = []
    for i in range(10):
        out = synth_en_clip(trunk, cfg, fes_650[i], pitch_shift=0.0, seed=5000 + i, is_film=False)
        if out and out[4] > 50.0:
            probe_hz.append(out[4])
    f0_suqing_en = float(np.median(probe_hz))
    shift_girl = math.log(f0_girl_zh / f0_suqing_en)
    print(f"[girl] suqing EN F0={f0_suqing_en:.1f} Hz -> target ZH F0={f0_girl_zh:.1f} Hz -> pitch_shift={shift_girl:+.4f} ({shift_girl*12/math.log(2):+.2f} st)", flush=True)

    # Synthesize 400 pitch-matched pure-EN clips for luroufan_girl (ZERO LibriTTS-R mismatch!)
    g_en_tr, g_en_va = [], []
    g_en_hz = []
    for i, (txt, fe) in enumerate(zip(prompts_650[:400], fes_650[:400])):
        out = synth_en_clip(trunk, cfg, fe, pitch_shift=shift_girl, seed=7000 + i, is_film=False)
        if out is None:
            continue
        ow, tok_ids, d_list, syms, _ = out
        mw = ffmpeg_filter_exact(ow, FILTER_LOUDNORM, target_len=len(ow), sr=SR)
        feats = audio_mod.extract(mw, cfg, device="cpu")
        if feats["mel"].shape[0] != sum(d_list):
            continue
        m_hz, _ = measure_voiced_f0_stats(feats, cfg.pitch_reference_hz)
        if m_hz > 50.0:
            g_en_hz.append(m_hz)
        split = "validation" if (len(g_en_va) < 30 and i % 12 == 0) else "train"
        rid = f"en_girl_suqing_{i:04d}"
        rel_pt = f"{split}/{rid}.pt"
        torch.save(feats, girl_dir / "features" / rel_pt)
        row = {
            "id": rid,
            "split": split,
            "speaker": cfg.voices[0],
            "text": txt,
            "text_hash": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
            "path": rel_pt,
            "frames": sum(d_list),
            "symbols": syms,
            "tokens": tok_ids,
            "stress": fe["tones"],
            "durations": d_list,
            "acoustic": cfg.acoustic_fingerprint,
            "input": zh_en_identity(),
            "annotation": ann_fp,
            "lang": "en",
            "source": "en_suqing_f0matched",
            "provenance": {"origin": "mili_v0_3_0_suqing_pn1_f0matched", "source_license": "Apache-2.0"},
        }
        if split == "validation":
            g_en_va.append(row)
            if len(g_en_va) <= 2:
                sf.write(listen_dir / f"girl_en_{len(g_en_va)-1}.wav", mw, SR, subtype="PCM_16")
        else:
            g_en_tr.append(row)
        if (i + 1) % 100 == 0:
            print(f"  [girl EN] {i+1}/400", flush=True)
    f0_girl_en = float(np.median(g_en_hz)) if g_en_hz else 0.0
    print(f"[girl] EN done: train={len(g_en_tr)}, val={len(g_en_va)}, median_F0={f0_girl_en:.1f} Hz (gap={abs(f0_girl_zh-f0_girl_en):.1f} Hz)", flush=True)

    # 3. For luroufan_boy: combine real human studio LibriTTS-R en_spk_45 (~105.4 Hz) + pitch-matched Mili luchuan EN!
    b_en_tr, b_en_va = [], []
    b_en_hz = []
    # 3a. Real LibriTTS-R en_spk_45
    for sp in ("train", "validation"):
        sub = [
            json.loads(ln)
            for ln in (RAW_ANN / f"{sp}.jsonl").open(encoding="utf-8")
            if '"en_spk_45"' in ln
        ]
        for i, r in enumerate(sub):
            ow = load_pt_wave(RAW_FEAT / r["path"])
            mw = ffmpeg_filter_exact(ow, FILTER_LOUDNORM, target_len=len(ow), sr=SR)
            feats = audio_mod.extract(mw, cfg, device="cpu")
            if feats["mel"].shape[0] != r["frames"]:
                continue
            m_hz, _ = measure_voiced_f0_stats(feats, cfg.pitch_reference_hz)
            if m_hz > 50.0:
                b_en_hz.append(m_hz)
            rid = f"en_boy_libri45_{r['id']}"
            rel_pt = f"{sp}/{rid}.pt"
            torch.save(feats, boy_dir / "features" / rel_pt)
            en_syms = r["symbols"].split() if isinstance(r["symbols"], str) else list(r["symbols"])
            row = {
                "id": rid,
                "split": sp,
                "speaker": cfg.voices[0],
                "text": r["text"],
                "text_hash": hashlib.sha256(r["text"].encode("utf-8")).hexdigest(),
                "path": rel_pt,
                "frames": r["frames"],
                "symbols": en_syms,
                "tokens": [ZH_EN_SYMBOL_TO_ID[s] for s in en_syms],
                "stress": r["stress"],
                "durations": r["durations"],
                "acoustic": cfg.acoustic_fingerprint,
                "input": zh_en_identity(),
                "annotation": ann_fp,
                "lang": "en",
                "source": "en_libri45_clean",
                "provenance": {"origin": "libritts_r_en_spk_45_loudnorm", "source_license": "CC-BY-4.0"},
            }
            if sp == "validation":
                b_en_va.append(row)
            else:
                b_en_tr.append(row)
    print(f"[boy] LibriTTS-R en_spk_45 done: train={len(b_en_tr)}, val={len(b_en_va)}", flush=True)

    # 3b. Pitch-matched Mili luchuan pure-EN anchors (250 modern tech/conv clips)
    if LUCHUAN_FILM.exists():
        luchuan_wrap = load_luchuan_wrapper(trunk)
        l_probe = []
        for i in range(10):
            out = synth_en_clip(luchuan_wrap, cfg, fes_650[400 + i], pitch_shift=0.0, seed=9000 + i, is_film=True)
            if out and out[4] > 50.0:
                l_probe.append(out[4])
        f0_luchuan_en = float(np.median(l_probe))
        shift_boy = math.log(f0_boy_zh / f0_luchuan_en)
        print(f"[boy] luchuan EN F0={f0_luchuan_en:.1f} Hz -> target ZH F0={f0_boy_zh:.1f} Hz -> pitch_shift={shift_boy:+.4f} ({shift_boy*12/math.log(2):+.2f} st)", flush=True)
        n_luc_val = 0
        for i, (txt, fe) in enumerate(zip(prompts_650[400:650], fes_650[400:650])):
            out = synth_en_clip(luchuan_wrap, cfg, fe, pitch_shift=shift_boy, seed=11000 + i, is_film=True)
            if out is None:
                continue
            ow, tok_ids, d_list, syms, _ = out
            mw = ffmpeg_filter_exact(ow, FILTER_LOUDNORM, target_len=len(ow), sr=SR)
            feats = audio_mod.extract(mw, cfg, device="cpu")
            if feats["mel"].shape[0] != sum(d_list):
                continue
            m_hz, _ = measure_voiced_f0_stats(feats, cfg.pitch_reference_hz)
            if m_hz > 50.0:
                b_en_hz.append(m_hz)
            split = "validation" if (n_luc_val < 18 and i % 12 == 0) else "train"
            rid = f"en_boy_luchuan_{i:04d}"
            rel_pt = f"{split}/{rid}.pt"
            torch.save(feats, boy_dir / "features" / rel_pt)
            row = {
                "id": rid,
                "split": split,
                "speaker": cfg.voices[0],
                "text": txt,
                "text_hash": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
                "path": rel_pt,
                "frames": sum(d_list),
                "symbols": syms,
                "tokens": tok_ids,
                "stress": fe["tones"],
                "durations": d_list,
                "acoustic": cfg.acoustic_fingerprint,
                "input": zh_en_identity(),
                "annotation": ann_fp,
                "lang": "en",
                "source": "en_luchuan_f0matched",
                "provenance": {"origin": "mili_v0_3_1_luchuan_pn1_f0matched", "source_license": "Apache-2.0"},
            }
            if split == "validation":
                b_en_va.append(row)
                n_luc_val += 1
                if n_luc_val <= 2:
                    sf.write(listen_dir / f"boy_en_{n_luc_val-1}.wav", mw, SR, subtype="PCM_16")
            else:
                b_en_tr.append(row)
            if (i + 1) % 100 == 0:
                print(f"  [boy luchuan EN] {i+1}/250", flush=True)
    f0_boy_en = float(np.median(b_en_hz)) if b_en_hz else 0.0
    print(f"[boy] EN total: train={len(b_en_tr)}, val={len(b_en_va)}, median_F0={f0_boy_en:.1f} Hz (gap={abs(f0_boy_zh-f0_boy_en):.1f} Hz)", flush=True)

    g_counts = write_dataset_meta(girl_dir, cfg, "luroufan-v4_5-film-girl", g_zh_tr, g_zh_va, g_en_tr, g_en_va, ann_fp)
    b_counts = write_dataset_meta(boy_dir, cfg, "luroufan-v4_5-film-boy", b_zh_tr, b_zh_va, b_en_tr, b_en_va, ann_fp)

    stats = {
        "girl": {
            "f0_zh_hz": round(f0_girl_zh, 1),
            "f0_en_hz": round(f0_girl_en, 1),
            "f0_gap_hz": round(abs(f0_girl_zh - f0_girl_en), 1),
            "suqing_probe_hz": round(f0_suqing_en, 1),
            "pitch_shift_girl": round(shift_girl, 4),
            "counts": g_counts,
        },
        "boy": {
            "f0_zh_hz": round(f0_boy_zh, 1),
            "f0_en_hz": round(f0_boy_en, 1),
            "f0_gap_hz": round(abs(f0_boy_zh - f0_boy_en), 1),
            "counts": b_counts,
        },
    }
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)
    print("v4.5 FiLM datasets PASSED AnnotatedDataset validation!", flush=True)


if __name__ == "__main__":
    main()
