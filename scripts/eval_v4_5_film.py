#!/usr/bin/env python3
"""Full audit for `luroufan-tts v4.5` frozen Mili trunk + 126 KiB `.film.gguf` adapters (exact pn=1.0, seed=0)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_v4_trunk import CS_TEST_SENTENCES, EN_TEST_SENTENCES, bilingual_read, lev, normalize_en, normalize_zh
from export_v4_5_film import measure_bs1770_lufs
from luroufan_tts.acoustic.bilingual import ZH_EN_SYMBOL_TO_ID
from luroufan_tts.acoustic.dequant import load_gguf_as_chibi
from luroufan_tts.acoustic.film import FiLMTrunkWrapper, load_film_gguf
from luroufan_tts.acoustic.infer import harmonic_phase

ROOT = Path(__file__).resolve().parent.parent


def hf_metrics(wav: np.ndarray, sr: int = 24000) -> float:
    spec = np.abs(np.fft.rfft(wav.astype(np.float64))) ** 2
    f = np.fft.rfftfreq(len(wav), 1.0 / sr)
    mask = (f >= 4000) & (f <= 10000)
    hs = spec[mask] + 1e-20
    return float(np.exp(np.mean(np.log(hs))) / np.mean(hs))


@torch.no_grad()
def synth_film_pn1(wrapper: FiLMTrunkWrapper, fe_out: dict, device: str, seed: int = 0) -> tuple[np.ndarray, float]:
    syms = fe_out["symbols"]
    tones = fe_out["tones"]
    ids = torch.tensor([[ZH_EN_SYMBOL_TO_ID[s] for s in syms]], dtype=torch.long, device=device)
    st = torch.tensor([tones], dtype=torch.long, device=device)
    lens = torch.tensor([len(syms)], dtype=torch.long, device=device)
    spd = float(fe_out.get("default_speed", 0.98))
    h, m = wrapper.encode(ids, st, lens)
    d_out = wrapper.duration(h, m).float()
    durs = (torch.expm1(d_out[..., 0].clamp(0.0, math.log1p(400.0))) / spd).round().clamp_min(1.0).long()
    keep = wrapper.trunk.phone_tokens[ids] | wrapper.trunk.edge_tokens[ids] | (d_out[..., 1] > 0.0)
    durs = torch.where(keep, durs, torch.zeros_like(durs))
    frames, fm, fl = wrapper.expand(h, durs, m)
    ph, pr = wrapper.predict_prosody(frames, fm)
    pr_adj = pr.float().clone()
    is_vowel = wrapper.trunk.vowel_tokens[ids]
    owner = torch.repeat_interleave(torch.arange(len(syms), device=device), durs[0])
    pr_adj[0, is_vowel[0, owner], 1] = pr_adj[0, is_vowel[0, owner], 1].clamp_min(2.0)
    cond = wrapper.trunk.hard_prosody(pr_adj).to(ph.dtype)
    ac = wrapper.decode(ph, cond, fm)
    f0 = wrapper.trunk.frequency(cond[..., 0])
    voiced = (cond[..., 1] > 0.5) & fm.bool()
    med_f0 = float(f0[voiced].median().item()) if voiced.any() else 0.0
    v = torch.tensor([wrapper.anchor_voice], dtype=torch.long)
    hp = harmonic_phase(wrapper.config, v, fl.cpu(), ac.shape[1], seed, wrapper.config.phase_noise).to(device)
    torch.manual_seed(seed)
    wave = wrapper.vocode(ac, f0, fl, harmonic_phase=hp)
    n = int(fl[0].item()) * wrapper.config.hop
    return wave[0, :n].float().cpu().numpy(), med_f0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trunk-gguf", type=Path, default=Path("assets_hf/mili-tts-bilingual/mili-tts-zh-en-v0.3.0-trunk-pn1p0-q8_0.gguf"))
    p.add_argument("--films", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("outputs/v4_5/audit"))
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    zh_texts = []
    for rel in ("data/eval_tw_20.txt", "data/eval_tw_pronunciation_review.txt"):
        for ln in (ROOT / rel).read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#"):
                zh_texts.append(ln)

    all_fe_zh = bilingual_read(zh_texts)
    all_fe_en = bilingual_read(EN_TEST_SENTENCES)
    all_fe_cs = bilingual_read(CS_TEST_SENTENCES)

    trunk, _keys = load_gguf_as_chibi(args.trunk_gguf, device=args.device)
    print(f"Loaded trunk {args.trunk_gguf} ({args.trunk_gguf.stat().st_size} B), pn={trunk.config.phase_noise}", flush=True)

    sys.path.insert(0, str((ROOT / "assets_hf/accent-detective").resolve()))
    from detective import load as load_detective
    import whisper

    det = load_detective(device="cpu")
    w_model = whisper.load_model("turbo", device="cpu")

    summary: dict = {"trunk": str(args.trunk_gguf), "trunk_bytes": args.trunk_gguf.stat().st_size, "voices": {}}

    for film_path in args.films:
        adapter, fkeys = load_film_gguf(film_path)
        adapter = adapter.to(args.device).eval()
        vname = str(fkeys["film.voice"])
        anchor = int(fkeys["film.anchor_voice"])
        wrapper = FiLMTrunkWrapper(trunk, adapter, anchor_voice=anchor).to(args.device).eval()
        vdir = args.out / vname
        for sub in ("zh", "en", "cs"):
            (vdir / sub).mkdir(parents=True, exist_ok=True)

        tw_probs, zh_f0, zh_hf = [], [], []
        zh_ed = zh_len = zh_clips = 0
        zh_peak = 0.0
        zh_wavs = []
        for i, (txt, fe) in enumerate(zip(zh_texts, all_fe_zh)):
            wav, f0 = synth_film_pn1(wrapper, fe, args.device, seed=0)
            zh_wavs.append(wav)
            zh_f0.append(f0)
            zh_hf.append(hf_metrics(wav))
            pk = float(np.max(np.abs(wav)))
            zh_peak = max(zh_peak, pk)
            zh_clips += int(np.sum(np.abs(wav) > 1.0))
            wav_p = vdir / "zh" / f"{i:02d}.wav"
            sf.write(wav_p, np.clip(wav, -1.0, 1.0), 24000)
            r = det.score(str(wav_p), txt)
            tw_probs.append(float(r.get("taiwan_probability", r.get("probability", 0.0)) if isinstance(r, dict) else r))
            tr = w_model.transcribe(
                str(wav_p), language="zh", temperature=0.0, fp16=False,
                initial_prompt="以下是繁體中文台灣國語句子。", condition_on_previous_text=False,
            )
            ref, hyp = normalize_zh(txt), normalize_zh(tr["text"])
            zh_ed += lev(ref, hyp)
            zh_len += len(ref)

        en_f0, en_hf, en_rows = [], [], []
        en_ed = en_len = en_clips = 0
        en_peak = 0.0
        en_wavs = []
        for i, (txt, fe) in enumerate(zip(EN_TEST_SENTENCES, all_fe_en)):
            wav, f0 = synth_film_pn1(wrapper, fe, args.device, seed=0)
            en_wavs.append(wav)
            en_f0.append(f0)
            en_hf.append(hf_metrics(wav))
            pk = float(np.max(np.abs(wav)))
            en_peak = max(en_peak, pk)
            en_clips += int(np.sum(np.abs(wav) > 1.0))
            wav_p = vdir / "en" / f"{i:02d}.wav"
            sf.write(wav_p, np.clip(wav, -1.0, 1.0), 24000)
            tr = w_model.transcribe(
                str(wav_p), language="en", temperature=0.0, fp16=False, condition_on_previous_text=False,
            )
            rw, hw = normalize_en(txt).split(), normalize_en(tr["text"]).split()
            ed = lev(rw, hw)
            en_ed += ed
            en_len += len(rw)
            en_rows.append({"ref": txt, "hyp": tr["text"].strip(), "wer_pct": round(100.0 * ed / max(1, len(rw)), 2)})

        cs_clips = 0
        cs_peak = 0.0
        cs_rows = []
        cs_wavs = []
        for i, (txt, fe) in enumerate(zip(CS_TEST_SENTENCES, all_fe_cs)):
            wav, f0 = synth_film_pn1(wrapper, fe, args.device, seed=0)
            cs_wavs.append(wav)
            pk = float(np.max(np.abs(wav)))
            cs_peak = max(cs_peak, pk)
            cs_clips += int(np.sum(np.abs(wav) > 1.0))
            wav_p = vdir / "cs" / f"{i:02d}.wav"
            sf.write(wav_p, np.clip(wav, -1.0, 1.0), 24000)
            tr = w_model.transcribe(
                str(wav_p), temperature=0.0, fp16=False,
                initial_prompt="以下是中英夾雜的繁體中文台灣國語句子。", condition_on_previous_text=False,
            )
            cs_rows.append({"ref": txt, "hyp": tr["text"].strip(), "f0_hz": round(f0, 1)})

        gap = np.zeros(int(0.25 * 24000), dtype=np.float32)
        zh_lufs = measure_bs1770_lufs(np.concatenate([x for w in zh_wavs[:5] for x in (w, gap)]))
        en_lufs = measure_bs1770_lufs(np.concatenate([x for w in en_wavs[:5] for x in (w, gap)]))
        cs_lufs = measure_bs1770_lufs(np.concatenate([x for w in cs_wavs[:5] for x in (w, gap)]))

        rec = {
            "film_path": str(film_path),
            "film_bytes": film_path.stat().st_size,
            "anchor_voice": anchor,
            "zh_n": len(zh_texts),
            "zh_tw_prob_n30": round(float(np.mean(tw_probs)), 4),
            "zh_cer_pct": round(100.0 * zh_ed / max(1, zh_len), 2),
            "zh_f0_median_hz": round(float(np.median(zh_f0)), 1),
            "zh_hf_flat": round(float(np.median(zh_hf)), 4),
            "zh_lufs": round(zh_lufs, 2),
            "zh_peak": round(zh_peak, 4),
            "zh_clips": zh_clips,
            "en_n": len(EN_TEST_SENTENCES),
            "en_wer_pct": round(100.0 * en_ed / max(1, en_len), 2),
            "en_f0_median_hz": round(float(np.median(en_f0)), 1),
            "en_hf_flat": round(float(np.median(en_hf)), 4),
            "en_lufs": round(en_lufs, 2),
            "en_peak": round(en_peak, 4),
            "en_clips": en_clips,
            "f0_gap_hz": round(abs(float(np.median(zh_f0)) - float(np.median(en_f0))), 1),
            "cs_n": len(CS_TEST_SENTENCES),
            "cs_lufs": round(cs_lufs, 2),
            "cs_peak": round(cs_peak, 4),
            "cs_clips": cs_clips,
            "en_samples": en_rows,
            "cs_samples": cs_rows,
        }
        summary["voices"][vname] = rec
        print(json.dumps({k: v for k, v in rec.items() if k not in ("en_samples", "cs_samples")}, ensure_ascii=False, indent=2), flush=True)

    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Saved", args.out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
