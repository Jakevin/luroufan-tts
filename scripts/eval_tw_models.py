#!/usr/bin/env python3
"""Evaluate trained luroufan-tts checkpoints on held-out TW test set and 20-sentence TW eval suite."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from mili_tts.mili_tts_zh.config import Config
from mili_tts.mili_tts_zh.data import AnnotatedDataset
from mili_tts.mili_tts_zh.infer import load as load_model, speak
from mili_tts.mili_tts_zh.losses import WEIGHTS
from mili_tts.mili_tts_zh.text import ZhFrontendClient
from mili_tts.mili_tts_zh.tone_gate import extract_f0_hz
from mili_tts.mili_tts_zh.train import TrainingSystem, read_state, validate

DEFAULT_YOMI = Path("assets_hf/mili-tts/mili-yomi-zh/mili-yomi-zh-q8_0.gguf")
DEFAULT_EVAL_TXT = Path("data/eval_tw_20.txt")


def audio_health(wav: np.ndarray, sr: int) -> dict:
    if wav.size == 0 or not np.isfinite(wav).all():
        return {"finite": False, "dur_s": 0.0, "rms": 0.0, "peak": 0.0, "clip_frac": 1.0, "silence_ratio": 1.0}
    rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    peak = float(np.max(np.abs(wav)))
    clip_frac = float(np.mean(np.abs(wav) >= 0.99))
    win = int(0.025 * sr)
    hop = int(0.010 * sr)
    if len(wav) >= win:
        n = 1 + (len(wav) - win) // hop
        idx = np.arange(win)[None, :] + np.arange(n)[:, None] * hop
        f_rms = np.sqrt(np.mean(wav[idx] ** 2, axis=1) + 1e-12)
        sil = float(np.mean(20.0 * np.log10(f_rms + 1e-12) < -45.0))
    else:
        sil = 0.0
    return {
        "finite": True,
        "dur_s": round(len(wav) / float(sr), 3),
        "rms": round(rms, 4),
        "peak": round(peak, 4),
        "clip_frac": round(clip_frac, 6),
        "silence_ratio": round(sil, 3),
    }


def eval_teacher_test(ckpt_pt: Path, test_jsonl: Path, device: str = "mps") -> dict:
    state = read_state(ckpt_pt, "cpu")
    cfg = Config.from_dict(state["config"])
    sys_mod = TrainingSystem(cfg).to(device)
    sys_mod.load_state_dict(state["system"])
    ds = AnnotatedDataset(test_jsonl, cfg, cache_max_items=256)
    indices = list(range(len(ds)))
    metrics = validate(sys_mod, ds, indices, device, WEIGHTS, batch_size=4, amp=None)
    return {k: round(float(v), 4) for k, v in metrics.items()}


def synthesize_suite(
    model_dir: Path,
    voice: str,
    eval_txt: Path,
    out_dir: Path,
    yomi_gguf: Path | None = None,
    device: str = "cpu",
    seed: int = 0,
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(model_dir, device)
    fe = ZhFrontendClient(yomi_model=yomi_gguf if (yomi_gguf and yomi_gguf.is_file()) else None)
    lines = [ln.strip() for ln in eval_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    results = []
    for i, text in enumerate(lines, 1):
        wav, spoken = speak(model, fe, text, voice=voice, seed=seed + i)
        arr = wav.numpy().astype(np.float32)
        wav_path = out_dir / f"tw_{i:02d}.wav"
        sf.write(wav_path, arr, model.config.sample_rate, subtype="PCM_16")
        h = audio_health(arr, model.config.sample_rate)
        results.append({
            "idx": i,
            "text": text,
            "wav": str(wav_path),
            "n_utts": len(spoken),
            **h,
        })
    return results


def try_accent_detective(wav_paths: list[Path], texts: list[str] | None = None) -> dict | None:
    """Optional Taiwan accent probability check using JacobLinCool/accent-detective."""
    try:
        from huggingface_hub import snapshot_download
        import sys
        repo_dir = Path("assets_hf/accent-detective")
        if not (repo_dir / "model.safetensors").is_file():
            snapshot_download("JacobLinCool/accent-detective", local_dir=str(repo_dir))
        if str(repo_dir.resolve()) not in sys.path:
            sys.path.insert(0, str(repo_dir.resolve()))
        from detective import load as load_detective  # type: ignore

        det = load_detective(device="cpu")
        probs = []
        logits = []
        raw_sample = None
        for idx, p in enumerate(wav_paths):
            txt = texts[idx] if (texts and idx < len(texts)) else None
            res = det.score(str(p), txt) if txt else det.score(str(p))
            if raw_sample is None:
                raw_sample = str(res)
            if isinstance(res, dict):
                pr = float(res.get("taiwan_probability", res.get("probability", res.get("prob", 0.0))))
                lg = float(res.get("taiwan_logit", res.get("logit", 0.0)))
            elif isinstance(res, (int, float)):
                pr = float(res)
                lg = 0.0
            else:
                pr = float(getattr(res, "taiwan_probability", getattr(res, "probability", 0.0)))
                lg = float(getattr(res, "taiwan_logit", getattr(res, "logit", 0.0)))
            probs.append(pr)
            logits.append(lg)
        return {
            "mean_taiwan_probability": round(float(np.mean(probs)), 4),
            "mean_taiwan_logit": round(float(np.mean(logits)), 3),
            "raw_sample": raw_sample,
            "per_clip_prob": [round(x, 4) for x in probs],
        }
    except Exception as err:
        return {"skipped": f"{type(err).__name__}: {err}"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-pt", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--voice", default="luroufan")
    parser.add_argument("--test-jsonl", type=Path, default=Path("data/m2_tw_speaker/annotations/test.jsonl"))
    parser.add_argument("--eval-txt", type=Path, default=DEFAULT_EVAL_TXT)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--yomi", type=Path, default=DEFAULT_YOMI)
    parser.add_argument("--no-yomi", action="store_true")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--skip-accent-detective", action="store_true")
    args = parser.parse_args()

    report: dict = {"model_dir": str(args.model_dir), "voice": args.voice, "yomi": not args.no_yomi}
    if args.ckpt_pt and args.ckpt_pt.is_file() and args.test_jsonl.is_file():
        print(f"Evaluating {args.ckpt_pt} on {args.test_jsonl}...", flush=True)
        report["heldout_test_metrics"] = eval_teacher_test(args.ckpt_pt, args.test_jsonl, device=args.device)
        print("  test metrics:", report["heldout_test_metrics"], flush=True)

    yomi_p = None if args.no_yomi else args.yomi
    print(f"Synthesizing {args.eval_txt} -> {args.out_dir} (yomi={yomi_p})...", flush=True)
    items = synthesize_suite(args.model_dir, args.voice, args.eval_txt, args.out_dir, yomi_gguf=yomi_p, device="cpu")
    report["synth_summary"] = {
        "count": len(items),
        "all_finite": all(x["finite"] for x in items),
        "total_dur_s": round(sum(x["dur_s"] for x in items), 2),
        "mean_rms": round(float(np.mean([x["rms"] for x in items])), 4),
        "max_clip_frac": round(max(x["clip_frac"] for x in items), 6),
        "mean_silence_ratio": round(float(np.mean([x["silence_ratio"] for x in items])), 3),
    }
    report["clips"] = items

    if not args.skip_accent_detective:
        ad = try_accent_detective([Path(x["wav"]) for x in items], [x["text"] for x in items])
        report["accent_detective"] = ad
        print("  accent detective:", {k: v for k, v in (ad or {}).items() if k != "per_clip_prob"}, flush=True)

    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved report to {args.report_json}", flush=True)


if __name__ == "__main__":
    main()
