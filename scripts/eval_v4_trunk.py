#!/usr/bin/env python3
"""End-to-end ZH / EN / Taiwan Code-Switching audit for a `v4` bilingual trunk checkpoint."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import opencc
import soundfile as sf
import torch
from safetensors.numpy import load_file

from luroufan_tts.acoustic.bilingual import ZH_EN_LAYOUT, ZH_EN_SYMBOL_TO_ID
from luroufan_tts.acoustic.config import read as read_ckpt
from luroufan_tts.acoustic.model import ChibiTTS

ROOT = Path(__file__).resolve().parent.parent
CC = opencc.OpenCC("t2s")
DIGIT_MAP = str.maketrans("0123456789", "零一二三四五六七八九")
PUNCT_RE = re.compile(r"[\s，。！？、；：「」『』（）()《》〈〉,.!?;:\"'`~·\-—–…℃°$%]+")

EN_TEST_SENTENCES = [
    "Good morning, welcome to the live demo of our browser speech synthesizer.",
    "We trained a compact bilingual model on Taiwan Mandarin and clean English speech.",
    "Please check the Wi-Fi connection before joining the afternoon meeting.",
    "The quick brown fox jumps over the lazy dog near the quiet river.",
    "Artificial intelligence runs locally inside your web browser with zero server calls.",
    "Could you send me the updated PDF report by five thirty this evening?",
    "This tiny acoustic model weighs less than two megabytes after quantization.",
    "Our engineers tested every single voice across desktop and mobile devices.",
    "Remember to turn off the lights when you leave the office tonight.",
    "Thank you for listening to the new bilingual prototype.",
]

CS_TEST_SENTENCES = [
    "今天下午兩點有 AI meeting，記得開 Wi-Fi 測試 live demo！",
    "這支 browser TTS 只有 3.3 MB，完全在 Chrome 裡面離線跑。",
    "麻煩幫我把這份 PDF report 寄到我的 Gmail，謝謝！",
    "我們周末去台北 101 逛街，順便喝一杯 iced latte。",
    "這個 checkpoint 已經用 Q2_QAT 壓縮完成，音質跟 FP32 差不多。",
    "明天早上九點半要 review PR，請大家先 pull 最新的 main branch。",
    "在 Apple M4 Pro 上面跑 WebAssembly，速度可以超過 70 倍 realtime。",
    "晚上想吃滷肉飯配鹹酥雞，還是改吃 Burger King 呢？",
]


def normalize_zh(s: str) -> str:
    s = CC.convert(s.strip()).lower()
    s = s.replace("nt$", "新台币").replace("cm", "公分").replace("kg", "公斤").replace("℃", "度")
    s = s.translate(DIGIT_MAP).replace("么", "一").replace("两", "二")
    return PUNCT_RE.sub("", s)


def normalize_en(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9'\s]", " ", s.lower())).strip()


def lev(a, b) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1]


def bilingual_read(texts: list[str]) -> list[dict]:
    payload = "\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in texts) + "\n"
    proc = subprocess.run(
        [str(ROOT / "target/release/luroufan-yomi"), "--yomi", str(ROOT / "outputs/v2/luroufan-yomi-v2-q4_1.gguf"), "--bilingual", "--batch-jsonl"],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
    )
    return [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]


@torch.no_grad()
def synth_one(model: ChibiTTS, fe_out: dict, voice_id: int, device: str, speed: float | None = None) -> np.ndarray:
    syms = fe_out["symbols"]
    tones = fe_out["tones"]
    ids = torch.tensor([[ZH_EN_SYMBOL_TO_ID[s] for s in syms]], dtype=torch.long, device=device)
    st = torch.tensor([tones], dtype=torch.long, device=device)
    lens = torch.tensor([len(syms)], dtype=torch.long, device=device)
    v = torch.tensor([voice_id], dtype=torch.long, device=device)
    spd = float(speed if speed is not None else fe_out.get("default_speed", 0.98))
    h, m = model.encode(ids, st, lens, v)
    durs = model.predict_durations(h, m, ids, speed=spd)
    frames, fm, fl = model.expand(h, durs, m, v)
    ph, pr = model.predict_prosody(frames, fm)
    cond = model.hard_prosody(pr.float()).to(ph.dtype)
    ac = model.decode(ph, cond, fm)
    f0 = model.frequency(cond[..., 0])
    torch.manual_seed(42)
    wave = model.vocoder(ac, f0, fl)
    n = int(fl[0].item()) * model.config.hop
    return wave[0, :n].float().cpu().numpy()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("outputs/v4/trunk_audit"))
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()

    cfg, _card = read_ckpt(args.ckpt)
    model = ChibiTTS(cfg, input_layout=ZH_EN_LAYOUT).to(args.device)
    model.load_state_dict({k: torch.from_numpy(v) for k, v in load_file(str(args.ckpt / "model.safetensors")).items()})
    model.eval()

    ev_zh = [ln.strip() for ln in (ROOT / "data/eval_tw_20.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    rv_zh = [ln.strip() for ln in (ROOT / "data/eval_tw_pronunciation_review.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    zh_texts = ev_zh + rv_zh

    zh_fes = bilingual_read(zh_texts)
    en_fes = bilingual_read(EN_TEST_SENTENCES)
    cs_fes = bilingual_read(CS_TEST_SENTENCES)

    voices_to_check = [("luroufan_girl", cfg.voices.index("luroufan_girl")), ("tw_spk_02", cfg.voices.index("tw_spk_02"))]
    if "en_spk_01" in cfg.voices:
        voices_to_check.append(("en_spk_01", cfg.voices.index("en_spk_01")))

    args.out.mkdir(parents=True, exist_ok=True)
    for vname, vid in voices_to_check:
        vdir = args.out / vname
        vdir.mkdir(exist_ok=True)
        for tag, texts, fes in (("zh", zh_texts, zh_fes), ("en", EN_TEST_SENTENCES, en_fes), ("cs", CS_TEST_SENTENCES, cs_fes)):
            for i, fe in enumerate(fes):
                w = synth_one(model, fe, vid, args.device)
                sf.write(str(vdir / f"{tag}_{i:02d}.wav"), np.clip(w, -1.0, 1.0), cfg.sample_rate)

    # Score with Accent Detective (ZH) + Whisper large-v3-turbo (ZH CER / EN WER / CS samples)
    sys.path.insert(0, str((ROOT / "assets_hf/accent-detective").resolve()))
    from detective import load as load_detective
    import whisper

    det = load_detective(device="cpu")
    wmodel = whisper.load_model("turbo", device="cpu")

    summary: dict = {"ckpt": str(args.ckpt), "voices": {}}
    for vname, _vid in voices_to_check:
        vdir = args.out / vname
        # ZH Accent + CER
        tw_probs = []
        zh_ed = zh_len = zh_clip = 0
        for i, txt in enumerate(zh_texts):
            wp = str(vdir / f"zh_{i:02d}.wav")
            w, _sr = sf.read(wp, dtype="float32")
            zh_clip += int(np.sum(np.abs(w) >= 0.99))
            r = det.score(wp, txt)
            tw_probs.append(float(r.get("taiwan_probability", r.get("probability", 0.0)) if isinstance(r, dict) else r))
            tr = wmodel.transcribe(wp, language="zh", temperature=0.0, fp16=False, initial_prompt="以下是繁體中文台灣國語句子。", condition_on_previous_text=False)
            ref, hyp = normalize_zh(txt), normalize_zh(tr["text"])
            zh_ed += lev(ref, hyp)
            zh_len += len(ref)
        # EN WER
        en_ed = en_len = en_clip = 0
        for i, txt in enumerate(EN_TEST_SENTENCES):
            wp = str(vdir / f"en_{i:02d}.wav")
            w, _sr = sf.read(wp, dtype="float32")
            en_clip += int(np.sum(np.abs(w) >= 0.99))
            tr = wmodel.transcribe(wp, language="en", temperature=0.0, fp16=False, condition_on_previous_text=False)
            rw, hw = normalize_en(txt).split(), normalize_en(tr["text"]).split()
            en_ed += lev(rw, hw)
            en_len += len(rw)
        # CS samples
        cs_hyps = []
        cs_clip = 0
        for i, txt in enumerate(CS_TEST_SENTENCES):
            wp = str(vdir / f"cs_{i:02d}.wav")
            w, _sr = sf.read(wp, dtype="float32")
            cs_clip += int(np.sum(np.abs(w) >= 0.99))
            tr = wmodel.transcribe(wp, temperature=0.0, fp16=False, initial_prompt="以下是中英夾雜的繁體中文台灣國語句子。", condition_on_previous_text=False)
            cs_hyps.append({"ref": txt, "hyp": tr["text"].strip()})

        summary["voices"][vname] = {
            "zh_tw_prob_n30": round(float(np.mean(tw_probs)), 4),
            "zh_cer_pct": round(100.0 * zh_ed / max(1, zh_len), 2),
            "zh_clip": zh_clip,
            "en_wer_pct": round(100.0 * en_ed / max(1, en_len), 2),
            "en_clip": en_clip,
            "cs_clip": cs_clip,
            "cs_samples": cs_hyps[:4],
        }
        print(f"[{vname}] ZH tw_prob={summary['voices'][vname]['zh_tw_prob_n30']:.4f} CER={summary['voices'][vname]['zh_cer_pct']:.2f}% clip={zh_clip} | EN WER={summary['voices'][vname]['en_wer_pct']:.2f}% clip={en_clip} | CS clip={cs_clip}", flush=True)

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Saved", args.out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
