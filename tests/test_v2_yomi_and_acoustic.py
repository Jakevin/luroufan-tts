"""Unit tests for luroufan-tts v2 (pure chibi-tts + Taiwan-native luroufan-yomi)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import numpy as np
import pytest

from luroufan_tts.acoustic.config import Config
from luroufan_tts.acoustic.export_gguf import Q2_LM_CODEBOOK, q2_lm, read_gguf
from luroufan_tts.acoustic.model import ChibiTTS
from luroufan_tts.acoustic.text import BOS, EOS, LAYOUT, PITCH_VALUES, SYMBOLS, annotation_identity, identity

ROOT = Path(__file__).resolve().parents[1]
YOMI_BIN = ROOT / "target" / "release" / "luroufan-yomi"
YOMI_GGUF = (
    ROOT / "outputs" / "v2" / "luroufan-yomi-v2-q4_1.gguf"
    if (ROOT / "outputs" / "v2" / "luroufan-yomi-v2-q4_1.gguf").is_file()
    else ROOT / "outputs" / "v2" / "luroufan-yomi-q4_1.gguf"
)


def test_zh_layout_matches_chibi_tts_runtime():
    assert LAYOUT == "zh-l1-1"
    assert PITCH_VALUES == 6
    assert len(SYMBOLS) == 72
    assert BOS == "<bos>"
    assert EOS == "<eos>"
    assert identity() == annotation_identity()
    assert identity()["devoice"] == "none"


def test_single_speaker_config_and_model_init():
    cfg_path = ROOT / "data" / "v2_girl" / "config.json"
    cfg = Config.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
    assert cfg.voices == ("luroufan_girl",)
    assert cfg.phase_noise == (0.0,)
    assert cfg.sample_rate == 24000
    assert cfg.hop == 256
    model = ChibiTTS(cfg)
    assert sum(p.numel() for p in model.parameters()) == 4_536_715


def test_q2_lm_codebook_and_quantize_roundtrip():
    rng = np.random.default_rng(42)
    weights = rng.normal(0.0, 0.5, size=(16, 32)).astype(np.float32)
    packed = q2_lm(weights)
    assert packed.dtype.itemsize == 10  # 2 bytes f16 scale + 8 bytes (32 x 2-bit)
    assert len(packed) == 16
    scale = packed["d"].astype(np.float32)[:, None]
    qs = packed["qs"]
    idx = np.empty((16, 32), dtype=np.uint8)
    idx[:, 0::4] = qs & 0x03
    idx[:, 1::4] = (qs >> 2) & 0x03
    idx[:, 2::4] = (qs >> 4) & 0x03
    idx[:, 3::4] = (qs >> 6) & 0x03
    deq = Q2_LM_CODEBOOK[idx] * scale
    rel_rmse = float(np.sqrt(((deq - weights) ** 2).mean()) / np.sqrt((weights ** 2).mean()))
    assert rel_rmse < 0.40


@pytest.mark.skipif(not (YOMI_BIN.is_file() and YOMI_GGUF.is_file()), reason="luroufan-yomi binary or GGUF not built")
def test_yomi_gguf_header_and_taiwan_readings():
    keys, _ = read_gguf(YOMI_GGUF)
    assert keys["general.architecture"] == "luroufan-yomi"
    assert keys["chibi.layout"] == 1

    cases = [
        ("記得把垃圾拿去倒。", "le4 se4"),
        ("今天星期五，我們去研究一下。", "xing1 qi2"),
        ("今天星期五，我們去研究一下。", "yan2 jiu4"),
        ("這朵花兒很好玩兒。", "er2"),
        ("一瓶NT$35元，距離5km，氣溫28℃。", "xin1 tai2 bi4"),
        ("一瓶NT$35元，距離5km，氣溫28℃。", "gong1 li3"),
        ("一瓶NT$35元，距離5km，氣溫28℃。", "she4 shi4"),
        ("手機打0912-345-678。", "ling2 jiu3 yi1 er4"),
        ("我們去西門町逛街。", "xi1 men2 ding1"),
        ("記得把垃圾拿去倒。", "na2 qu4 dao4"),
        ("我和你一起去。", "wo3 han4 ni3"),
        ("下午兩點在台北101見面。", "tai2 bei3 yi1 ling2 yi1"),
    ]
    for text, expected in cases:
        out = subprocess.run(
            [str(YOMI_BIN), "--yomi", str(YOMI_GGUF), "--text", text],
            capture_output=True, text=True, check=True,
        )
        sents = json.loads(out.stdout)
        joined = " ".join(" ".join(s["pinyin"]) for s in sents)
        assert expected in joined, f"{text!r} -> {joined!r} missing {expected!r}"
        assert "r5" not in joined, f"Unexpected erhua r5 in {joined!r}"
        for s in sents:
            assert s["symbols"][0] == "<bos>"
            assert s["symbols"][-1] == "<eos>"
            assert len(s["symbols"]) == len(s["tones"])
