"""Dequantize any layout-2 `chibi-tts` GGUF (`f32`/`f16`/`q8`/`q4`/`q2`) into an exact FP32 `ChibiTTS`."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import Config
from .export_gguf import (
    ARCH,
    BLOCK,
    CONVOLUTIONS,
    Q2_LM_BLOCK,
    Q2_LM_CODEBOOK,
    Q4_1_BLOCK,
    Q8_0_BLOCK,
    read_gguf,
)
from .model import ChibiTTS


def dequant_tensor(name: str, shape: list[int], kind: str, raw: bytes) -> np.ndarray:
    """Decode one GGUF tensor back to PyTorch's FP32 layout."""
    if kind == "f32":
        arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    elif kind == "f16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape).copy()
    elif kind == "q8":
        blks = np.frombuffer(raw, dtype=Q8_0_BLOCK)
        arr = (blks["d"].astype(np.float32)[:, None] * blks["qs"].astype(np.float32)).reshape(shape).copy()
    elif kind == "q4":
        blks = np.frombuffer(raw, dtype=Q4_1_BLOCK)
        d = blks["d"].astype(np.float32)[:, None]
        m = blks["m"].astype(np.float32)[:, None]
        qs = blks["qs"]
        vals = np.empty((len(blks), BLOCK), dtype=np.float32)
        vals[:, :16] = (qs & 15).astype(np.float32) * d + m
        vals[:, 16:] = (qs >> 4).astype(np.float32) * d + m
        arr = vals.reshape(shape).copy()
    elif kind == "q2":
        blks = np.frombuffer(raw, dtype=Q2_LM_BLOCK)
        d = blks["d"].astype(np.float32)[:, None]
        qs = blks["qs"]
        idx = np.empty((len(blks), BLOCK), dtype=np.uint8)
        idx[:, 0::4] = qs & 3
        idx[:, 1::4] = (qs >> 2) & 3
        idx[:, 2::4] = (qs >> 4) & 3
        idx[:, 3::4] = (qs >> 6) & 3
        arr = (Q2_LM_CODEBOOK[idx] * d).reshape(shape).copy()
    else:
        raise ValueError(f"unsupported GGUF tensor kind {kind!r} for {name}")

    if name in CONVOLUTIONS:
        arr = np.ascontiguousarray(arr.reshape(shape[0], 3, -1).transpose(0, 2, 1))
    elif name.endswith("depthwise.weight") and arr.ndim == 2:
        arr = np.ascontiguousarray(arr[:, None, :])
    return arr


def config_from_gguf_keys(keys: dict[str, Any], base_cfg: Config | None = None) -> Config:
    d = base_cfg.to_dict() if base_cfg is not None else Config(voices=tuple(keys[f"{ARCH}.voices"])).to_dict()
    for k in (
        "sample_rate",
        "hop",
        "f0_min",
        "f0_max",
        "pitch_reference_hz",
        "channels",
        "heads",
        "feedforward",
        "kernel",
        "encoder_layers",
        "prosody_layers",
        "acoustic_layers",
        "predictor_channels",
        "synth_fft",
        "synth_hop",
        "noise_fft",
        "noise_hop",
        "cep_causal",
        "cep_anti",
        "noise_cep",
        "harmonic_limit",
        "phase_noise_start",
        "phase_noise_full",
        "phase_noise_smooth",
        "max_tokens",
        "max_frames",
    ):
        fk = f"{ARCH}.{k}"
        if fk in keys:
            d[k] = keys[fk]
    d["voices"] = tuple(keys[f"{ARCH}.voices"])
    d["phase_noise"] = tuple(float(x) for x in keys[f"{ARCH}.phase_noise"])
    return Config.from_dict(d)


def load_gguf_as_chibi(
    gguf_path: Path | str,
    device: str = "cpu",
    base_cfg: Config | None = None,
) -> tuple[ChibiTTS, dict[str, Any]]:
    """Load any layout-2 GGUF (`f32`/`f16`/`q8`/`q4`/`q2`) directly into a `ChibiTTS` module."""
    from .bilingual import ZH_EN_LAYOUT

    keys, tensors = read_gguf(Path(gguf_path))
    cfg = config_from_gguf_keys(keys, base_cfg=base_cfg)
    input_layout = str(keys.get(f"{ARCH}.input.layout", "zh-l1-1"))
    if len(keys.get(f"{ARCH}.input.symbols", [])) == 111:
        input_layout = ZH_EN_LAYOUT
    model = ChibiTTS(cfg, input_layout=input_layout).to(device)
    sd = {
        name: torch.from_numpy(dequant_tensor(name, shape, kind, raw))
        for name, (shape, kind, raw) in tensors.items()
    }
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, keys
