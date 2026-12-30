"""Export `luroufan-yomi` checkpoint to layout-1 GGUF v3 (f32, f16, q8, q4, q2)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct

import numpy as np
import torch

from .model import LuroufanYomi, LuroufanYomiConfig

ARCH = "luroufan-yomi"
LAYOUT = 1
ALIGNMENT = 32
BLOCK = 32

KINDS = {"f32": 0, "f16": 1, "q4": 3, "q8": 8, "q2": 128}
FILE_TYPES = {"f32": 0, "f16": 1, "q4": 3, "q8": 7, "q2": 128, "q2_mixed": 128}
SCALARS = {"u32": (4, "<I"), "f32": (6, "<f")}
STRING, ARRAY = 8, 9

Q8_0_BLOCK = np.dtype([("d", "<f2"), ("qs", "i1", BLOCK)])
Q4_1_BLOCK = np.dtype([("d", "<f2"), ("m", "<f2"), ("qs", "u1", BLOCK // 2)])
Q2_LM_BLOCK = np.dtype([("d", "<f2"), ("qs", "u1", BLOCK // 4)])
Q2_LM_CODEBOOK = np.array([-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=np.float32)


def q8_0(array: np.ndarray) -> np.ndarray:
    blocks = np.asarray(array, np.float32).reshape(-1, BLOCK)
    out = np.zeros(len(blocks), Q8_0_BLOCK)
    out["d"] = np.abs(blocks).max(1) / 127.0
    step = out["d"].astype(np.float32)[:, None]
    out["qs"] = np.where(step > 0, np.round(blocks / np.where(step > 0, step, 1.0)), 0).clip(-127, 127)
    return out


def q4_1(array: np.ndarray) -> np.ndarray:
    blocks = np.asarray(array, np.float32).reshape(-1, BLOCK)
    low, high = blocks.min(1), blocks.max(1)
    middle, half = (high + low) / 2.0, (high - low) / 2.0
    best_err, best = None, None
    for keep in np.linspace(1.0, 0.5, 11):
        minimum = (middle - half * keep).astype(np.float16)
        step = (2.0 * half * keep / 15.0).astype(np.float16)
        wm, ws = minimum.astype(np.float32)[:, None], step.astype(np.float32)[:, None]
        q = np.clip(np.round((blocks - wm) / np.where(ws > 0, ws, 1.0)), 0, 15).astype(np.uint8)
        err = ((wm + q * ws - blocks) ** 2).sum(1)
        if best is None:
            best_err, best = err, (minimum, step, q)
        else:
            b = err < best_err
            best_err = np.where(b, err, best_err)
            best = (np.where(b, minimum, best[0]), np.where(b, step, best[1]), np.where(b[:, None], q, best[2]))
    minimum, step, q = best
    out = np.zeros(len(blocks), Q4_1_BLOCK)
    out["d"], out["m"] = step, minimum
    out["qs"] = q[:, :16] | (q[:, 16:] << 4)
    return out


def q2_lm(array: np.ndarray) -> np.ndarray:
    blocks = np.asarray(array, np.float32).reshape(-1, BLOCK)
    scale = np.sqrt((blocks ** 2).mean(1)).astype(np.float16).astype(np.float32)[:, None]
    for _ in range(4):
        idx = np.abs(blocks[:, :, None] - (Q2_LM_CODEBOOK[None, None, :] * scale[:, :, None])).argmin(2)
        c = Q2_LM_CODEBOOK[idx]
        denom = (c ** 2).sum(1)
        scale = np.where(denom > 0, (blocks * c).sum(1) / np.where(denom > 0, denom, 1.0), 0.0).astype(np.float16).astype(np.float32)[:, None]
    idx = np.abs(blocks[:, :, None] - (Q2_LM_CODEBOOK[None, None, :] * scale[:, :, None])).argmin(2).astype(np.uint8)
    out = np.zeros(len(blocks), Q2_LM_BLOCK)
    out["d"] = scale[:, 0].astype(np.float16)
    out["qs"] = idx[:, 0::4] | (idx[:, 1::4] << 2) | (idx[:, 2::4] << 4) | (idx[:, 3::4] << 6)
    return out


def _string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _value(kind: str, value) -> bytes:
    if kind == "str":
        return struct.pack("<I", STRING) + _string(value)
    if kind.startswith("["):
        inner = kind[1:-1]
        if inner == "str":
            return struct.pack("<I", ARRAY) + struct.pack("<IQ", STRING, len(value)) + b"".join(_string(v) for v in value)
        code, fmt = SCALARS[inner]
        return struct.pack("<I", ARRAY) + struct.pack("<IQ", code, len(value)) + b"".join(struct.pack(fmt, v) for v in value)
    code, fmt = SCALARS[kind]
    return struct.pack("<I", code) + struct.pack(fmt, value)


def export_yomi_gguf(ckpt_path: Path, vocab_path: Path, out_path: Path, quant: str = "q4") -> int:
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = LuroufanYomiConfig(**ckpt["config"])
    model = LuroufanYomi(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    keys = [
        ("general.architecture", "str", ARCH),
        ("general.alignment", "u32", ALIGNMENT),
        ("general.file_type", "u32", FILE_TYPES[quant]),
        ("chibi.layout", "u32", LAYOUT),
        (f"{ARCH}.emb", "u32", cfg.emb_dim),
        (f"{ARCH}.d", "u32", cfg.d_model),
        (f"{ARCH}.layers", "u32", cfg.layers),
        (f"{ARCH}.ff", "u32", cfg.ff_dim),
        (f"{ARCH}.heads", "u32", cfg.heads),
        (f"{ARCH}.max_chars", "u32", cfg.max_chars),
        (f"{ARCH}.layer_norm_eps", "f32", cfg.layer_norm_eps),
        (f"{ARCH}.rope_base", "f32", cfg.rope_base),
        (f"{ARCH}.chars", "[str]", vocab["chars"]),
        (f"{ARCH}.syllables", "[str]", vocab["base_syllables"]),
    ]

    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(model.state_dict()), len(keys)))
    for k, kind, val in keys:
        header += _string(k) + _value(kind, val)

    offset = 0
    payload = bytearray()
    q_fn = {"q8": q8_0, "q4": q4_1, "q2": q2_lm}
    for name, t in model.state_dict().items():
        arr = np.ascontiguousarray(t.detach().cpu().numpy().astype(np.float32))
        if arr.ndim == 1 or name.startswith(("tone_head.", "break_head.")) or (arr.shape[-1] % BLOCK != 0):
            kind = "f32"
            raw = arr.astype("<f4").tobytes()
        elif quant == "f32":
            kind = "f32"
            raw = arr.astype("<f4").tobytes()
        elif quant == "f16":
            kind = "f16"
            raw = arr.astype("<f2").tobytes()
        elif quant == "q2_mixed":
            kind = "q4" if name in ("char_emb.weight", "syl_head.weight") else "q2"
            raw = q_fn[kind](arr).tobytes()
        else:
            kind = quant
            raw = q_fn[kind](arr).tobytes()
        header += _string(name) + struct.pack("<I", arr.ndim)
        for dim in reversed(arr.shape):
            header += struct.pack("<Q", dim)
        header += struct.pack("<IQ", KINDS[kind], offset)
        pad = (-len(raw)) % ALIGNMENT
        payload += raw + b"\x00" * pad
        offset += len(raw) + pad

    header_pad = (-len(header)) % ALIGNMENT
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(header) + b"\x00" * header_pad + bytes(payload))
    return out_path.stat().st_size


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export luroufan-yomi checkpoint to GGUF v3.")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quant", choices=["f32", "f16", "q8", "q4", "q2", "q2_mixed"], default="q4")
    args = ap.parse_args(argv)
    sz = export_yomi_gguf(args.ckpt, args.vocab, args.out, quant=args.quant)
    print(f"Exported {args.out}: {sz:,} bytes ({sz / 1048576:.3f} MiB, quant={args.quant})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
