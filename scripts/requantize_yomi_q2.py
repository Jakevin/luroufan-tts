#!/usr/bin/env python3
"""Requantize mili-yomi-zh Q8_0 GGUF into Q2_LM (2-bit Lloyd-Max) and Q2_MIXED variants."""
from __future__ import annotations

import argparse
from pathlib import Path
import struct

import numpy as np

from mili_tts.mili_tts_zh.export_gguf import (
    ALIGNMENT,
    BLOCK,
    Q8_0_BLOCK,
    q2_lm,
    q4_1,
    read_gguf,
)

STRING, ARRAY = 8, 9
SCALAR_CODES = {
    0: "u8",
    1: "i8",
    2: "u16",
    3: "i16",
    4: "u32",
    5: "i32",
    6: "f32",
    7: "bool",
    10: "u64",
    11: "i64",
    12: "f64",
}
SCALAR_FMTS = {
    "u8": (0, "<B"),
    "i8": (1, "<b"),
    "u16": (2, "<H"),
    "i16": (3, "<h"),
    "u32": (4, "<I"),
    "i32": (5, "<i"),
    "f32": (6, "<f"),
    "bool": (7, "<?"),
    "u64": (10, "<Q"),
    "i64": (11, "<q"),
    "f64": (12, "<d"),
}
KIND_CODES = {"f32": 0, "f16": 1, "q4": 3, "q8": 8, "q2": 128}


def read_gguf_typed(path: Path) -> tuple[list[tuple[str, int, object]], dict[str, tuple[list[int], str, bytes]]]:
    """Read GGUF preserving exact key order and raw value type codes."""
    data = path.read_bytes()
    at = 0

    def take(fmt: str):
        nonlocal at
        (v,) = struct.unpack_from(fmt, data, at)
        at += struct.calcsize(fmt)
        return v

    def string() -> str:
        n = take("<Q")
        nonlocal at
        s = data[at : at + n].decode("utf-8")
        at += n
        return s

    def value(code: int):
        if code == STRING:
            return string()
        if code == ARRAY:
            inner = take("<I")
            n = take("<Q")
            return (inner, [value(inner) for _ in range(n)])
        fmt = SCALAR_FMTS[SCALAR_CODES[code]][1]
        return take(fmt)

    if data[:4] != b"GGUF":
        raise ValueError(f"{path} is not a GGUF file")
    at = 4
    _ver, count, nkeys = take("<I"), take("<Q"), take("<Q")
    keys: list[tuple[str, int, object]] = []
    alignment = ALIGNMENT
    for _ in range(nkeys):
        k = string()
        vcode = take("<I")
        val = value(vcode)
        if k == "general.alignment" and isinstance(val, int):
            alignment = val
        keys.append((k, vcode, val))

    names = {v: k for k, v in KIND_CODES.items()}
    infos = []
    for _ in range(count):
        name = string()
        dims = take("<I")
        shape = [take("<Q") for _ in range(dims)][::-1]
        kcode = take("<I")
        off = take("<Q")
        infos.append((name, shape, names[kcode], off))

    start = at + (-at) % alignment
    tensors: dict[str, tuple[list[int], str, bytes]] = {}
    for name, shape, kind, off in infos:
        n = int(np.prod(shape))
        size = {"f32": 4 * n, "f16": 2 * n, "q8": 34 * n // 32, "q4": 20 * n // 32, "q2": 10 * n // 32}[kind]
        tensors[name] = (shape, kind, data[start + off : start + off + size])
    return keys, tensors


def _pack_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_value(code: int, val: object) -> bytes:
    if code == STRING:
        return struct.pack("<I", STRING) + _pack_string(str(val))
    if code == ARRAY:
        inner, items = val  # type: ignore[misc]
        if inner == STRING:
            body = b"".join(_pack_string(str(x)) for x in items)
        else:
            fmt = SCALAR_FMTS[SCALAR_CODES[inner]][1]
            body = b"".join(struct.pack(fmt, x) for x in items)
        return struct.pack("<I", ARRAY) + struct.pack("<IQ", inner, len(items)) + body
    fmt = SCALAR_FMTS[SCALAR_CODES[code]][1]
    return struct.pack("<I", code) + struct.pack(fmt, val)


def dequant_q8_0(raw: bytes, shape: list[int]) -> np.ndarray:
    blocks = np.frombuffer(raw, dtype=Q8_0_BLOCK)
    scale = blocks["d"].astype(np.float32)[:, None]
    vals = blocks["qs"].astype(np.float32) * scale
    return vals.reshape(shape)


def write_requantized(
    src_path: Path,
    out_path: Path,
    mode: str,
) -> int:
    keys, tensors = read_gguf_typed(src_path)
    out_keys: list[tuple[str, int, object]] = []
    alignment = ALIGNMENT
    for k, vcode, val in keys:
        if k == "general.alignment" and isinstance(val, int):
            alignment = val
        if k == "general.file_type":
            val = KIND_CODES["q2"]
        out_keys.append((k, vcode, val))

    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(out_keys)))
    for k, vcode, val in out_keys:
        header += _pack_string(k) + _pack_value(vcode, val)

    offset = 0
    payload = bytearray()
    for name, (shape, kind, raw) in tensors.items():
        if kind == "q8":
            arr = dequant_q8_0(raw, shape)
            if arr.size % BLOCK != 0:
                raise ValueError(f"{name}: size {arr.size} not divisible by {BLOCK}")
            if mode == "q2_lm":
                new_kind = "q2"
                new_raw = q2_lm(arr).tobytes()
            elif mode == "q2_mixed":
                # Keep embeddings & output classifier heads at Q4_1; quantize Transformer encoder to Q2_LM.
                if name.startswith(("embed.", "pinyin_head.", "break_head.")):
                    new_kind = "q4"
                    new_raw = q4_1(arr).tobytes()
                else:
                    new_kind = "q2"
                    new_raw = q2_lm(arr).tobytes()
            else:
                raise ValueError(f"Unsupported mode: {mode}")
        else:
            new_kind = kind
            new_raw = raw

        header += _pack_string(name)
        header += struct.pack("<I", len(shape))
        for dim in reversed(shape):
            header += struct.pack("<Q", dim)
        header += struct.pack("<IQ", KIND_CODES[new_kind], offset)
        pad = (-len(new_raw)) % alignment
        payload += new_raw + b"\x00" * pad
        offset += len(new_raw) + pad

    header_pad = (-len(header)) % alignment
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(header) + b"\x00" * header_pad + bytes(payload))

    # Sanity read back via export_gguf.read_gguf
    rk, rt = read_gguf(out_path)
    assert rk["general.architecture"] == "mili-yomi-zh"
    assert len(rt) == len(tensors)
    return out_path.stat().st_size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src",
        type=Path,
        default=Path("assets_hf/mili-tts/mili-yomi-zh/mili-yomi-zh-q8_0.gguf"),
    )
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = ap.parse_args()

    for mode, fname in [
        ("q2_lm", "mili-yomi-zh-q2_lm.gguf"),
        ("q2_mixed", "mili-yomi-zh-q2_mixed.gguf"),
    ]:
        out = args.out_dir / fname
        size = write_requantized(args.src, out, mode)
        print(f"{out}: {size:,} bytes ({size / 1048576:.3f} MiB)")


if __name__ == "__main__":
    main()
