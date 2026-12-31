"""Bilingual `zh-en-l1-1` input specification (111 symbols, 9 tone/stress values),
pure-Rust `en-frontend` client, MFA `english_us_arpa` helpers, and warm-start weight expander.
"""
from __future__ import annotations

import json
import os
import subprocess
import zipfile
from pathlib import Path
from typing import Iterable

import torch

from . import text as zh_text

ZH_EN_LAYOUT = "zh-en-l1-1"
ZH_EN_DEVOICE = "none"
ZH_EN_PITCH_VALUES = 9
ZH_EN_EN_STRESS_OFFSET = 5

EN_CONSONANTS = (
    "B", "CH", "D", "DH", "F", "G", "HH", "JH",
    "K", "L", "M", "N", "NG", "P", "R", "S",
    "SH", "T", "TH", "V", "W", "Y", "Z", "ZH",
)
EN_VOWELS = (
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER",
    "EY", "IH", "IY", "OW", "OY", "UH", "UW",
)
EN_PHONES = EN_CONSONANTS + EN_VOWELS
EN_VOWEL_SET = frozenset(EN_VOWELS)
EN_CONSONANT_SET = frozenset(EN_CONSONANTS)
EN_PHONE_SET = frozenset(EN_PHONES)

ZH_EN_SYMBOLS = zh_text.SYMBOLS + EN_PHONES
ZH_EN_NOT_PHONES = (zh_text.PAD, zh_text.BOS, zh_text.EOS, zh_text.SP) + zh_text.PUNCTUATION
ZH_EN_VOWELS = zh_text.FINALS + EN_VOWELS
ZH_EN_SYMBOL_TO_ID = {s: i for i, s in enumerate(ZH_EN_SYMBOLS)}
ZH_EN_PHONE_IDS = frozenset(ZH_EN_SYMBOL_TO_ID[p] for p in (zh_text.PHONES + EN_PHONES)) | {
    ZH_EN_SYMBOL_TO_ID[zh_text.UNK]
}
ZH_EN_VOWEL_IDS = frozenset(ZH_EN_SYMBOL_TO_ID[v] for v in ZH_EN_VOWELS)

assert len(ZH_EN_SYMBOLS) == 111
assert len(set(ZH_EN_SYMBOLS)) == 111
assert ZH_EN_SYMBOLS[:72] == zh_text.SYMBOLS
assert len(ZH_EN_VOWELS) == 53
assert len(ZH_EN_NOT_PHONES) == 12


def zh_en_identity() -> dict:
    """Checkpoint & annotation input identity for bilingual `zh-en-l1-1`."""
    return {
        "layout": ZH_EN_LAYOUT,
        "devoice": ZH_EN_DEVOICE,
        "symbols": list(ZH_EN_SYMBOLS),
        "pitch_values": ZH_EN_PITCH_VALUES,
    }


def is_zh_en_identity(ident: dict | None) -> bool:
    if not isinstance(ident, dict):
        return False
    return (
        ident.get("layout") == ZH_EN_LAYOUT
        and ident.get("devoice") == ZH_EN_DEVOICE
        and ident.get("pitch_values") == ZH_EN_PITCH_VALUES
        and ident.get("symbols") == list(ZH_EN_SYMBOLS)
    )


def default_en_frontend_bin() -> Path:
    env = os.environ.get("LUROUFAN_EN_FRONTEND_BIN")
    if env:
        return Path(env)
    return Path("target/release/en-frontend")


class EnFrontendClient:
    """Invokes the pure-Rust `target/release/en-frontend` binary."""

    def __init__(self, binary: Path | None = None) -> None:
        self.binary = Path(binary) if binary else default_en_frontend_bin()
        if not self.binary.is_file():
            raise FileNotFoundError(
                f"en-frontend binary not found: {self.binary}. Build with: cargo build --release -p en_frontend"
            )

    def batch(self, texts: list[str]) -> list[dict]:
        payload = "\n".join(json.dumps({"id": i, "text": t}, ensure_ascii=False) for i, t in enumerate(texts)) + "\n"
        proc = subprocess.run(
            [str(self.binary), "--batch-jsonl"],
            input=payload,
            capture_output=True,
            text=True,
            check=True,
        )
        return [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]


def to_arpa_phone(sym: str, stress: int) -> str:
    """Convert an `en-l1-1` `(symbol, stress 0..3)` pair into an MFA `english_us_arpa` phone."""
    st = int(stress)
    if sym in EN_VOWEL_SET:
        if st not in (1, 2, 3):
            raise ValueError(f"vowel {sym!r} requires stress in (1,2,3), got {st}")
        return f"{sym}{st - 1}"
    if sym in EN_CONSONANT_SET:
        if st != 0:
            raise ValueError(f"consonant {sym!r} requires stress 0, got {st}")
        return sym
    raise ValueError(f"not an ARPAbet phone: {sym!r}")


def parse_arpa_phone(arpa: str) -> tuple[str, int]:
    """Parse an MFA `english_us_arpa` phone into `(symbol, zh_en_stress)` (vowels shifted +5 -> 6..8)."""
    if not arpa:
        raise ValueError("empty ARPA phone")
    if arpa[-1] in ("0", "1", "2"):
        base = arpa[:-1]
        if base not in EN_VOWEL_SET:
            raise ValueError(f"unknown ARPA vowel: {arpa!r}")
        return base, int(arpa[-1]) + 1 + ZH_EN_EN_STRESS_OFFSET
    if arpa in EN_CONSONANT_SET:
        return arpa, 0
    raise ValueError(f"unknown ARPA phone: {arpa!r}")


def extract_en_words(symbols: list[str], stress: list[int]) -> list[tuple[str, list[tuple[str, int]]]]:
    """Split an `en-l1-1` output into MFA words: `[(mfa_word_key, [(sym, arpa_stress), ...]), ...]`."""
    words: list[tuple[str, list[tuple[str, int]]]] = []
    cur: list[tuple[str, int]] = []
    for sym, st in zip(symbols, stress):
        if sym in EN_PHONE_SET:
            cur.append((sym, int(st)))
        elif sym in ("#1", "#2", ",", ".", "?", "!", "—", "…", "<eos>", "<sp>"):
            if cur:
                mfa_phones = [to_arpa_phone(s, st2) for s, st2 in cur]
                key = "w_" + "_".join(mfa_phones)
                words.append((key, cur))
                cur = []
    if cur:
        mfa_phones = [to_arpa_phone(s, st2) for s, st2 in cur]
        words.append(("w_" + "_".join(mfa_phones), cur))
    return words


def load_mfa_en_phones(mfa_model_zip: Path) -> set[str]:
    """Inspect supported phone inventory inside `english_us_arpa.zip` if present."""
    if not mfa_model_zip.is_file():
        return set()
    with zipfile.ZipFile(mfa_model_zip) as zf:
        for name in zf.namelist():
            if name.endswith("meta.json"):
                meta = json.loads(zf.read(name).decode("utf-8"))
                return set(meta.get("phones", []))
    return set()


def build_en_l1_mfa_dict(
    mfa_model_zip: Path,
    out_dict: Path,
    word_entries: Iterable[tuple[str, list[tuple[str, int]]]],
) -> int:
    """Write a deterministic zero-OOV MFA pronunciation dictionary for `english_us_arpa`."""
    supported = load_mfa_en_phones(mfa_model_zip)
    seen: dict[str, str] = {}
    for key, phones in word_entries:
        if key in seen:
            continue
        arpa_seq = []
        for s, st in phones:
            p = to_arpa_phone(s, st)
            if supported and p not in supported:
                # Fallback: strip stress digit if acoustic model uses unstressed phone labels
                base = p[:-1] if p[-1].isdigit() else p
                if base in supported:
                    p = base
                else:
                    raise ValueError(f"MFA phone {p!r} (base {base!r}) not in {mfa_model_zip}")
            arpa_seq.append(p)
        seen[key] = " ".join(arpa_seq)

    out_dict.parent.mkdir(parents=True, exist_ok=True)
    with out_dict.open("w", encoding="utf-8") as fh:
        for key in sorted(seen):
            fh.write(f"{key}\t{seen[key]}\n")
    return len(seen)


def expand_zh_state_dict_to_zh_en(
    zh_sd: dict[str, torch.Tensor],
    *,
    num_voices: int | None = None,
    std: float = 0.02,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Append-only warm-start expansion from `zh-l1-1` (72 sym, 6 tone) to `zh-en-l1-1` (111 sym, 9 pitch).

    Copies rows `0..71` of `tokens.weight` and `0..5` of `stress.weight` verbatim so Mandarin
    forward outputs remain bit-identical (`max |diff| == 0`).
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out = {k: v.detach().float().clone() for k, v in zh_sd.items()}

    tok = out["tokens.weight"]
    if tok.shape[0] != 72:
        raise ValueError(f"expected zh tokens.weight rows=72, got {tok.shape[0]}")
    new_tok = torch.empty(111, tok.shape[1], dtype=tok.dtype)
    new_tok[:72] = tok
    # Initialize new English phone embeddings around the mean of existing Mandarin phone embeddings
    # with small random perturbation to preserve scale and avoid dead neurons.
    zh_phone_mean = tok[13:72].mean(dim=0, keepdim=True)
    new_tok[72:] = zh_phone_mean + torch.randn(39, tok.shape[1], generator=gen, dtype=tok.dtype) * std
    out["tokens.weight"] = new_tok

    st = out["stress.weight"]
    if st.shape[0] != 6:
        raise ValueError(f"expected zh stress.weight rows=6, got {st.shape[0]}")
    new_st = torch.empty(9, st.shape[1], dtype=st.dtype)
    new_st[:6] = st
    zh_tone_mean = st[1:6].mean(dim=0, keepdim=True)
    new_st[6:] = zh_tone_mean + torch.randn(3, st.shape[1], generator=gen, dtype=st.dtype) * std
    out["stress.weight"] = new_st

    if num_voices is not None:
        for key in ("voices.weight", "frame_voices.weight"):
            v = out[key]
            if v.shape[0] != num_voices:
                new_v = torch.empty(num_voices, v.shape[1], dtype=v.dtype)
                keep = min(v.shape[0], num_voices)
                new_v[:keep] = v[:keep]
                if num_voices > keep:
                    v_mean = v.mean(dim=0, keepdim=True)
                    new_v[keep:] = v_mean + torch.randn(num_voices - keep, v.shape[1], generator=gen, dtype=v.dtype) * std
                out[key] = new_v
    return out
