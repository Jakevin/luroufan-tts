"""Frontend wrapper calling the pure-Rust Taiwan-native `luroufan-yomi` binary."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

SYMBOLS = (
    "<pad>", "<bos>", "<eos>", "<sp>", "<unk>",
    "#1", "#2", ",", ".", "?", "!", "—", "…",
    "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x",
    "zh", "ch", "sh", "r", "z", "c", "s",
    "a", "o", "e", "i", "u", "ü", "ai", "ei", "ao", "ou", "ia", "ie", "iao", "iu",
    "ua", "uo", "uai", "ui", "üe", "an", "en", "ang", "eng", "ong", "ian", "in",
    "iang", "ing", "iong", "uan", "un", "uang", "ueng", "üan", "ün", "er", "ir", "iz",
)
SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}
SPECIALS = SYMBOLS[:5]
PUNCTUATION = SYMBOLS[5:13]
INITIALS = SYMBOLS[13:34]
FINALS = SYMBOLS[34:]
PHONES = INITIALS + FINALS
VOWELS = FINALS
INITIAL_SET = frozenset(INITIALS)
FINAL_SET = frozenset(FINALS)
PHONE_SET = frozenset(PHONES)
PUNCTUATION_SET = frozenset(PUNCTUATION)
VOWEL_SET = frozenset(VOWELS)
PHONE_IDS = frozenset(SYMBOL_TO_ID[s] for s in PHONES)
VOWEL_IDS = frozenset(SYMBOL_TO_ID[s] for s in VOWELS)
# Wire-format layout identifier expected by crates/tts/src/layout.rs (LAYOUT_ZH_L1_1)
LAYOUT = "zh-l1-1"
DEVOICE = "none"
PITCH_VALUES = 6
PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
SP = "<sp>"
UNK = "<unk>"


def identity() -> dict:
    return {
        "layout": LAYOUT,
        "devoice": DEVOICE,
        "symbols": list(SYMBOLS),
        "pitch_values": PITCH_VALUES,
    }


def annotation_identity() -> dict:
    return identity()


def default_yomi_bin() -> Path:
    env = os.environ.get("LUROUFAN_YOMI_BIN")
    if env:
        return Path(env)
    return Path("target/release/luroufan-yomi")


def finished(symbols: list[str]) -> bool:
    return bool(symbols) and symbols[0] == "<bos>" and symbols[-1] == "<eos>"


def model_input(symbols: list[str], tones: list[int]) -> tuple[list[int], list[int]]:
    ids = [SYMBOL_TO_ID[s] for s in symbols]
    return ids, [int(t) for t in tones]


def shorter(symbols: list[str], tones: list[int], max_tokens: int) -> list[tuple[list[str], list[int]]]:
    if len(symbols) <= max_tokens:
        return [(symbols, tones)]
    mid = len(symbols) // 2
    for offset in range(mid):
        for idx in (mid - offset, mid + offset):
            if 1 < idx < len(symbols) - 1 and symbols[idx] in (",", "#2", "#1"):
                left = (symbols[: idx + 1] + ["<eos>"], tones[: idx + 1] + [0])
                right = (["<bos>"] + symbols[idx + 1 :], [0] + tones[idx + 1 :])
                return shorter(*left, max_tokens) + shorter(*right, max_tokens)
    cut = max(2, max_tokens - 1)
    return [(symbols[:cut] + ["<eos>"], tones[:cut] + [0])]


class LuroufanYomiClient:
    """Invokes the pure-Rust `luroufan-yomi` binary with a trained `luroufan-yomi.gguf` model."""

    def __init__(self, binary: Path | None = None, yomi_model: Path | None = None) -> None:
        self.binary = Path(binary) if binary else default_yomi_bin()
        self.yomi_model = Path(yomi_model) if yomi_model else Path(os.environ.get("LUROUFAN_YOMI_GGUF", "outputs/v2/luroufan-yomi-q4_1.gguf"))
        if not self.binary.is_file():
            raise FileNotFoundError(f"luroufan-yomi binary not found: {self.binary}. Build with: cargo build --release -p luroufan-yomi")
        if not self.yomi_model.is_file():
            raise FileNotFoundError(f"luroufan-yomi GGUF not found: {self.yomi_model}")

    def sentences(self, text: str) -> list[dict]:
        proc = subprocess.run(
            [str(self.binary), "--yomi", str(self.yomi_model), "--text", text],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout)

    def batch(self, texts: list[str]) -> list[dict]:
        payload = "\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in texts) + "\n"
        proc = subprocess.run(
            [str(self.binary), "--yomi", str(self.yomi_model), "--batch-jsonl"],
            input=payload,
            capture_output=True,
            text=True,
            check=True,
        )
        return [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]


def sentences(client: LuroufanYomiClient, text: str) -> list[dict]:
    return client.sentences(text)
