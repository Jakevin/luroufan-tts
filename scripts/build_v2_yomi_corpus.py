#!/usr/bin/env python3
"""Build Phase 0 offline Taiwan Mandarin reading corpus & OOV fallback table for luroufan-yomi.

Uses the existing verified Taiwan-adapted `zh-frontend --batch-jsonl --yomi` purely as an
offline teacher/labeler to emit Traditional-Chinese -> (base_syllable, post-sandhi tone, break)
ground truth into gitignored `data/v2_yomi/`.
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import re
import struct
import subprocess
import sys
import zlib
from collections import Counter
from pathlib import Path

import pandas as pd

ZH_FRONTEND_BIN = Path("zh_frontend/target/release/zh-frontend")
YOMI_TEACHER = Path("assets_hf/mili-tts/mili-yomi-zh/mili-yomi-zh-q8_0.gguf")
OUT_DIR = Path("data/v2_yomi")

PUNCT_KEEP = set("，。？！、；：—…「」『』（）")
PUNCT_NORM = {
    ",": "，",
    ".": "。",
    "?": "？",
    "!": "！",
    ";": "；",
    ":": "：",
    "~": "，",
    "～": "，",
    "(": "（",
    ")": "）",
    "“": "「",
    "”": "」",
    "‘": "『",
    "’": "』",
}
ALLOWED_RE = re.compile(r"^[\u4e00-\u9fff，。？！、；：—…「」『』（）]+$")
HAN_RE = re.compile(r"[\u4e00-\u9fff]")

# 27 protected 和-compounds (hé) vs conjunction 和 (hàn)
HE_COMPOUNDS = [
    "中和", "永和", "太和", "共和", "共和國", "和牛", "和風", "和室", "和聲",
    "和氣", "和服", "和紙", "和食", "和弦", "和解", "和尚", "和諧", "和平",
    "和緩", "和藹", "和睦", "溫和", "柔和", "平和", "飽和", "總和", "調和",
    "附和", "唱和", "應和",
]

TEST_EXTRA = [
    "一行人去中國銀行，行長出來迎接。",
    "重新辦理重要業務。",
    "吉他彈得真好，掌聲響了很久。",
    "子彈打中了靶心。",
    "他喜歡樂器，每天都很快樂。",
    "音樂聽起來讓人很快樂。",
    "這件衣服很便宜，我也覺得方便。",
    "孩子長大了，褲子的長度剛剛好。",
    "會計今天要去開會。",
    "這件事不好處理，他到處找人幫忙。",
    "這個問題重複出現，重量也增加了。",
    "這個角色非常重要，請把垃圾拿去丟掉，今天星期三要交研究報告。",
    "哈囉！今天星期三，我們一起去台北西門町逛街吃滷肉飯，記得把垃圾拿去丟掉喔！",
    "這份報告的研究步驟和品質都很重要，記得先儲存，不要和塑膠垃圾混在一起。",
    "晚上去夜市吃蚵仔煎、肉燥飯和甜不辣，真是太幸福了。",
    "我和朋友去中和與永和逛街，順便買了和牛、和風便當和一杯奶茶。",
    "我們一定要維護世界和平，保持溫和的態度，才能和諧相處。",
    "真的假的蛤？好喔，那我們週末就去中壢吃米干吧！",
]


def normalize_punct(text: str) -> str:
    out = []
    for ch in text.strip():
        out.append(PUNCT_NORM.get(ch, ch))
    s = "".join(out)
    s = re.sub(r"\s+", "", s)
    return s


def is_clean_cjk(text: str, min_han: int = 2, max_len: int = 60) -> bool:
    if not text or len(text) > max_len:
        return False
    if not ALLOWED_RE.match(text):
        return False
    han = len(HAN_RE.findall(text))
    return min_han <= han <= max_len


def run_batch(frontend_bin: Path, texts: list[str], batch_size: int = 2000) -> list[dict]:
    results: list[dict] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        payload = "\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in chunk) + "\n"
        proc = subprocess.run(
            [str(frontend_bin), "--batch-jsonl", "--yomi", str(YOMI_TEACHER)],
            input=payload,
            text=True,
            capture_output=True,
            check=True,
        )
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if len(lines) != len(chunk):
            raise RuntimeError(f"Expected {len(chunk)} lines, got {len(lines)}")
        for ln in lines:
            results.append(json.loads(ln))
    return results


def load_jieba_words(jieba_zlib_path: Path, s2twp, limit: int = 35000) -> list[str]:
    raw = zlib.decompress(jieba_zlib_path.read_bytes()).decode("utf-8", errors="ignore")
    words: list[tuple[int, str]] = []
    seen: set[str] = set()
    for line in raw.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        w_simp = parts[0]
        if not (2 <= len(w_simp) <= 4):
            continue
        freq = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 1
        w = s2twp(w_simp)
        if not (2 <= len(w) <= 4) or not ALLOWED_RE.match(w) or any(c in PUNCT_KEEP for c in w):
            continue
        if w in seen:
            continue
        seen.add(w)
        words.append((freq, w))
    words.sort(key=lambda x: -x[0])
    return [w for _, w in words[:limit]]


def synthesize_word_boundary_sentences(
    words: list[str], count: int, rng: random.Random, seen_test: set[str]
) -> list[str]:
    """Build natural-length multi-word sentences so the neural frontend learns crisp #1 word boundaries."""
    out: set[str] = set()
    # Oversample higher-frequency words while still covering the full list.
    top_words = words[: min(6000, len(words))]
    end_puncts = ["。", "。", "。", "。", "？", "！"]
    attempts = 0
    while len(out) < count and attempts < count * 3:
        attempts += 1
        n_words = rng.randint(4, 8)
        chosen: list[str] = []
        for k in range(n_words):
            pool = top_words if (rng.random() < 0.45 and top_words) else words
            chosen.append(rng.choice(pool))
        # Optionally insert a comma around the middle
        if n_words >= 5 and rng.random() < 0.65:
            split = rng.randint(2, n_words - 2)
            sent = "".join(chosen[:split]) + "，" + "".join(chosen[split:]) + rng.choice(end_puncts)
        else:
            sent = "".join(chosen) + rng.choice(end_puncts)
        if is_clean_cjk(sent, min_han=6, max_len=32) and sent not in seen_test:
            out.add(sent)
    return sorted(out)


def extract_aligned(text: str, out: dict) -> tuple[list[str], list[int], list[int]] | None:
    """Return (base_syllables, tones, breaks) aligned 1:1 with `text` chars, or None if not 1:1."""
    symbols = out["symbols"]
    tones = out["tones"]
    pinyin = out["pinyin"]
    spans = out["symbol_spans"]

    syls = [""] * len(text)
    t_arr = [0] * len(text)
    b_arr = [0] * len(text)

    py_idx = 0
    last_char_idx = -1
    for i, sym in enumerate(symbols):
        if sym in ("<bos>", "<eos>", "<pad>", "<sp>"):
            continue
        if sym == "#1":
            if last_char_idx >= 0 and b_arr[last_char_idx] < 1:
                b_arr[last_char_idx] = 1
            continue
        if sym == "#2":
            # Clamp neural targets strictly to {0, 1}; #2 comes exclusively from `、` / `：` punctuation.
            continue
        sp = spans[i]
        if sp is None:
            continue
        if sp["char_end"] - sp["char_start"] != 1:
            return None
        ci = sp["char_start"]
        last_char_idx = ci
        if tones[i] > 0:
            if py_idx >= len(pinyin):
                return None
            py = pinyin[py_idx]
            py_idx += 1
            if not py or py[-1] not in "12345":
                return None
            base = py[:-1]
            tone = int(py[-1])
            if base == "r" and tone == 5:
                return None
            syls[ci] = base
            t_arr[ci] = tone

    # Verify every Hanzi received a syllable & tone
    for ci, ch in enumerate(text):
        if "\u4e00" <= ch <= "\u9fff":
            if not syls[ci] or t_arr[ci] == 0:
                return None
    return syls, t_arr, b_arr


def s2t_converter():
    try:
        from opencc import OpenCC
        return OpenCC("s2twp").convert
    except Exception:
        return lambda x: x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frontend-bin", type=Path, default=ZH_FRONTEND_BIN)
    ap.add_argument("--compile-data-dir", type=Path, default=Path("zh_frontend/tools"))
    ap.add_argument("--jieba-dict", type=Path, default=None)
    ap.add_argument("--word-sentences", type=int, default=35000)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    # 1. Build test sentences (strictly held out)
    raw_test: list[str] = []
    for p in (Path("data/eval_tw_20.txt"), Path("data/eval_tw_pronunciation_review.txt")):
        if p.is_file():
            raw_test.extend(ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
    raw_test.extend(TEST_EXTRA)
    test_texts = []
    seen_test = set()
    for t in raw_test:
        nt = normalize_punct(t)
        if is_clean_cjk(nt, min_han=2, max_len=60) and nt not in seen_test:
            seen_test.add(nt)
            test_texts.append(nt)
    print(f"Held-out test sentences (clean CJK): {len(test_texts)}")

    # 2. Collect all unique Traditional Chinese sentences from CV25
    cv_texts: set[str] = set()
    for f in sorted(glob.glob("data/cv25_raw/data/*.parquet")):
        df = pd.read_parquet(f, columns=["sentence"])
        for s in df["sentence"].dropna():
            nt = normalize_punct(str(s))
            if is_clean_cjk(nt, min_han=2, max_len=60) and nt not in seen_test:
                cv_texts.add(nt)
    cv_list = sorted(cv_texts)
    print(f"Unique clean CV25 sentences: {len(cv_list):,}")

    # 3. Synthesize targeted Taiwan overrides / polyphone / 和-compound / sandhi sentences
    sys.path.insert(0, str(args.compile_data_dir.resolve()))
    import compile_data  # type: ignore

    s2twp = s2t_converter()
    overrides = sorted({s2twp(k) for k in {**compile_data.CURATED_OVERRIDES, **compile_data.TAIWAN_OVERRIDES}})
    templates_tw = [
        "今天我們聊到{w}。",
        "我覺得{w}很重要。",
        "他剛剛提到{w}，大家都點頭。",
        "這裡的{w}和那邊的很不一樣。",
        "記得檢查一下{w}，不要忘記喔。",
        "你聽過{w}嗎？",
    ]
    synth_texts: set[str] = set()
    for idx, w in enumerate(overrides):
        if not HAN_RE.search(w) or not is_clean_cjk(w, min_han=1, max_len=14):
            continue
        tmpl = templates_tw[idx % len(templates_tw)]
        sent = tmpl.format(w=w)
        if is_clean_cjk(sent) and sent not in seen_test:
            synth_texts.add(sent)
        if idx % 2 == 0:
            sent2 = templates_tw[(idx + 3) % len(templates_tw)].format(w=w)
            if is_clean_cjk(sent2) and sent2 not in seen_test:
                synth_texts.add(sent2)

    # Extra rich examples for protected 和-compounds vs conjunction 和
    conj_nouns = ["我", "你", "他", "爸爸", "媽媽", "老師", "同學", "朋友", "台北", "高雄", "台南", "台中", "咖啡", "紅茶", "珍奶", "滷肉飯", "蚵仔煎", "甜不辣", "水餃", "麵線", "蘋果", "香蕉", "西瓜", "芒果", "垃圾", "報告", "計畫", "品質", "效率", "時間"]
    for _ in range(800):
        a, b = rng.sample(conj_nouns, 2)
        sent = rng.choice([
            f"{a}和{b}都很棒。",
            f"我今天買了{a}和{b}。",
            f"請把{a}和{b}放在一起。",
            f"關於{a}和{b}，我們明天再討論。",
            f"{a}和{b}到底哪一個比較好？",
        ])
        if is_clean_cjk(sent) and sent not in seen_test:
            synth_texts.add(sent)
    for comp in HE_COMPOUNDS:
        for tmpl in ["這裡有{w}。", "我們來到{w}附近。", "這份{w}讓人很安心。", "大家一起追求{w}，真是太好了。"]:
            sent = tmpl.format(w=comp)
            if is_clean_cjk(sent) and sent not in seen_test:
                synth_texts.add(sent)

    # Extra sandhi / polyphone drills (一, 不, 得, 還, 行, 長, 重, 樂, 彈, 覺, 背, 為, 處, 會, 便, 差, 數, 蛤)
    poly_drills = [
        "一個、兩個人、三個小朋友、一起去、一定會、一樣好、一般來說、一直走。",
        "不要去、不好意思、不對喔、不知道、不客氣、不會吧、不一樣、不錯欸。",
        "你得馬上去。", "我得先看看。", "這事得親自做。", "大家得好好學習。", "跑得很快。", "寫得真漂亮。", "看得見嗎？", "獲得勝利。", "得到機會。",
        "把書還給他。", "還給圖書館。", "還給你了。", "他還沒來。", "還有很多時間。", "還給客人一點點心。",
        "銀行行長去行走。", "這一行寫得很整齊。", "這個辦法行得通嗎？", "我們舉行會議。", "他的行為很有禮貌。",
        "小孩長大了。", "頭髮很長。", "長度剛剛好。", "校長來教室。", "部長和處長一起開會。",
        "重新開始。", "這很重要。", "重量超過標準。", "重複練習。", "問題很嚴重。",
        "我很喜歡音樂。", "每天都很快樂。", "樂器表演很精彩。", "樂觀面對未來。",
        "吉他彈得很好。", "子彈飛過去。", "彈力十足。", "彈鋼琴。",
        "我覺得很開心。", "晚上要早點睡覺。", "感覺不錯。", "午覺睡得很香。",
        "背書包去上學。", "孩子背水杯。", "背起行囊出發。", "背誦課文。", "背後有人叫你。", "歷史背景很重要。",
        "成為老師。", "因為下雨。", "為了夢想努力。", "以為他會來。", "行為舉止。",
        "處理問題。", "到處都是人。", "好處很多。", "相處融洽。", "辦事處在這裡。",
        "會計要去開會。", "機會難得。", "社會進步。", "體會心情。", "會不會下雨？",
        "這件衣服很便宜。", "交通很方便。", "順便買飲料。", "隨便吃一點。",
        "差不多到了。", "差一點就遲到。", "出差去高雄。", "成績有差別。",
        "數學很難。", "數一數有幾個。", "數據分析。", "人數很多。",
        "出發去旅行。", "頭髮很長。", "發酵需要時間。", "發現問題。",
        "真的假的蛤？", "蛤？你說什麼？", "我要一碗蛤蜊湯。", "這隻蛤蟆好大。",
        "今天星期三，記得把垃圾拿去丟掉。", "星期五晚上要去夜市。", "研究方法非常重要。",
        "這家店的滷肉飯和蚵仔煎超好吃。", "買一碗肉燥飯和甜不辣，再配一杯草仔粿。",
        "牛仔褲穿起來很舒服。", "法國和俄羅斯的時差大概差幾個小時。", "不然趕不上早上的會議。",
        "這個研究不要重創團隊士氣。", "子彈打中目標。", "兩個人很久沒有見面。",
        "我們去西門町逛街。", "記得倒垃圾。", "把垃圾拿去倒。", "今天下午兩點開會。",
        "這個步驟很重要。", "目前氣溫二十六度。", "台北到高雄搭高鐵很快。", "一杯新台幣六十五元。",
        "台北一百零一見面。", "星期一、星期二、星期三、星期四、星期五、星期六、星期日。",
        "十一、十二、十五、二十、二十六、三十五、四十八、五十、六十五、七十、八十、九十九。",
        "下午三點十分，晚上八點半，早上七點十五分。", "距離五公里，重量三公斤，長度兩公尺。",
    ]
    for s in poly_drills:
        nt = normalize_punct(s)
        if is_clean_cjk(nt) and nt not in seen_test:
            synth_texts.add(nt)

    if args.jieba_dict and args.jieba_dict.is_file() and args.word_sentences > 0:
        s2twp_fn = s2twp
        jieba_words = load_jieba_words(args.jieba_dict, s2twp_fn, limit=35000)
        wb_sents = synthesize_word_boundary_sentences(jieba_words, args.word_sentences, rng, seen_test)
        print(f"Loaded {len(jieba_words):,} jieba words -> synthesized {len(wb_sents):,} word-boundary sentences")
        synth_texts.update(wb_sents)

    synth_list = sorted(synth_texts - cv_texts - seen_test)
    print(f"Targeted Taiwan + word-boundary synthetic sentences: {len(synth_list):,}")

    # 4. Also build BMP single-char OOV fallback table (0x4E00..=0x9FFF)
    bmp_chars = [chr(cp) for cp in range(0x4E00, 0xA000)]
    print(f"Labeling {len(bmp_chars):,} BMP single chars for OOV fallback...")
    bmp_outs = run_batch(args.frontend_bin, bmp_chars, batch_size=3000)

    # 5. Label train/val/test sentences
    all_texts = test_texts + cv_list + synth_list
    print(f"Labeling {len(all_texts):,} total sentences with zh-frontend teacher...")
    all_outs = run_batch(args.frontend_bin, all_texts, batch_size=2000)

    aligned_test, aligned_pool = [], []
    base_syl_counter = Counter()
    char_counter = Counter()

    skipped = 0
    for idx, (text, out) in enumerate(zip(all_texts, all_outs)):
        res = extract_aligned(text, out)
        if res is None:
            skipped += 1
            continue
        syls, tones, breaks = res
        rec = {"text": text, "syl": syls, "tone": tones, "brk": breaks}
        if idx < len(test_texts):
            aligned_test.append(rec)
        else:
            aligned_pool.append(rec)
            for s in syls:
                if s:
                    base_syl_counter[s] += 1
            for ch in text:
                char_counter[ch] += 1

    # Also collect base syllables from BMP table
    bmp_entries: list[tuple[str, int]] = []
    for ch, out in zip(bmp_chars, bmp_outs):
        if out["pinyin"] and out["pinyin"][0] and out["pinyin"][0][-1] in "12345":
            py = out["pinyin"][0]
            base, tone = py[:-1], int(py[-1])
            if base == "r" and tone == 5:
                base, tone = "er", 2
            bmp_entries.append((base, tone))
            base_syl_counter[base] += 0  # ensure present
        else:
            bmp_entries.append(("", 0))

    # Build vocab.json (chars appearing >= 2 times, specials first)
    specials = ["<pad>", "<unk>"]
    kept_chars = sorted(ch for ch, cnt in char_counter.items() if cnt >= 2 and ch not in specials)
    # Include all punctuation in PUNCT_KEEP so punctuation is always known
    for p in sorted(PUNCT_KEEP):
        if p not in kept_chars:
            kept_chars.append(p)
    chars_vocab = specials + kept_chars

    base_syllables = ["<none>"] + sorted(s for s in base_syl_counter if s and s != "<none>")
    syl_to_id = {s: i for i, s in enumerate(base_syllables)}

    vocab = {
        "chars": chars_vocab,
        "base_syllables": base_syllables,
        "tones": [0, 1, 2, 3, 4, 5],
        "breaks": [0, 1],
        "char_vocab_size": len(chars_vocab),
        "syl_vocab_size": len(base_syllables),
    }
    (out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=1), encoding="utf-8")

    # Pack OOV fallback table: 20,992 uint16 LE entries: (syl_id << 3) | (tone & 7)
    assert len(base_syllables) < 8192, f"Too many base syllables: {len(base_syllables)}"
    packed = bytearray()
    valid_bmp = 0
    for base, tone in bmp_entries:
        if base in syl_to_id and 1 <= tone <= 5:
            val = (syl_to_id[base] << 3) | (tone & 7)
            valid_bmp += 1
        else:
            val = 0
        packed += struct.pack("<H", val)
    oov_raw = bytes(packed)
    oov_zlib = zlib.compress(oov_raw, level=9)
    (out_dir / "oov_fallback.bin.zlib").write_bytes(oov_zlib)

    # Split aligned_pool into train & val (1,000 val, zero overlap with test)
    rng.shuffle(aligned_pool)
    val_size = min(1500, len(aligned_pool) // 25)
    val_recs = aligned_pool[:val_size]
    train_recs = aligned_pool[val_size:]

    def write_jsonl(path: Path, recs: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(out_dir / "train.jsonl", train_recs)
    write_jsonl(out_dir / "val.jsonl", val_recs)
    write_jsonl(out_dir / "test.jsonl", aligned_test)

    print(f"Done! skipped={skipped}")
    print(f"  train={len(train_recs):,} | val={len(val_recs):,} | test={len(aligned_test):,}")
    print(f"  char_vocab={len(chars_vocab):,} | base_syllables={len(base_syllables):,}")
    print(f"  oov_fallback: valid={valid_bmp:,}/{len(bmp_chars):,} raw={len(oov_raw):,} B -> zlib={len(oov_zlib):,} B")


if __name__ == "__main__":
    main()
