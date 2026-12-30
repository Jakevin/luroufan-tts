<p align="center">
  <img src="assets/banner.png" alt="luroufan-tts — 台灣國語端側語音合成" width="768">
</p>

<p align="center">
  <strong>luroufan-tts v2</strong> — 純 <code>chibi-tts</code>／<code>chibi-runtime</code> 台灣國語端側語音合成（總下載僅 <code>2.91 MiB</code>／gzip <code>2.63 MiB</code>，瀏覽器離線合成 24 kHz 語音）
</p>

<p align="center">
  <a href="https://luroufan-tts.jakevin.uk/">線上試玩 (CDN)</a> ·
  <a href="https://jakevin.github.io/luroufan-tts/">GitHub Pages 鏡像</a> ·
  <a href="https://huggingface.co/Jakevin/luroufan-tts">Hugging Face 模型</a> ·
  <a href="LICENSE">Apache-2.0</a>
</p>

---

## v2 架構亮點（純 `chibi-tts` + 台灣原生 `luroufan-yomi`）

`v2-chibi` 分支已**完全移除**舊版 `mili-tts` 程式碼、權重、`jieba`、`OpenCC` 與 `lexicon.bin`，改以純 `chibi-tts`／`chibi-runtime` 架構從頭重寫：

1. **純 Rust 台灣原生前端 `crates/yomi`（`luroufan-yomi`）**
   - 1.49M 參數 RoPE Transformer（`emb=64`, `d=192`, `4L`, `heads=4`, `ff=384`, GELU），直接輸入繁體中文並預測台灣音節、聲調與韻律斷句。
   - 僅內嵌 **`31.2 KiB`** `oov_fallback.bin.zlib`（20,922 / 20,992 BMP 漢字），取代舊版 `2.34 MiB` 的 `jieba + lexicon + OpenCC`。
   - 內建純 Rust 台灣文本正規化（電話停用 `yāo`、新台幣 `NT$/NTD/TWD`、公制單位 `km/cm/kg/m/L`、攝氏 `℃`、`2點→兩點`、無兒化音）。
   - 驗證集準確率（`runs/v2_yomi/best.pt`）：`syl=99.59%`, `tone=98.78%`, `both=98.62%`, `brk=92.65%`。
   - 測試集準確率（42 句難題，862 漢字）：`q8_0` `97.68%`、`q4_1` **`97.45%`**（`0.969 MiB`）、`q2_mixed` `94.08%`（`0.550 MiB`）、`q2_lm` `93.97%`（`0.527 MiB`）。

2. **純 `chibi-tts` 從頭訓練單講者女聲 `luroufan_girl` v2**
   - 以 [Common Voice 25 zh-TW 台灣口音版](https://huggingface.co/datasets/JacobLinCool/common_voice_25_zh-TW_taiwan_accent)（`CC0-1.0`）單一高品質女聲講者（43.5 分鐘，755 train / 64 val），**零外部基底權重**從頭訓練至 `step_006000`（M4 Pro MPS + `bf16`）。
   - **Accent Detective 台灣口音機率**（`eval_tw_20.txt` 20 句）：
     - PyTorch `step_006000` (`f32`)：`0.8017`
     - WASM `relaxed` + `q4_1` (`2.96 MiB`)：**`0.8121`**（`92.0× RT`）
     - WASM `relaxed` + `q2_lm` (`1.63 MiB`)：**`0.7811`**（`75.0× RT`，較 v1 `q2_lm` `0.5868` 提升 **+0.194**！）
     - WASM `relaxed` + `q2_mixed` (`2.26 MiB`)：`0.7254`（`81.8× RT`）

3. **WebAssembly 極致瘦身（較 v1 再縮 33%）**

| 檔案 | v1 大小 (raw) | v2 大小 (raw) | v2 大小 (gzip) |
| --- | ---: | ---: | ---: |
| `luroufan_web.wasm` (`simd`) | `1.76 MiB` | **`319.2 KiB`** | **`148.4 KiB`** |
| `luroufan_web.wasm` (`relaxed`) | `1.76 MiB` | **`322.1 KiB`** | **`149.5 KiB`** |
| 前端神經模型 (`yomi`) | `0.97 MiB` | **`0.97 MiB`** (`q4_1`) | **`0.92 MiB`** |
| 2-bit 女聲 (`Q2_LM`) | `1.63 MiB` | **`1.63 MiB`** (`q2_lm`) | **`1.57 MiB`** |
| **總計首次下載 (`simd`)** | `4.35 MiB` | **`2.91 MiB`** | **`2.63 MiB`** |

---

## 檔案結構

- `crates/core/` — Apache-2.0 `chibi-core`（支援 `F32, F16, Q8_0, Q4_1, Q2_LM`）
- `crates/tts/` — Apache-2.0 `chibi-tts` 推論引擎（`zh-l1-1` layout-2）
- `crates/yomi/` — 純 Rust 台灣原生神經前端 `luroufan-yomi`（含 CLI `luroufan-yomi`）
- `crates/web/` — `LuroufanEngine` WebAssembly 綁定
- `python/luroufan_tts/` — `yomi` 與 `acoustic` 訓練／推論／GGUF 匯出套件
- `web/` — 零依賴網站 SDK（`luroufan.js`）與靜態 Demo 頁建置工具（`build.mjs`）
- `tests/` — v2 單元測試

## 建置與測試

```bash
# Rust workspace 測試
RUSTFLAGS="-D warnings" cargo test --workspace --release

# Python 測試
.venv/bin/pytest tests/ -v

# 建置純 chibi WebAssembly 靜態網站至 web/dist/
node web/build.mjs outputs/v2/luroufan-yomi-q4_1.gguf outputs/v2/luroufan-girl-v2-q2_lm.gguf
```

## 授權與致謝

- 本專案程式碼與模型匯出採 [Apache-2.0](LICENSE) 授權。
- 聲學架構與執行期源自 [simulacra-inc/chibi-tts](https://github.com/simulacra-inc/chibi-tts) 與 [simulacra-inc/chibi-runtime](https://github.com/simulacra-inc/chibi-runtime)（始於 n4ze3m 的 [tiny-voca](https://github.com/n4ze3m/tiny-voca)，Rust 實作基礎來自 [kevinzhow/chibi_tts_flutter](https://github.com/kevinzhow/chibi_tts_flutter)）。
- 中文 72 音標配置概念致敬 [kevinzhow/mili-tts](https://github.com/kevinzhow/mili-tts)（v2 不包含其程式碼、前端或模型權重）。
- 訓練語料來自 [JacobLinCool/common_voice_25_zh-TW_taiwan_accent](https://huggingface.co/datasets/JacobLinCool/common_voice_25_zh-TW_taiwan_accent)（`CC0-1.0`）。
