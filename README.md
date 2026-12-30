<p align="center">
  <img src="assets/banner.png" alt="luroufan-tts — 台灣國語端側語音合成" width="768">
</p>

<p align="center">
  <strong>luroufan-tts v3</strong> — 100% 從頭訓練台灣國語純 <code>chibi-tts</code>／<code>chibi-runtime</code> 端側語音合成（總下載僅 <code>3.33 MiB</code>／gzip <code>3.02 MiB</code>，瀏覽器離線合成 24 kHz 語音）
</p>

<p align="center">
  <a href="https://luroufan-tts.jakevin.uk/">線上試玩 (CDN)</a> ·
  <a href="https://jakevin.github.io/luroufan-tts/">GitHub Pages 鏡像</a> ·
  <a href="https://huggingface.co/Jakevin/luroufan-tts">Hugging Face 模型</a> ·
  <a href="LICENSE">Apache-2.0</a>
</p>

---

## v2 架構亮點（純 `chibi-tts` + 台灣原生 `luroufan-yomi`）

`luroufan-tts` v3 為 **100% 純 `chibi-tts`／`chibi-runtime` + 台灣原生 `luroufan-yomi` v2.1**（零 `mili-tts`／AISHELL-3 權重、零 `jieba`／`OpenCC`／`lexicon.bin`）：

1. **純 Rust 台灣原生前端 `crates/yomi`（`luroufan-yomi` v2.1）**
   - 2.15M 參數 6 層 RoPE Transformer（`emb=64`, `d=192`, `6L`, `heads=4`, `ff=384`, GELU，`char_vocab=4,340`），直接輸入繁體中文並預測台灣音節、聲調與韻律斷句（`#1`；`#2` 僅限 `、` / `：` 標點）。
   - 以 55,453 句台灣語料（含 35,000 句高頻詞斷句合成）訓練，`l_brk` 權重 `1.0`，搭配 `31.2 KiB` `oov_fallback.bin.zlib` 與台灣高頻詞覆寫。
   - 驗證集準確率（`runs/v2_yomi_v2/best.pt`）：`syl=99.80%`, `tone=99.36%`, `both=99.26%`, `brk=93.06%`。
   - 測試集準確率（42 句難題，862 漢字，`q4_1` 與 `q8_0` 無損對齊）：`syl=99.07%`, `tone=98.26%`, **`both=98.26%`**, **`brk=94.90%`**, `spurious_#2=0`。

2. **v3 100% 純台灣語料從頭訓練聲學模型（零外部基底權重）**
   - **Stage 1（50 講者台灣基底，`runs/v3_tw_base/`）**：以 CV25 台灣口音 Top 50 乾淨講者（`36,740` 句 train / `794` 句 val / `399` 句 test，涵蓋 `1,152` 種音節×聲調組合，CC0-1.0）從頭訓練至 `step_028000`（`step_024000` pre-GAN `pred_mel=0.7461`、`step_028000` `pred_mel=0.7708`, `pitch=1.954 ST`, `ev20 tw_prob=0.8597`）。
   - **Stage 2（`luroufan_girl` 專化，`runs/v3_girl_ft/`）**：接續 `step_028000` 於 929 句女聲語料微調至 **`step_029500`**（PyTorch `f32`: `pred_mel=0.8193`, `voicing=96.01%`, `ev20 tw_prob=0.9020`, `rev10 tw_prob=0.9042`）。
   - **WASM `relaxed` 量化實測（`eval_tw_20.txt` 20 句）**：
     - `luroufan-girl-v3-q2_lm.gguf`（`1.63 MiB`，網頁版）：**`tw_prob=0.8098`**、`73.4× RT`（對照 v1 `q2_lm` `0.5868`，提升 **+0.223**！）
     - `luroufan-girl-v3-q2_mixed.gguf`（`2.26 MiB`）：**`tw_prob=0.8719`**、`83.0× RT`
     - `luroufan-girl-v3-q4_1.gguf`（`2.96 MiB`）：**`tw_prob=0.8933`**、`89.6× RT`（對照 v1 `q4_1` `0.7633`，提升 **+0.130**！）
     - `luroufan-girl-v3-q8_0.gguf`（`4.82 MiB`）

3. **WebAssembly 極致瘦身（較 v1 再縮 33%）**

| 檔案 | v1 大小 (raw) | v2 大小 (raw) | v2 大小 (gzip) |
| --- | ---: | ---: | ---: |
| `luroufan_web.wasm` (`simd`) | `1.76 MiB` | **`321.8 KiB`** | **`149.6 KiB`** |
| `luroufan_web.wasm` (`relaxed`) | `1.76 MiB` | **`324.7 KiB`** | **`150.5 KiB`** |
| 前端神經模型 (`yomi`) | `0.97 MiB` | **`1.39 MiB`** (`v2.1 q4_1`) | **`1.31 MiB`** |
| 2-bit 女聲 (`Q2_LM`) | `1.63 MiB` | **`1.63 MiB`** (`q2_lm`) | **`1.56 MiB`** |
| **總計首次下載 (`simd`)** | `4.35 MiB` | **`3.33 MiB`** | **`3.02 MiB`** |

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
