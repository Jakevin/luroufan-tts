<p align="center">
  <img src="assets/banner.png" alt="luroufan-tts — 台灣國語端側語音合成" width="768">
</p>

<p align="center">
  <strong>luroufan-tts v3.1</strong> — 100% 從頭訓練台灣國語純 <code>chibi-tts</code>／<code>chibi-runtime</code> 端側語音合成（總下載僅 <code>3.32 MiB</code>／gzip <code>3.02 MiB</code>，瀏覽器離線合成 24 kHz 語音）
</p>

<p align="center">
  <a href="https://luroufan-tts.jakevin.uk/">線上試玩 (CDN)</a> ·
  <a href="https://jakevin.github.io/luroufan-tts/">GitHub Pages 鏡像</a> ·
  <a href="https://huggingface.co/Jakevin/luroufan-tts">Hugging Face 模型</a> ·
  <a href="paper/luroufan_tts_workshop.pdf">Workshop Paper (PDF)</a> ·
  <a href="LICENSE">Apache-2.0</a>
</p>

---

## v3.1 架構亮點（純 `chibi-tts` + 台灣原生 `luroufan-yomi`）

`luroufan-tts` v3.1 為 **100% 純 `chibi-tts`／`chibi-runtime` + 台灣原生 `luroufan-yomi` v2.1**（零 `mili-tts`／AISHELL-3 權重、零 `jieba`／`OpenCC`／`lexicon.bin`）：

1. **純 Rust 台灣原生前端 `crates/yomi`（`luroufan-yomi` v2.1）**
   - 2.15M 參數 6 層 RoPE Transformer（`emb=64`, `d=192`, `6L`, `heads=4`, `ff=384`, GELU，`char_vocab=4,340`），直接輸入繁體中文並預測台灣音節、聲調與韻律斷句（`#1`；`#2` 僅限 `、` / `：` 標點）。
   - 以 55,453 句台灣語料（含 35,000 句高頻詞斷句合成）訓練，`l_brk` 權重 `1.0`，搭配 `31.2 KiB` `oov_fallback.bin.zlib` 與台灣高頻詞覆寫。
   - 驗證集準確率（`runs/v2_yomi_v2/best.pt`）：`syl=99.80%`, `tone=99.36%`, `both=99.26%`, `brk=93.06%`。
   - 測試集準確率（42 句難題，862 漢字、770 內部斷句位置，`q4_1` 與 `q8_0` 無損對齊）：`syl=99.07%`（`854/862`）、`tone=98.26%`（`847/862`）、**`both=98.26%`**, **`brk=94.29%`**（`726/770`）, `spurious_#2=0`。

2. **v3.1 100% 純台灣語料從頭訓練聲學模型（高學習率 GAN 聲碼器）**
   - **Stage 1（50 講者台灣基底，`runs/v3_tw_base/` + `runs/v3_tw_base_gan/`）**：以 CV25 台灣口音 Top 50 乾淨講者（`36,740` 句 train / `794` 句 val / `399` 句 test，涵蓋 `1,152` 種音節×聲調組合，CC0-1.0）從頭訓練至 `step_028000`（`pred_mel=0.7708`, `d=0.4776`），再以全強度高學習率 GAN 聲碼器訓練 `28,000 → 40,000`（`lr=2.5e-4`, cosine decay, `crops=1`, `vocoder_crop_frames=96`），收斂至 **`d=0.4031`**, **`val_mel=0.7475`**, `val_stft=1.7099`, `pitch=1.971 ST`, `voice=94.61%`, `pause=97.09%`。
   - **Stage 2（`luroufan_girl` 專化，`runs/v3_girl_ft_v2/`）**：接續 `step_040000` 於 929 句女聲語料微調（`crops=2`），選用最佳里程碑 **`step_040500`**（`d=0.3720`, `adv=0.4267`, `fm=0.0598`, **`val_mel=0.7927`**, `voice=96.23%`, `pause=95.27%`, `ev20 tw_prob=0.8889`, `rev10 tw_prob=0.9236`, `peak_max=0.8763`, `clip=0`, `flat_4.5_10k=0.4778`）。
   - **WASM `relaxed` 量化實測（`eval_tw_20.txt` / `eval_tw_pronunciation_review.txt`，全檔位 0 削波）**：
     - **`luroufan-girl-v3_1-q2_qat.gguf`（`1.62 MiB` / gzip `1.56 MiB`，網頁預設）**：經 `imatrix` + 零損 `q8`/`f16` 空間重配（升級 `tokens`、`prosody_stack.blocks.{0,1}.attention.qkv` 至 `Q4_1`）+ 400 步 2-bit QAT 與 FP32 老師蒸餾，`val_mel=0.7926`（追平 FP32 老師 `0.7927`）、**`ev20=0.8883`**, **`rev10=0.9466`**, **`N=30=0.9077`**, Whisper `large-v3-turbo` 純中文 CER **`2.71%`**（與 4-bit `Q4_1` 相同，`p_Holm >= 0.54`）, `flat_4.5_10k=0.4883`, **`clip=0`**, **`76.0× RT`**（Node.js V8, Apple M4 Pro；體積比 PTQ `Q2_LM` 小 `8.9 KiB`，品質超越 `Q2_MIXED` 並統計等效 `Q4_1`）
     - `luroufan-girl-v3_1-q2_lm.gguf`（`1.63 MiB` / gzip `1.56 MiB`，PTQ）：`ev20 tw_prob=0.7686`, `rev10 tw_prob=0.8039`, `flat_4.5_10k=0.4620`, `clip=0`, `73.8× RT`
     - `luroufan-girl-v3_1-q2_mixed.gguf`（`2.26 MiB` / gzip `2.18 MiB`）：`ev20 tw_prob=0.8513`, `rev10 tw_prob=0.8973`, `flat_4.5_10k=0.4653`, `clip=0`, `83.9× RT`
     - `luroufan-girl-v3_1-q4_1.gguf`（`2.96 MiB` / gzip `2.88 MiB`）：`ev20 tw_prob=0.8904`, `rev10 tw_prob=0.9238`, `flat_4.5_10k=0.4791`, `clip=0`, `91.2× RT`
     - `luroufan-girl-v3_1-q8_0.gguf`（`4.82 MiB` / gzip `4.68 MiB`）

3. **WebAssembly 首次下載體積（較 v1 縮減 24%，且 1.62 MiB `Q2_QAT` 品質追平 `Q4_1`）**

| 檔案 | v1 大小 (raw) | v3.1 大小 (raw) | v3.1 大小 (gzip) |
| --- | ---: | ---: | ---: |
| `luroufan_web.wasm` (`simd`) | `1.76 MiB` | **`321.8 KiB`** | **`148.0 KiB`** |
| `luroufan_web.wasm` (`relaxed`) | `1.76 MiB` | **`324.7 KiB`** | **`149.1 KiB`** |
| 前端神經模型 (`yomi`) | `0.97 MiB` | **`1.39 MiB`** (`v2.1 q4_1`) | **`1.32 MiB`** |
| 台灣國語女聲 (`Q2_QAT`) | `1.63 MiB` (`v1 q2_lm`) | **`1.62 MiB`** (`v3.1 q2_qat`) | **`1.56 MiB`** |
| **總計首次下載 (`relaxed`)** | `4.35 MiB` | **`3.32 MiB`** | **`3.02 MiB`** |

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
node web/build.mjs outputs/v2/luroufan-yomi-v2-q4_1.gguf outputs/v3_1/luroufan-girl-v3_1-q2_qat.gguf
```

## 論文與引用 / Paper & Citation

- **Workshop Paper (PDF, 5 pages incl. References)**: [paper/luroufan_tts_workshop.pdf](paper/luroufan_tts_workshop.pdf) · [Hugging Face 鏡像](https://huggingface.co/Jakevin/luroufan-tts/resolve/main/paper/luroufan_tts_workshop.pdf)
- **可重現統計與圖表**：`paper/compute_exact_stats.py` + `paper/eval_whisper_cer.py` → `paper/exact_stats.json` → `paper/make_figures.py` → `paper/figures/`

```bibtex
@misc{lo2026luroufantts,
  author       = {HsuChen Lo and Chen-Yang Cheng},
  title        = {Luroufan-TTS: Browser-Native Taiwan Mandarin Speech Synthesis in 3.32 MiB via High-LR GAN Calibration and Budget-Neutral 2-Bit QAT},
  year         = {2026},
  howpublished = {\url{https://github.com/Jakevin/luroufan-tts}}
}
```

## 授權與致謝

- 本專案程式碼與模型匯出採 [Apache-2.0](LICENSE) 授權。
- 聲學架構與執行期源自 [simulacra-inc/chibi-tts](https://github.com/simulacra-inc/chibi-tts) 與 [simulacra-inc/chibi-runtime](https://github.com/simulacra-inc/chibi-runtime)（始於 n4ze3m 的 [tiny-voca](https://github.com/n4ze3m/tiny-voca)，Rust 實作基礎來自 [kevinzhow/chibi_tts_flutter](https://github.com/kevinzhow/chibi_tts_flutter)）。
- 中文 72 音標配置概念致敬 [kevinzhow/mili-tts](https://github.com/kevinzhow/mili-tts)（v3.1 不包含其程式碼、前端或模型權重）。
- 訓練語料來自 [JacobLinCool/common_voice_25_zh-TW_taiwan_accent](https://huggingface.co/datasets/JacobLinCool/common_voice_25_zh-TW_taiwan_accent)（`CC0-1.0`）。
