<p align="center"><img src="assets/banner.png" alt="luroufan-tts" width="768"></p>

<p align="center"><strong>luroufan-tts</strong> — 台灣國語版 <code>mili-tts</code>（450 萬參數、單一聲音 <code>4.82 MiB</code>，可直接於瀏覽器 WebAssembly 離線合成 24 kHz 語音）</p>

<p align="center">
  <a href="https://luroufan-tts.jakevin.uk/"><strong>Live Demo (Cloudflare Pages)</strong></a> ·
  <a href="#1-網站一行直接使用免安裝免後端"><strong>網站一行直接使用</strong></a> ·
  <a href="https://huggingface.co/Jakevin/luroufan-tts"><strong>Models (Hugging Face)</strong></a> ·
  <a href="LUROUFAN_REPORT.md"><strong>Build Report</strong></a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="assets/badges/license.svg"></a>
  <img alt="Parameters: 4.5M" src="assets/badges/parameters.svg">
  <a href="https://huggingface.co/Jakevin/luroufan-tts"><img alt="Weights: 4.82 MiB per voice" src="assets/badges/weights.svg"></a>
  <a href="https://luroufan-tts.jakevin.uk/"><img alt="Runs in browser: WebAssembly" src="assets/badges/browser.svg"></a>
  <img alt="Python 3.11+" src="assets/badges/python.svg">
</p>

`luroufan-tts` is an open-source **Taiwan Mandarin (台灣國語)** adaptation of [kevinzhow/mili-tts](https://github.com/kevinzhow/mili-tts). It updates **both** sides of the TTS pipeline so the pronunciation and accent sound naturally Taiwanese rather than Mainland-accented:

1. **台灣讀音前端（`zh_frontend`，純 Rust 零外部依賴）** — 全面停用兒化音、清除上游詞典中的大陸輕聲漏網、補齊台灣常用詞彙／地名／飲食／多音字覆寫，並用 `FixedSpan` 鎖定台灣讀音避免被 `mili-yomi-zh` 覆蓋，同時加入台灣文本正規化（電話停用 `yāo`、新台幣、公制單位、攝氏溫度、時間）。
2. **台灣口音單一講者微調** — 使用 [Common Voice 25 zh-TW 台灣口音版](https://huggingface.co/datasets/JacobLinCool/common_voice_25_zh-TW_taiwan_accent)（`CC0-1.0`）最乾淨的單一講者語料，自 `kevinzhow/mili-tts` 基底模型（step `60,000`）以 **0% 北方回放**微調，提供**滷肉飯女聲（`luroufan_girl`）**與**滷肉飯男聲（`luroufan`）**兩個聲音。

---

## 聲音與客觀評測

在 20 句未見台灣國語評測集上使用 [JacobLinCool/accent-detective](https://huggingface.co/JacobLinCool/accent-detective) 評估台灣口音機率（`tw_prob`），並於保留測試集計算聲學誤差：

| 聲音 ID | 顯示名稱 | 性別／年齡 | 來源講者 (`CV25 zh-TW`) | 訓練句數 | `Q8_0` | `Q4_1` | 基準線 `tw_prob` | 微調後 `tw_prob` (`with_yomi`) | 保留測試 `pred_mel` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `luroufan_girl` | 滷肉飯女聲（預設） | Female / 20s | `e541d2dbad0a`（43.5 分鐘，F0=249.1 Hz） | 755 | `4.82 MiB` | `2.96 MiB` | `0.0145` (`SSB0913`) | **`0.7551`** (`logit +1.421`) | `0.8089` |
| `luroufan` | 滷肉飯男聲 | Male / 30s | `7f33d4489734`（96.4 分鐘，F0=103.0 Hz） | 1,290 | `4.82 MiB` | `2.96 MiB` | `0.0179` (`SSB1187`) | **`0.9322`** (`logit +3.640`) | `0.6847` |

- 完整實驗紀錄、講者音質篩選、0% vs 10% 北方回放 A/B 比較與 67 項發音複核請見 [LUROUFAN_REPORT.md](LUROUFAN_REPORT.md)。
- 權重下載：[huggingface.co/Jakevin/luroufan-tts](https://huggingface.co/Jakevin/luroufan-tts)

---

## 台灣化前端改動摘要（`zh_frontend`）

| 項目 | 說明 |
|---|---|
| 停用兒化音 | 清空 `zh_frontend/src/erhua.rs` 的 `ERHUA_LIST`，並在 `to_zh_l1_with_neural` 攔截 `py == "r5"`，所有 `儿/兒` 固定保留 `er2`。 |
| 清除大陸輕聲漏網 | `zh_frontend/tools/compile_data.py` 自動將非台灣輕聲白名單字還原為完整聲調（清除 **1,952 筆** 詞條），並略過 8 筆上游錯標詞條。 |
| 台灣讀音與 `FixedSpan` 保護 | `zh_frontend/src/tw_overrides.rs` 鎖定 37 個單字台灣預設、台灣詞彙／地名／飲食（如 `垃圾 lè sè`、`星期 xīng qí`、`研究 yán jiù`、`蚵仔煎`、`肉燥飯`）、連接詞 `和→han4`（排除 27 組受保護 `和`-複合詞）及口語 `蛤→ha2`，確保 `mili-yomi-zh` 不覆蓋台灣讀音。 |
| 台灣文本正規化（`tn.rs`） | 手機 `09XX-XXX-XXX`、免付費 `0800-XXX-XXX`、市話、專線（`110/119/165/1922/1999`）與 `台北101` 全面停用 `yāo` 改唸 `yī`；支援 `NT$/NTD/TWD→新台幣…元`、公制單位、`℃→攝氏…度` 與 `2點→兩點`。 |
| 測試覆蓋 | Rust：`RUSTFLAGS="-D warnings" cargo test --release --all-features` **49 passed / 0 warnings**；Python：`pytest tests/` **64 passed**。 |

---

## 快速開始

### 1. 網站一行直接使用（免安裝、免後端）

直接透過 Cloudflare Pages 全球 CDN 引入 [`luroufan.js`](https://luroufan-tts.jakevin.uk/luroufan.js)（支援 CORS 與 immutable 快取，零依賴、首次呼叫下載並快取約 `4.4 MiB` 完整引擎＋2-bit 模型於瀏覽器，gzip 傳輸僅約 `3.6 MiB`，文字完全不離開裝置；備援鏡像：`https://jakevin.github.io/luroufan-tts/luroufan.js`）：

```html
<button onclick="import('https://luroufan-tts.jakevin.uk/luroufan.js').then(m => m.speak('哈囉！今天星期三，我們一起去吃滷肉飯！'))">唸出來</button>
```

進階用法（調整語速／音高、顯示下載進度、取得 WAV Blob、停止播放）：

```html
<script type="module">
  import { preload, speak, synthesize, stop } from "https://luroufan-tts.jakevin.uk/luroufan.js";

  // 選用：預先下載並快取模型
  await preload({ onProgress: ({ progress }) => console.log(`${Math.round(progress * 100)}%`) });

  // 直接播放（請在按鈕 click 等使用者互動事件內呼叫，避免瀏覽器阻擋自動播放）
  await speak("今天星期五下午2點，我們在台北101見面！", { speed: 1.0, pitch: 0 });

  // 僅合成並取得 WAV Blob（可用於下載或 <audio>）
  const { wav, duration } = await synthesize("記得把垃圾拿去丟掉喔！");
  // stop(); // 停止播放
</script>
```

### 2. 直接在瀏覽器試用 Demo 頁
打開 **[https://luroufan-tts.jakevin.uk/](https://luroufan-tts.jakevin.uk/)**（GitHub Pages 鏡像：https://jakevin.github.io/luroufan-tts/ ）— 網頁版僅保留 2-bit 精簡女聲 `luroufan-girl-tw-q2_lm.gguf`（`1.63 MiB`）、2-bit `mili-yomi-zh-q2_lm.gguf`（`0.97 MiB`）與瘦身後 `.wasm`（`1.76 MiB`），且隱藏漢語拼音顯示，首次下載僅約 `4.36 MiB`（gzip 約 `3.6 MiB`）後快取於本機。更高精度 `Q2_MIXED`、`Q4_1`、`Q8_0` 與男聲 `luroufan` 皆收錄於 Hugging Face。

### 3. 本機建置 WebAssembly Demo

```sh
# 一次性安裝建置工具
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked

# 下載權重（或使用自行訓練的 GGUF）
huggingface-cli download Jakevin/luroufan-tts --local-dir ./weights

# 打包純靜態網頁至 web/dist/（2-bit 精簡女聲 + 2-bit yomi）
node web/build.mjs \
  weights/mili-yomi-zh/mili-yomi-zh-q2_lm.gguf \
  weights/luroufan-tts-zh/luroufan-girl-tw-q2_lm.gguf

# 啟動本機預覽（需透過 HTTP，勿直接開啟 file://）
python3 -m http.server --directory web/dist 8080
```

### 4. Python CLI 推論

```sh
# 建置含 neural-yomi 的台灣版 zh-frontend
cargo build --release --all-features --manifest-path zh_frontend/Cargo.toml

# 安裝 Python 套件
uv pip install -e .

# 合成台灣國語語音（滷肉飯女聲）
mili-tts-zh speak \
  --model weights/pytorch/luroufan_girl \
  --yomi weights/mili-yomi-zh/mili-yomi-zh-q8_0.gguf \
  --voice luroufan_girl \
  --text "哈囉！今天星期三，我們一起去台北西門町逛街吃滷肉飯，記得把垃圾拿去丟掉喔！" \
  --output demo_girl.wav
```

> 若想改用純規則前端（不載入 `mili-yomi-zh`），移除 `--yomi ...` 參數即可。

---

## 相關腳本與重現流程

- `scripts/select_cv25_speaker.py`：從 Common Voice 25 zh-TW parquet 篩選高品質單一講者（SNR 上限與 HF 能量比防呆、重取樣 24 kHz、零文本洩漏切分）。
- `scripts/prepare_tw_dataset.py`：執行特徵提取、MFA 強制對齊、`tone_gate.py` 稽核與 `m2` 標註集生成（含 F0 最近鄰錨點講者配對）。
- `scripts/eval_tw_models.py`：批次合成與 Accent Detective / 聲學誤差評測。
- `src/mili_tts/mili_tts_zh/train.py`：新增 `_normalize_optimizer_for_device()` 修復 CUDA 存檔優化器狀態在 Apple Silicon MPS 上續訓的相容性問題。

---

## 授權與致謝

- **程式碼、前端與重新匯出模型**：[Apache-2.0](LICENSE)（改編自 [kevinzhow/mili-tts](https://github.com/kevinzhow/mili-tts)，可自由使用、修改與商用）。
- **微調語音資料集**：`CC0-1.0` — [JacobLinCool/common_voice_25_zh-TW_taiwan_accent](https://huggingface.co/datasets/JacobLinCool/common_voice_25_zh-TW_taiwan_accent)。
- **底層模型與執行期**：[simulacra-inc/chibi-tts](https://github.com/simulacra-inc/chibi-tts) 與 [simulacra-inc/chibi-runtime](https://github.com/simulacra-inc/chibi-runtime)（源自 n4ze3m 的 [tiny-voca](https://github.com/n4ze3m/tiny-voca)）。
