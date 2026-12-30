# `luroufan-tts`: 台灣國語版 `mili-tts` 建置報告

本專案將 [kevinzhow/mili-tts](https://github.com/kevinzhow/mili-tts)（4.6M 參數端側中文語音合成模型）完整改編為台灣國語版本 **`luroufan`**，同時完成：
1. **前端讀音台灣化**（`zh_frontend` 字典編譯、停用兒化音、非大陸化輕聲還原、台灣特例鎖定為 `FixedSpan` 防止 `mili-yomi-zh` 覆蓋）。
2. **聲學模型台灣口音微調**（從 `Common Voice 25 zh-TW` 台灣口音版挑選最乾淨單一講者，走完特徵提取、`MFA mandarin_mfa v3.0` 強制對齊、`tone_gate.py` 稽核，並在 Apple M4 Pro MPS 上完成 **0% vs 10% 北方回放資料** A/B 微調對照實驗）。

---

## 1. 台灣前端修改（`zh_frontend`）

所有詞條鍵值皆依 `OpenCcT2S` 轉換後的簡體字形撰寫，確保繁體／簡體輸入在訓練與推論使用完全同一套前端（zero train-inference skew）。

| 檔案 | 修改內容 |
|---|---|
| `zh_frontend/tools/compile_data.py` | 1. 還原 `CURATED_OVERRIDES` 中偏大陸的輕聲詞為台灣完整聲調（如 `喜欢→xǐ huān`、`朋友→péng yǒu`、`东西→dōng xī`、`时候→shí hòu`、`明白→míng bái`、`清楚→qīng chǔ`、`事情→shì qíng`、`眼睛→yǎn jīng`、`衣服→yī fú`、`便宜→pián yí`、`丈夫→zhàng fū` 等）；保留親屬疊字、語助詞與真正 `子/頭` 輕聲詞。<br>2. 新增 `TAIWAN_OVERRIDES`（`垃圾→lè sè`、`星期→xīng qí`、`研究→yán jiù`、`企業→qì yè`、`品質→pǐn zhí`、`危險→wéi xiǎn`、`攻擊→gōng jí`、`法國→fà guó`、`俄羅斯→è luó sī`、`發酵→fā xiào`、`角色→jiǎo sè`、`曝光→pù guāng`、`步驟→bù zòu`、`儲存→chú cún`、`塑膠→sù jiāo`、台灣地名與飲食詞彙等）。<br>3. 新增 `TAIWAN_SINGLE_CHAR_DEFAULTS`（16 字：`期/微/企/击/伪/谁/崖/筑/绩/谊/暂/塑/寂/液/骤/储`）。<br>4. 在 `normalize_yi_bu` 將上游詞典中的 `er5` 統一還原為 `er2`。<br>*備註*：`zh-l1-1` 的固定 38 韻母表不含 `iai`，因此 `崖` 採用標準兼容讀音 `yá` (`ya2`)。 |
| `zh_frontend/src/erhua.rs` | 清空 `ERHUA_LIST`，全面停用兒化音縮讀，`儿/兒` 固定保留 `er2`。 |
| `zh_frontend/src/lib.rs` | 在 `to_zh_l1_with_neural` 攔截 `mili-yomi-zh` 輸出的 `py == "r5"`，禁止神經模型重新注入兒化音。 |
| `zh_frontend/src/tw_overrides.rs`（新增） | 在 `g2p::resolve_hanzi_words` 尾端將台灣特例片語、連接詞 `和→han4`（排除 `和平/和谐/温和` 等鎖定片語）、`er5→er2` 防護及單字台灣讀音標記為 `ResolutionSource::FixedSpan`（同時保留 `no_sandhi = false` 讓 `一/不/三聲連讀` 變調正常運作），使大陸訓練的 `mili-yomi-zh` 無法覆蓋台灣讀音，但仍保留一般多音字消歧與 `#1/#2` 停頓預測。 |
| `zh_frontend/src/bin/zh_frontend.rs`<br>`src/mili_tts/mili_tts_zh/text.py`<br>`src/mili_tts/mili_tts_zh/infer.py` | 新增 `--yomi <gguf>`（與環境變數 `MILI_YOMI_GGUF`）支援，使特徵準備、MFA 對齊、標註建立與 CLI 推論都能一致啟用 `FixedSpan` 保護版 `mili-yomi-zh`。 |
| `zh_frontend/tests/taiwan_mandarin.rs`（新增） | 驗證純規則模式與載入 `mili-yomi-zh-q8_0.gguf` 模式下的 26 個台灣讀音／零兒化／連讀案例、一般多音字（`銀行/行走/彈琴/子彈/重複/重量`）及 `#1/#2` 停頓輸出。 |

- 重編字典結果：合併 `413,469` 詞條、delta 過濾 `33,949` 詞條、`lexicon.bin` `1,001,976` B。
- 測試驗證：`RUSTFLAGS="-D warnings" cargo test --release --all-features` **49 passed / 0 failed / 0 warnings**（`adversarial_500`、`forensics_fixes`、`neural_yomi`、`dialogue_punctuation`、`counted_lines`、`timestamps`、`taiwan_mandarin` 全數通過）。

---

## 2. 台灣語料篩選與對齊稽核

資料來源：[JacobLinCool/common_voice_25_zh-TW_taiwan_accent](https://huggingface.co/datasets/JacobLinCool/common_voice_25_zh-TW_taiwan_accent)（`CC0-1.0`，`validated` 5 個 parquet 分片共 80,556 句 / 1,736 位講者；經元資料過濾後 53,058 句）。

### 候選講者音質審查（前 5 名）

| Rank | `client_id` 前綴 | 性別 / 年齡 | 唯一句數 | 有聲時數 | `tw_p` | `aln` | SNR (dB) | HF 比 (dB) | F0 (Hz / IQR) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **選中** | **`7f33d4489734`** | **male / thirties** | **1,601** | **0.99 h** | **0.986** | **0.939** | **31.5** | **-16.8** | **103.0 / 25.8** |
| 2 | `198e55e6aec3` | male / fourties | 1,325 | 0.87 h | 0.970 | 0.948 | 40.8 | -27.3 | 142.6 / 42 |
| 3 | `2181e408e452` | male / fourties | 983 | 0.76 h | 0.958 | 0.911 | 58.6 | -18.1 | 173.7 / 46 |
| 4 | `5d304e7482d5` | male / twenties | 1,208 | 0.74 h | 0.944 | 0.853 | 46.0 | -13.4 | 122.6 / 19 |
| 5 | `9e0b9915a201` | female / fourties | 951 | 0.70 h | 0.957 | 0.876 | 70.5* | -35.5 | 218.3 / 45 |

*註：`9e0b9915a201` 之極高 SNR 來自 noise gate 數位零值，高頻能量比 -35.5 dB 明顯偏悶；`7f33d4489734` 同時具備最大語料量、最高台灣口音機率（0.986）、寬頻清晰音質（HF -16.8 dB）與最自然的基頻動態（IQR 25.8 Hz），且無削波（clip = 0.0）。*

### 前處理與對齊管線統計
- **重取樣與清理**（`scripts/select_cv25_speaker.py`）：`soxr HQ` 24 kHz 單聲道 PCM16、去直流偏移、RMS -20 dBFS（峰值 ≤ -1 dBFS），剔除 28 句低 SNR，保留 **1,573 句 / 96.39 分鐘（1.607 h）**，零跨集合文本洩漏（train 1,373 / val 100 / test 100）。
- **聲學特徵提取**（`scripts/prepare_tw_dataset.py --stage features`）：**1,573 / 1,573 通過**（0 rejected，28s）。
- **MFA 強制對齊**（`mandarin_mfa v3.0`，`--single_speaker`，搭配 `zh-frontend --yomi`）：**1,573 / 1,573 對齊成功（100.0%）**（100.2s）。
- **`tone_gate.py` 聲調稽核**：**1,479 / 1,573 通過（94.02%，音節標記率 4.95%）**。前 30 名被標記音節皆屬自然口語協同發音或句尾語調傾斜（`一/要/有/於/議/我/年/...`），無漏網的系統性台灣讀音規則差異。
- **最終標註資料集**（`data/m2_tw_speaker/annotations/`）：train **1,290** / validation **92** / test **88**（訓練集僅額外排除 9 句 `overlong_phone` / `vowels_not_voiced` / `implausible_rate`）。
- **F0 最近鄰錨點講者**（對比 `tw_f0 = 103.7 Hz`）：`luroufan=SSB1187,SSB0603,SSB1328,SSB0434`（115.8 / 118.5 / 124.2 / 127.5 Hz）。
- **~10% 北方回放對照集**（`data/m2_tw_plus_replay10/`）：從 `base/replay/` 輪詢抽樣 148 句（100% MFA 對齊），經 `scripts/merge_m2_datasets.py` 硬連結驗證合併（train 1,419 / 130 講者、val 111 / 20 講者、test 88 台灣保留集）。

---

## 3. 微調實驗與 A/B 比較（M4 Pro MPS）

自 `assets_hf/mili-tts/base/last.pt`（step `60,000`，165 講者）分支微調，新增 `luroufan`（共 166 講者，`phase_noise=0.0`），並修復 `src/mili_tts/mili_tts_zh/train.py` 中 CUDA 存檔之 `fused=True` / `channels_last` 優化器狀態在 MPS 載入時的相容性問題（`_normalize_optimizer_for_device`）。

- **訓練設定**：`--amp bf16`、`--lr-schedule cosine`、`--learning-rate 1e-4`、`warmup=200`、`batch_frames=9000`、`max_batch=32`、`vocoder_crop_frames=64`、`crops=1`、`gan_scale_every=4`、`--steps 62000`（+2,000 步 ≈ 36 epochs）、`--save-every 500 --save-milestones`。
- **MPS 吞吐量**：`Run A` 耗時 **31m19s**（穩態 ~1.10 steps/s）；`Run B` 耗時 **31m00s**。

### 客觀指標對照表（20 句未見台灣評測集 `data/eval_tw_20.txt` + 保留測試集 `test.jsonl`）

| 模型 | `Accent Detective` 平均 `tw_prob` | 平均 `tw_logit` | `test` `pred_mel` ↓ | `test` `pred_stft` ↓ | `test` `pitch_err` (ST) ↓ | `test` `dur_err` ↓ | 音訊健康 (RMS / 靜音比) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 基準線：台灣前端 + 北方基地 `SSB1187` | `0.0179` (1.8%) | `-4.298` | — | — | — | — | 0.0811 / 0.174 |
| **Run A（0% 回放，勝出）** `with_yomi` | **`0.9322` (93.2%)** | **`+3.640`** | **`0.6847`** | **`1.5707`** | **`1.4240`** | **`0.0799`** | 0.0846 / 0.215 |
| Run A（0% 回放）`rule_only` | `0.9294` (92.9%) | `+3.636` | — | — | — | — | 0.0842 / 0.216 |
| Run B（10% 北方回放）`with_yomi` | `0.9112` (91.1%) | `+3.224` | `0.6926` | `1.5787` | `1.4385` | `0.0844` | 0.0772 / 0.221 |
| *參考：真實講者 `7f33d4489734` 保留集天花板* | *`0.9885` (98.9%)* | — | — | — | — | — | — |

### 關鍵結論
1. **只改前端不夠**：搭配北方基地聲學模型（`SSB1187`），即使讀音規則全改為台灣，口音偵測仍只有 **1.79%**。
2. **雙邊改造效果顯著**：台灣前端 + 單講者微調後，台灣口音機率躍升至 **93.22%**（中位數 **0.9863**、最高 **0.9956**，逼近真實講者天花板 `0.9885`；20 句中 16 句 ≥ 0.90，僅含英文縮寫句 `AI和TTS模型...` 為 `0.322`）。
3. **0% 回放全面勝過 10% 北方回放**：即使只混入 10% 的北方回放資料，台灣口音機率就下降 **-2.1 pp（-0.416 log-odds）**，且保留測試集的 mel、STFT、pitch、duration 四項聲學誤差全數變差。
4. **`FixedSpan` 保護有效**：Run A 在 `with_yomi`（`0.9322`）與 `rule_only`（`0.9294`）間維持一致台灣口音，確認大陸訓練的 `mili-yomi-zh` 未覆蓋台灣讀音。
5. **Run A 里程碑單調收斂**：`60500` (`mel=0.7249`) → `61000` (`0.6855`) → `61500` (`0.6794`) → `62000` (`0.6768`)，無過擬合跡象。

---

## 4. 產出檔案與驗證

### 匯出模型（GGUF v3, layout-2, `CC0-1.0`）
- **Q8_0（原生推薦）**：[luroufan-tw-q8_0.gguf](file:///Volumes/1Tb/projects/luroufan-tts/outputs/luroufan-tw-q8_0.gguf) — `5,054,720` B（`4.82 MiB`，184 tensors，44 KV）
- **Q4_1（瀏覽器 WASM 推薦）**：[luroufan-tw-q4_1.gguf](file:///Volumes/1Tb/projects/luroufan-tts/outputs/luroufan-tw-q4_1.gguf) — `3,102,560` B（`2.96 MiB`，184 tensors，44 KV）
- **10% 回放對照版（Q8_0）**：[luroufan-tw-runnerup-q8_0.gguf](file:///Volumes/1Tb/projects/luroufan-tts/outputs/ab_comparison/luroufan-tw-runnerup-q8_0.gguf) — `5,054,720` B（`4.82 MiB`）
- **PyTorch 檢查點**：`runs/tw_replay0/model/`（`model.safetensors` + `config.json`）

### 試聽樣本（24 kHz WAV，對應 `data/eval_tw_20.txt`）
- 勝出模型（0% 回放 + `FixedSpan` 保護 `mili-yomi-zh`）：`outputs/samples/winner_with_yomi/tw_01.wav` ~ `tw_20.wav`
- 勝出模型（0% 回放 + 純規則前端 A/B）：`outputs/samples/winner_rule_only/tw_01.wav` ~ `tw_20.wav`
- 對照模型（10% 回放 + `mili-yomi-zh`）：`outputs/samples/runner_up_with_yomi/tw_01.wav` ~ `tw_20.wav`
- 基準線（台灣前端 + 北方基地 `SSB1187`）：`outputs/samples/baseline_north_anchor_tw_frontend/tw_01.wav` ~ `tw_20.wav`
- CLI 單句驗證檔：[cli_smoke_luroufan.wav](file:///Volumes/1Tb/projects/luroufan-tts/outputs/samples/cli_smoke_luroufan.wav)（6.66s）

### 測試結果
- Rust：`RUSTFLAGS="-D warnings" cargo test --release --all-features` — **49 passed / 0 failed / 0 warnings**
- Python：`PYTHONPATH=src .venv/bin/pytest tests/` — **64 passed / 0 failed**

---

## 5. 使用方式

### Python CLI 合成台灣國語語音
```sh
.venv/bin/mili-tts-zh speak \
  --model runs/tw_replay0/model \
  --yomi assets_hf/mili-tts/mili-yomi-zh/mili-yomi-zh-q8_0.gguf \
  --voice luroufan \
  --text "今天星期三，我們去台北吃滷肉飯，記得把垃圾拿去丟掉。" \
  --output outputs/demo.wav
```

### 純規則模式（不載入 `mili-yomi-zh`）
移除 `--yomi ...` 參數即可。

### 建置瀏覽器 WASM Demo
需先安裝 `wasm32-unknown-unknown` target 與 `wasm-bindgen` 0.2.130，再執行：
```sh
node web/build.mjs \
  assets_hf/mili-tts/mili-yomi-zh/mili-yomi-zh-q4_1.gguf \
  outputs/luroufan-tw-q8_0.gguf
python3 -m http.server --directory web/dist
```

---

## 6. 可愛年輕台灣女聲版（`luroufan_girl`）

為提供明亮活潑的年輕女生聲線，後續補齊下載 `Common Voice 25 zh-TW` 其餘 3 個 `other-*.parquet` 分片（全部 8 個分片共 126,273 句 / 2,156 位講者），篩選 `female_feminine` / 未標註且高頻清晰、基頻明亮的候選人。

### 講者篩選與前處理
- **選中講者**：**`e541d2dbad0a`**（`female_feminine / twenties`）
  - 唯一乾淨語料：**1,044 句 / 43.49 分鐘（0.725 h）**，0 句丟棄（`train=884 / val=80 / test=80`）
  - 音質與音色：`F0 = 249.1 Hz`（**`IQR = 87.1 Hz`**，抑揚頓挫豐富）、`HF = -13.04 dB`（寬頻清晰不悶）、`SNR = 62.53 dB`、`clip = 0.0`、`mean_tw_prob = 0.9805`
  - 其他前 3 名試聽候選（`e541d2dbad0a`、`8dd0a7744307`、`13e841574ead`）樣本已匯出於 `outputs/female_candidates/`。
- **MFA 強制對齊**（`mandarin_mfa v3.0`，`--single_speaker`，`zh-frontend --yomi`）：**1,044 / 1,044（100.0%）**（32.8s）。
- **`tone_gate.py` 稽核**：**884 / 1,044 通過（84.67%，音節標記率 10.31%）** → 最終 `data/m2_tw_girl/annotations/`：`train=755 / val=64 / test=65`（0 rejected）。
- **F0 最近鄰女聲錨點**（對比 `tw_f0 = 250.8 Hz`，誤差僅 0.1–0.5 Hz）：`luroufan_girl=SSB0913,SSB1956,SSB0565,SSB1878`。

### 微調結果（0% 回放，BF16，2,000 步 / 31m13s，M4 Pro MPS）

| 模型 / 里程碑 | `Accent Detective` 平均 `tw_prob` ↑ | 平均 `tw_logit` ↑ | `val` `pred_mel` ↓ | `val` `pred_stft` ↓ | `val` `pitch_err` (ST) ↓ | 合成 F0 (Hz / IQR) |
|---|---:|---:|---:|---:|---:|---:|
| 女聲基準線：台灣前端 + 北方 `SSB0913` | `0.0145` (1.5%) | `-4.415` | — | — | — | — |
| `step_060500` | `0.6672` (66.7%) | `+0.876` | `0.8158` | `1.8417` | `1.900` | 237.0 / 74.1 |
| `step_061000` | `0.7224` (72.2%) | `+1.245` | `0.8130` | `1.8431` | `1.850` | 237.4 / 78.4 |
| `step_061500` | `0.7254` (72.5%) | `+1.254` | `0.8047` | `1.8390` | `1.852` | 238.2 / 78.5 |
| **`step_062000`（匯出，`with_yomi`）** | **`0.7551` (75.5%)** | **`+1.421`** | **`0.8017`** | **`1.8340`** | **`1.840`** | **236.6 / 77.0** |
| `step_062000`（`rule_only`） | `0.7542` (75.4%) | `+1.372` | — | — | — | — |
| *參考：真實講者 `e541d2dbad0a` 保留集天花板* | *`0.9875` (98.8%)* | — | — | — | — | *249.1 / 87.1* |

- **保留測試集（`data/m2_tw_girl/annotations/test.jsonl`）**：`pred_mel = 0.8089`、`pred_stft = 1.8372`、`pitch_err = 1.9815 ST`、`voicing_accuracy = 96.16%`、`dur_err = 0.1055`。
- **觀察**：四個里程碑的口音機率與聲學誤差皆呈現單調進步且尚未過擬合，未來若希望台灣口音再逼近天花板（0.9875），可再從 `runs/tw_girl_replay0/last.pt` 續訓至 64,000 步。

### `luroufan_girl` 產出檔案與 CLI
- **GGUF Q8_0（原生推薦）**：[luroufan-girl-tw-q8_0.gguf](file:///Volumes/1Tb/projects/luroufan-tts/outputs/luroufan-girl-tw-q8_0.gguf) — `5,054,720` B（`4.82 MiB`，GGUF v3，184 tensors，44 KV）
- **GGUF Q4_1（瀏覽器 WASM）**：[luroufan-girl-tw-q4_1.gguf](file:///Volumes/1Tb/projects/luroufan-tts/outputs/luroufan-girl-tw-q4_1.gguf) — `3,102,560` B（`2.96 MiB`，GGUF v3，184 tensors，44 KV）
- **PyTorch 檢查點**：`runs/tw_girl_replay0/model/`
- **試聽樣本（24 kHz WAV）**：
  - `outputs/samples/girl_with_yomi/tw_01.wav` ~ `tw_20.wav`（`FixedSpan` 保護 `mili-yomi-zh`）
  - `outputs/samples/girl_rule_only/tw_01.wav` ~ `tw_20.wav`（純規則前端對照）
  - [cli_smoke_luroufan_girl.wav](file:///Volumes/1Tb/projects/luroufan-tts/outputs/samples/cli_smoke_luroufan_girl.wav)（8.73s）

```sh
.venv/bin/mili-tts-zh speak \
  --model runs/tw_girl_replay0/model \
  --yomi assets_hf/mili-tts/mili-yomi-zh/mili-yomi-zh-q8_0.gguf \
  --voice luroufan_girl \
  --text "哈囉！今天星期三，我們一起去台北西門町逛街吃滷肉飯好不好？記得把垃圾拿去丟掉喔！" \
  --output outputs/demo_girl.wav
```

---

## 7. 一般台灣發音與文本正規化（TN）全面審查修正

針對超過 500 筆台灣日常讀音、地名、飲食、`和`-複合詞、輕聲詞、電話/貨幣/單位/溫度/時間案例進行全面稽核（純規則與 `mili-yomi-zh` 雙模式），完成以下修正（沿用同一套 `zh-l1-1` 72 音素表，無需重訓模型）：

1. **系統性清除上游大陸輕聲詞漏網（`zh_frontend/tools/compile_data.py`）**：
   - 在 `ingest_phrase_file` 自動還原非允許輕聲字（僅保留 `的了着过吗呢吧啊啦嘛呀哦喔哟们么子头个得地` 與疊字）為預設完整聲調，一次清掉 **1,952 筆** 大陸輕聲漏網（`點心/麻煩/護士/後面/爽快/核桃/咳嗽/行李/窗戶/尾巴/嘴巴/老實/邏輯/學生會/...`），並略過 8 筆上游錯標詞條（如 `一定地: yí deng de`）。
   - 修正 2 筆台灣聲調誤植：`諷刺→fèng cì`（原 `fěng cì`）、`脊椎→jí zhuī`（原 `jǐ zhuī`）。
   - 單字台灣預設擴充至 **37 字**（新增 `危/酵/亚/剖/突/惜/迹/夕/昔/携/框/堤/讽/脊/档/拙/汐/息/拥/综/喔`）。
2. **`FixedSpan` 防護與 `和` / `蛤` 修正（`zh_frontend/src/tw_overrides.rs`）**：
   - 補齊 27 組受保護 `和`-複合詞（`中和/永和/太和/共和/共和國/和牛/和風/和室/和聲/和氣/和服/和紙/和食/和弦/和解/和尚/和諧/和平/和緩/和藹/和睦/溫和/柔和/平和/飽和/總和/調和/附和/唱和/應和`），並限制連接詞 `和→han4` 不得位於句首或句尾，徹底消除誤判。
   - 補齊台灣地名（`木柵/中和/永和/汐止/中壢/斗六/大埔/埔里/鹽埕/楠梓/苓雅/石碇/太麻里/瑞穗/頭份/馬祖`）、飲食與多音字（`蚵仔煎/蚵仔麵線/肉燥飯/刈包/甜不辣/麻糬/碗粿/草仔粿/下載/遊說/重創/教授`），並新增口語單字 `蛤→ha2`（保留 `蛤蜊/蛤蟆`）。
3. **台灣文本正規化（`zh_frontend/src/tn.rs`）**：
   - **電話全面停用 `yao1` 改用 `yi1`**：新增台灣手機 `09XX-XXX-XXX`、免付費 `0800-XXX-XXX`、三段式市話 `02-XXXX-XXXX`、短碼專線（`110/119/113/165/1922/1999/1955/1966`）與 `台北101`。
   - **貨幣**：`NT$` / `NTD` / `TWD` → `新台幣...元`。
   - **單位**：`km→公里`、`cm→公分`、`kg→公斤`、`m→公尺`、`L→公升`、`km/h→公里每小時`、`m/s→公尺每秒`。
   - **溫度與時間**：`25℃→攝氏二十五度`、`-5.5℃→攝氏零下五點五度`、`2點→兩點`（3-3 變調為 `liang2 dian3`）。

### 複核與驗證結果
- **67 項關鍵複核案例**：`with_yomi` 與 `rule_only` **100% 一致、0 項分歧**，全數符合台灣國語標準讀音。
- **Rust**：`RUSTFLAGS="-D warnings" cargo test --release --all-features` — **49 passed / 0 failed / 0 warnings**
- **Python**：`PYTHONPATH=src .venv/bin/pytest tests/` — **64 passed / 0 failed**
- **10 句台灣發音展示音檔**（`luroufan_girl` + 升級版 `zh-frontend --yomi`）：`outputs/samples/girl_tw_review/tw_01.wav` ~ `tw_10.wav`（總長 `66.98s`，`all_finite=True`，`rms=0.0832`，`clip=0.0`，`Accent Detective` 平均 `tw_prob=0.6564` / `logit=+0.903`，對應 [eval_tw_pronunciation_review.txt](file:///Volumes/1Tb/projects/luroufan-tts/data/eval_tw_pronunciation_review.txt)）。
