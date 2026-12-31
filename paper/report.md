# Luroufan-TTS v3.1 Workshop Paper — Report & Provenance

## 1. Claim–Evidence Map
| Claim | Exact Metric / Provenance | Source |
| :--- | :--- | :--- |
| Frontend `luroufan-yomi` v2.1 `q4_1` beats dictionary baseline & is lossless vs `q8_0` | Dict (`OpenCC+pypinyin+jieba`): `both=87.94%`, `brk=92.08%`; `q4_1` (no ov. & full) = `q8_0`: `syl=854/862 (99.07%)`, `tone=847/862 (98.26%)`, `both=847/862 (98.26%)`, `brk=726/770 (94.29%)`, `spurious_#2=0` | `paper/exact_stats.json` → `yomi_v2_1`, `yomi_baselines` |
| Total first-visit web download is 3.32 MiB raw / 3.02 MiB gzip | `332,453 + 1,454,560 + 1,699,040 = 3,486,053 B` (`3,167,884 B` gz) | `paper/exact_stats.json` → `payload` |
| High-LR GAN fixes v3 robotic buzz and clipping | Discriminator `0.4776 → 0.4031` (base) `→ 0.3720` (`step_040500`), `clip=0`, `flat_4.5_10k: 0.4191 → 0.4620` (`q2_lm`) / `0.4791` (`q4_1`) | `paper/exact_stats.json` → `curves`, `systems` |
| Budget-neutral repacking frees 82,560 B with negligible loss | `reclaim_val_delta = +0.000180`, upgrades `tokens`, `prosody_stack.blocks.{0,1}.attention.qkv` → `Q4_1`, final size `1,699,040 B` (`-8.9 KiB` vs baseline `Q2_LM`) | `paper/exact_stats.json` → `repack_plan` |
| Independent Whisper CER confirms zero intelligibility loss | `Q2_QAT`: `3.66%` (`27/737`) all / `2.71%` (`15/553`) pure-ZH, equal to `Q4_1` (`2.71%`) and `v1` (`2.71%`), all pairwise $p_{\mathrm{Holm}}\ge 0.54$ | `paper/exact_stats.json` → `whisper_cer` |
| `Q2_QAT` beats v1, v3, PTQ `Q2_LM`, and `Q2_MIXED` on matched `N=30` | `0.9077` vs `0.5987` (`p_Holm=9.31e-9`), `0.8201` (`9.72e-6`), `0.7804` (`2.24e-8`), `0.8667` (`1.26e-4`) | `paper/exact_stats.json` → `paired_vs_q2_qat400_repacked` |
| `Q2_QAT` (1.62 MiB) matches `Q4_1` (2.96 MiB) & FP32 teacher (17.4 MiB) | vs `Q4_1`: `+0.0062`, `p_TOST=5.19e-4`; vs FP32 teacher (`0.9005`, CER `3.66%/2.89%`): `+0.0072`, `p_TOST=3.67e-4` | `paper/exact_stats.json` → `reviewer_ablations` |
| Targeted QAT-400 controls isolate distillation & repacking | No-distill: `val_mel=0.7951` (vs `0.7926`), CER `3.93%/2.89%`, accent `0.9131` (`p_TOST=7.84e-4`); Pure QAT-400: `1,708,192 B`, `71.7× RT` (vs `76.0×`), accent `0.8990` (`p_TOST=4.93e-3`) | `paper/exact_stats.json` → `reviewer_ablations` |

## 2. Figures
- `paper/figures/fig1_architecture.{pdf,png}` — Pure `chibi-runtime` pipeline, budget-neutral repacking inset, and end-to-end payload comparison. Visually inspected via `read_file`.
- `paper/figures/fig2_ablation_and_training.{pdf,png}` — (a) Size–quality Pareto frontier (`N=30`, 95% CI, `±0.03` equiv. band); (b) High-LR GAN discriminator calibration; (c) 2-bit QAT validation mel recovery. Visually inspected via `read_file`.

## 3. Limitations & Next Steps
- Punctuation sparsity in CV25 `girl_929` (`,`: 7, `?`: 10, `!`: 3) → future punctuation replay + explicit runtime prosody modulation.
- Automated Accent Detective proxy vs. blind human MOS study.
- Single-speaker web deployment (`luroufan_girl`).
- No dedicated integer SIMD lookup kernel for `Q2_LM` yet (`76×` vs `91×` RT for `Q4_1`).

## 4. Reproducibility
```bash
.venv/bin/python paper/compute_exact_stats.py
/opt/homebrew/Caskroom/miniforge/base/bin/python3 paper/make_figures.py
cd paper && tectonic -X compile main.tex --keep-logs
```
