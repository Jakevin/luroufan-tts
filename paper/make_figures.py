#!/usr/bin/env python3
"""Generate publication-quality Okabe-Ito 300 DPI figures (dual PDF + PNG) from paper/exact_stats.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STATS_PATH = ROOT / "paper" / "exact_stats.json"
FIG_DIR = ROOT / "paper" / "figures"

# Okabe-Ito colorblind-safe palette
C_BASE = "#333333"
C_MUTED = "#8A8F98"
C_BLUE = "#0072B2"
C_GREEN = "#009E73"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_PURPLE = "#CC79A7"
C_BG_BLUE = "#EAF3FA"
C_BG_GREEN = "#E8F6F1"
C_BG_ORANGE = "#FDF3DF"
C_BG_GRAY = "#F3F4F6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_fig1(stats: dict) -> None:
    fig = plt.figure(figsize=(7.6, 4.15))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.44)

    # Top panel: End-to-end architecture + byte-neutral repack inset
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 3.65)
    ax.axis("off")
    ax.set_title("(a) Browser-Native Pure chibi-runtime Pipeline and Budget-Neutral Q2_QAT Repacking", loc="left", pad=4)

    def box(x, y, w, h, title, sub, fc, ec, lw=1.2, title_fs=7.6, sub_fs=6.2, ty=0.77, sy=0.33):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.11",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * ty, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color="#1A1A1A")
        ax.text(x + w / 2, y + h * sy, sub, ha="center", va="center",
                fontsize=sub_fs, color="#333333", linespacing=1.25)

    def arrow(x1, y1, x2, y2, color=C_BASE, lw=1.2):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=4.5,head_width=2.8",
            color=color, linewidth=lw, mutation_scale=1.0,
        ))

    box(0.08, 1.80, 1.48, 1.38, "Trad. Chinese", "Raw input text\n(local only)", C_BG_GRAY, "#666666")
    box(1.90, 1.80, 2.22, 1.38, "luroufan-yomi v2.1", "6L RoPE Transformer\nq4_1 (1.39 MiB) + OOV\n0 jieba / 0 OpenCC", C_BG_BLUE, C_BLUE)
    box(4.46, 1.80, 2.42, 1.38, "ChibiTTS Q2_QAT", "4.55M TW-native base\n400-step STE QAT\n1.62 MiB (0 clipping)", C_BG_GREEN, C_GREEN, lw=1.55)
    box(7.22, 1.80, 1.62, 1.38, "Source-Filter", "24 kHz pulse+noise\nVocoder (q8)", C_BG_ORANGE, C_ORANGE)
    box(9.18, 1.80, 1.34, 1.38, "WAV Audio", "76x real-time\nWASM relaxed", C_BG_GRAY, "#666666")

    arrow(1.62, 2.49, 1.84, 2.49)
    arrow(4.18, 2.49, 4.40, 2.49)
    arrow(6.94, 2.49, 7.16, 2.49)
    arrow(8.90, 2.49, 9.12, 2.49)

    # Byte-neutral repack callout strip beneath acoustic model
    strip = FancyBboxPatch(
        (1.65, 0.14), 7.65, 1.18,
        boxstyle="round,pad=0.04,rounding_size=0.09",
        facecolor="#F8FAFB", edgecolor=C_GREEN, linewidth=1.0, linestyle="--",
    )
    ax.add_patch(strip)
    ax.text(5.47, 1.07, "Zero-Rust-Change Budget-Neutral Repacking  (1,699,040 B vs. 1,708,160 B baseline)",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_GREEN)

    box(1.88, 0.25, 2.38, 0.58, "Reclaim 80.6 KiB", "voc: q8 | 7 small: f16", "#FFF5F0", C_VERM, lw=0.95, title_fs=6.7, sub_fs=5.9, ty=0.69, sy=0.29)
    box(4.62, 0.25, 1.72, 0.58, "0/1 Knapsack", "47-tensor val sweep", C_BG_GRAY, "#666666", lw=0.95, title_fs=6.7, sub_fs=5.9, ty=0.69, sy=0.29)
    box(6.70, 0.25, 2.38, 0.58, "Upgrade 3 -> Q4_1", "tokens + prosody.{0,1}.qkv", C_BG_GREEN, C_GREEN, lw=0.95, title_fs=6.7, sub_fs=5.9, ty=0.69, sy=0.29)
    arrow(4.32, 0.54, 4.56, 0.54, color=C_VERM, lw=1.0)
    arrow(6.40, 0.54, 6.64, 0.54, color=C_GREEN, lw=1.0)
    arrow(5.67, 1.38, 5.67, 1.74, color=C_GREEN, lw=1.05)

    # Bottom panel: Stacked first-visit web payload bars (raw MiB)
    ax2 = fig.add_subplot(gs[1])
    labels = ["v3.1 Q2_QAT\n(ours, web default)", "v3.1 Q2_MIXED\n(intermediate)", "v1 Legacy\n(mili-tts WASM)"]
    p = stats["payload"]
    v1 = p["v1_legacy_relaxed_total"]
    wasm = [p["wasm_relaxed"]["raw"] / 1048576, p["wasm_relaxed"]["raw"] / 1048576, v1["wasm_relaxed"] / 1048576]
    yomi = [p["yomi_v2_1_q4_1"]["raw"] / 1048576, p["yomi_v2_1_q4_1"]["raw"] / 1048576, v1["yomi_q2_lm"] / 1048576]
    voice = [p["voice_v3_1_q2_qat"]["raw"] / 1048576, p["voice_v3_1_q2_mixed"]["raw"] / 1048576, v1["voice_q2_lm"] / 1048576]

    y = np.arange(len(labels))
    h = 0.56
    ax2.barh(y, wasm, height=h, color=C_ORANGE, label="WASM runtime")
    ax2.barh(y, yomi, left=wasm, height=h, color=C_BLUE, label="Frontend (yomi GGUF)")
    ax2.barh(y, voice, left=np.array(wasm) + np.array(yomi), height=h, color=C_GREEN, label="Acoustic voice GGUF")

    totals = np.array(wasm) + np.array(yomi) + np.array(voice)
    extra = ["  (3.02 MiB gzip, N=30: 0.908)", "  (3.64 MiB gzip, N=30: 0.867)", "  (N=30: 0.599)"]
    for i, tot in enumerate(totals):
        ax2.text(tot + 0.06, i, f"{tot:.2f} MiB{extra[i]}", va="center", ha="left",
                 fontsize=7.2, fontweight="bold" if i == 0 else "normal", color="#1A1A1A")
        if wasm[i] >= 0.45:
            ax2.text(wasm[i] / 2, i, f"{wasm[i]:.2f}", va="center", ha="center", fontsize=6.5, color="white", fontweight="bold")
        if yomi[i] >= 0.55:
            ax2.text(wasm[i] + yomi[i] / 2, i, f"{yomi[i]:.2f}", va="center", ha="center", fontsize=6.5, color="white", fontweight="bold")
        if voice[i] >= 0.65:
            ax2.text(wasm[i] + yomi[i] + voice[i] / 2, i, f"{voice[i]:.2f}", va="center", ha="center", fontsize=6.5, color="white", fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 6.25)
    ax2.set_xlabel("First-Visit Raw Download Size (MiB, WASM relaxed build)")
    ax2.set_title("(b) End-to-End Browser Payload Comparison", loc="left", pad=16)
    ax2.legend(loc="lower center", frameon=False, ncol=3, bbox_to_anchor=(0.48, 0.99), fontsize=7.2)
    ax2.grid(axis="x", linestyle=":", alpha=0.45, color=C_MUTED)
    ax2.set_axisbelow(True)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig1_architecture.pdf")
    fig.savefig(FIG_DIR / "fig1_architecture.png", dpi=300)
    plt.close(fig)


def make_fig2(stats: dict) -> None:
    sys_d = stats["systems"]
    fig = plt.figure(figsize=(7.8, 3.10))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.58, 0.92, 0.92], wspace=0.46)

    # Panel (a): Size vs N=30 matched TW accent probability Pareto plot
    ax1 = fig.add_subplot(gs[0])
    plot_specs = [
        ("v1_q2_lm", "v1 Q2_LM", C_MUTED, "x", (8, -2), "left"),
        ("base_q2_lm", "v3.1 Q2_LM (PTQ)", C_ORANGE, "o", (9, -15), "left"),
        ("q2_imatrix", "Q2 imatrix", C_ORANGE, "s", (9, -6), "left"),
        ("v3_q2_lm", "v3 low-LR", C_VERM, "^", (9, 1), "left"),
        ("q2_repacked", "repack", C_PURPLE, "D", (8, 5), "left"),
        ("base_q2_mixed", "v3.1 Q2_MIXED", C_BLUE, "o", (0, -39), "center"),
        ("base_q4_1", "v3.1 Q4_1", C_BLUE, "s", (2, -31), "right"),
        ("q2_qat400_repacked", "v3.1 Q2_QAT (ours)", C_GREEN, "*", (10, 12), "left"),
    ]
    for key, label, color, marker, offset, ha in plot_specs:
        s = sys_d[key]
        x = s["bytes"] / 1048576
        y = s["n30_mean"]
        lo, hi = s["n30_ci95"]
        ms = 11.0 if marker == "*" else 5.8
        z = 5 if key == "q2_qat400_repacked" else 3
        ax1.errorbar(
            x, y, yerr=[[y - lo], [hi - y]],
            fmt=marker, color=color, markersize=ms, capsize=2.3, elinewidth=0.95, zorder=z,
        )
        # Subtle leader lines for moved labels
        if key in ("q2_repacked", "base_q2_lm", "q2_qat400_repacked", "base_q2_mixed", "base_q4_1"):
            ax1.annotate(
                label, (x, y), xytext=offset, textcoords="offset points",
                fontsize=6.5 if key != "q2_qat400_repacked" else 7.0,
                fontweight="bold" if key == "q2_qat400_repacked" else "normal",
                color=color if key == "q2_qat400_repacked" else "#222222",
                ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", color="#BBBBBB", lw=0.6) if key in ("base_q2_mixed", "base_q4_1", "q2_repacked") else None,
            )
        else:
            ax1.annotate(
                label, (x, y), xytext=offset, textcoords="offset points",
                fontsize=6.5, color=color if key == "v3_q2_lm" else "#222222",
                ha=ha, va="center",
            )

    q4_y = sys_d["base_q4_1"]["n30_mean"]
    ax1.axhspan(q4_y - 0.03, q4_y + 0.03, color=C_BLUE, alpha=0.08, zorder=0, label="Q4_1 ±0.03 equiv.")
    ax1.set_xlim(1.48, 3.16)
    ax1.set_ylim(0.50, 0.99)
    ax1.set_xlabel("Acoustic Model Size (MiB)")
    ax1.set_ylabel("TW Accent Prob. (N=30, 95% CI)")
    ax1.set_title("(a) Size-Quality Pareto Frontier", loc="left", pad=6)
    ax1.legend(loc="lower right", frameon=False, fontsize=6.7)
    ax1.grid(linestyle=":", alpha=0.45, color=C_MUTED)

    # Panel (b): High-LR GAN Discriminator Calibration
    ax2 = fig.add_subplot(gs[1])
    gan_rows = stats["curves"]["v3_tw_base_gan"]
    ft_rows = stats["curves"]["v3_girl_ft_v2"]
    xs_gan = [r["step"] / 1000.0 for r in gan_rows]
    ds_gan = [r["discriminator"] for r in gan_rows]
    xs_ft = [r["step"] / 1000.0 for r in ft_rows]
    ds_ft = [r["discriminator"] for r in ft_rows]
    v3_base_last = stats["curves"]["v3_tw_base"][-1]
    ax2.plot([28.0] + xs_gan, [v3_base_last["discriminator"]] + ds_gan, "-o", color=C_BLUE, markersize=3.5, lw=1.4, label="Base GAN (lr=2.5e-4)")
    ax2.plot([xs_gan[-1]] + xs_ft, [ds_gan[-1]] + ds_ft, "-s", color=C_GREEN, markersize=3.5, lw=1.4, label="Girl FT (crops=2)")
    ax2.axhline(0.4776, color=C_VERM, linestyle="--", lw=1.0, label="Old v3 (0.478)")
    ax2.axhspan(0.34, 0.38, color=C_GREEN, alpha=0.10, zorder=0)
    ax2.text(28.3, 0.352, "mature band", fontsize=5.9, color=C_GREEN)
    ax2.set_xlabel("Training Step (k)")
    ax2.set_ylabel("Discriminator Loss")
    ax2.set_ylim(0.33, 0.505)
    ax2.set_xlim(27.5, 42.7)
    ax2.set_xticks([28, 32, 36, 40, 42])
    ax2.set_title("(b) GAN Calibration", loc="left", pad=6)
    ax2.legend(loc="upper right", frameon=False, fontsize=5.9)
    ax2.grid(linestyle=":", alpha=0.45, color=C_MUTED)

    # Panel (c): 2-bit QAT Validation Mel Recovery
    ax3 = fig.add_subplot(gs[2])
    qat_rows = stats["curves"]["v3_girl_qat"]
    qx = [r["step"] for r in qat_rows]
    qm = [r["val_mel"] for r in qat_rows]
    ax3.plot(qx, qm, "-o", color=C_GREEN, markersize=4.2, lw=1.55, label="Q2_QAT (val mel)")
    ax3.axhline(0.7927, color=C_BLUE, linestyle="--", lw=1.1, label="FP32 teacher (0.793)")
    for x, y in zip(qx, qm):
        dy = 6 if x in (0, 200, 800) else -11
        ax3.annotate(f"{y:.3f}", (x, y), xytext=(0, dy), textcoords="offset points",
                     ha="center", fontsize=6.1, fontweight="bold" if x == 400 else "normal")
    ax3.set_xlabel("QAT Step")
    ax3.set_ylabel("Validation Mel L1")
    ax3.set_xlim(-60, 880)
    ax3.set_ylim(0.783, 0.826)
    ax3.set_xticks([0, 200, 400, 800])
    ax3.set_title("(c) QAT Recovery", loc="left", pad=6)
    ax3.legend(loc="upper right", frameon=False, fontsize=5.9)
    ax3.grid(linestyle=":", alpha=0.45, color=C_MUTED)

    fig.savefig(FIG_DIR / "fig2_ablation_and_training.pdf")
    fig.savefig(FIG_DIR / "fig2_ablation_and_training.png", dpi=300)
    plt.close(fig)


def main() -> None:
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    make_fig1(stats)
    make_fig2(stats)
    print("Regenerated fig1_architecture.{pdf,png} and fig2_ablation_and_training.{pdf,png}")


if __name__ == "__main__":
    main()
