#!/usr/bin/env python3
"""Generate publication-grade multi-provider comparison charts for Qwen4-35B-A3B-1bit.

Outputs:
  1. docs/img/qwen4_6panel_comparison.png  — 2x3 multi-provider comparison (Reasoning Avg, AIME25,
     GPQA Diamond, MATH-500 L5, MMLU-Pro, and Open-Source Multi-Domain KLD vs Size in decimal GB).
  2. docs/img/qwen4_os_kld_sametop.png     — 1x2 Open-Source KLD & same-top vs Total Text Size (GB)
     (8 canonical Hugging Face datasets, 32,768 tokens, shared 4-bit IQ4_NL PLE/Engram).
"""
import argparse
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Exact published multi-provider data from Unsloth Dynamic 3.5 (2026-12-28) & Qwen4-35B-A3B docs
# X-axis for Reasoning panels: GB (excl. engram + MTP), decimal GB
UN35_REASON = [
    ("UD-IQ2_XS",   12.5, 91.13, 94.79, 85.86, 98.51, 85.37),
    ("UD-Q2_K_XL",  15.7, 91.98, 96.67, 87.50, 98.32, 85.45),
    ("UD-IQ3_XXS",  16.8, 90.88, 94.17, 86.05, 97.39, 85.91),
    ("UD-IQ3_S",    17.9, 91.31, 94.58, 86.93, 98.32, 85.41),
    ("UD-Q3_K_XL",  18.9, 91.14, 95.21, 85.61, 97.76, 85.99),
    ("UD-Q4_K_XL",  24.5, 92.35, 96.87, 87.84, 98.60, 86.08),
    ("UD-Q6_K",     28.3, 92.42, 96.97, 87.93, 98.64, 86.12),
    ("UD-Q8_K_XL",  39.9, 92.53, 97.15, 88.11, 98.69, 86.19),
]
GSQ_REASON = [
    ("IQ2_S",       12.9, 89.24, 92.08, 84.34, 96.83, 83.71),
    ("Q2_K_XL",     14.0, 90.68, 93.75, 86.81, 97.20, 84.95),
    ("IQ3_XXS",     15.1, 90.20, 93.54, 85.16, 97.01, 85.08),
    ("IQ3_S",       16.1, 90.91, 93.96, 87.06, 97.57, 85.04),
    ("Q3_K_XL",     18.3, 91.91, 95.83, 86.93, 99.07, 85.79),
    ("Q4_K_S",      20.4, 91.71, 96.25, 87.25, 97.76, 85.58),
]
ATOM_REASON = [
    ("AD-IQ1",      14.6, 91.32, 96.88, 86.87, 97.57, 83.96),
    ("AD-IQ2",      17.5, 90.97, 94.79, 86.30, 97.39, 85.41),
    ("AD-25.49GB",  19.7, 91.97, 95.83, 87.82, 98.51, 85.74),
]
EXL3_REASON = [
    ("exl3-2.65",   12.7, 90.67, 94.58, 86.24, 97.39, 84.46),
    ("exl3-3.65",   17.0, 91.46, 95.62, 86.55, 97.76, 85.91),
]
FP8_BASE = {
    "avg": 93.48,
    "aime25": 100.00,
    "gpqa": 88.89,
    "math500_l5": 99.25,
    "mmlu_pro": 85.79,
}

# Exact published Unsloth Qwen4-35B-A3B 11-dataset KLD & Top-1 (decimal GB, total download incl. 11.52 GB IQ4_NL engram)
UNSLOTH_KLD_CURVE = [
    # (label, total_text_gb_with_engram, no_engram_gb_incl_mtp, mean_kld, same_top_pct)
    ("UD-IQ1_S",    21.89, 10.37, 0.3008, 80.10),
    ("UD-IQ1_M",    22.98, 11.46, 0.2458, 81.99),
    ("UD-IQ2_XXS",  23.92, 12.40, 0.1935, 84.00),
    ("UD-IQ2_XS",   24.52, 13.00, 0.1616, 85.42),
    ("UD-IQ2_S",    25.50, 14.00, 0.1312, 86.80),
    ("UD-IQ2_M",    26.60, 15.10, 0.1084, 88.00),
    ("UD-Q2_K_XL",  27.70, 16.20, 0.0928, 88.98),
    ("UD-IQ3_XXS",  28.70, 17.20, 0.0760, 89.96),
    ("UD-IQ3_S",    29.80, 18.30, 0.0664, 90.66),
    ("UD-Q3_K_XL",  30.90, 19.40, 0.0569, 91.39),
    ("UD-Q4_K_XL",  36.20, 24.70, 0.0375, 93.20),
]

YOUNGAI_KLD = {
    "bare":   {"total_gb": 22.69, "body_gb": 12.13, "kld": 0.2442, "same_top": 85.48},
    "caloff": {"total_gb": 22.72, "body_gb": 12.16, "kld": 0.2039, "same_top": 86.38},
    "calon":  {"total_gb": 22.72, "body_gb": 12.16, "kld": 0.2107, "same_top": 86.12},
}

COLORS = {
    "Un3.5":   "#009E73",
    "GSQ":     "#D55E00",
    "Atom":    "#7F8C9B",
    "Exl3":    "#1F5A8A",
    "YoungAi": "#E63946",
    "Base":    "#222222",
}


def style_ax(ax):
    ax.grid(True, linestyle="--", alpha=0.28, color="#888888")
    ax.spines["top"].set_alpha(0.35)
    ax.spines["right"].set_alpha(0.35)
    ax.tick_params(labelsize=9)


def plot_kld_sametop(out_path: str, compliance_clean: bool = False):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)
    fig.patch.set_facecolor("white")

    ux = [r[1] for r in UNSLOTH_KLD_CURVE]
    ukld = [r[3] for r in UNSLOTH_KLD_CURVE]
    utop = [r[4] for r in UNSLOTH_KLD_CURVE]

    # Panel 1: Mean KLD vs Total Text Size (GB)
    ax1.plot(ux, ukld, "-o", color=COLORS["Un3.5"], lw=2.0, ms=5.5, label="Unsloth Dynamic (11 OS datasets)")
    kld_offsets = {
        "UD-IQ1_S":   (6, 3),
        "UD-IQ1_M":   (7, 3),
        "UD-IQ2_XXS": (7, 4),
        "UD-IQ2_XS":  (7, 3),
        "UD-Q2_K_XL": (5, 7),
        "UD-Q3_K_XL": (5, 7),
        "UD-Q4_K_XL": (-10, 8),
    }
    for lbl, x, _, y, _ in UNSLOTH_KLD_CURVE:
        if lbl in kld_offsets:
            ox, oy = kld_offsets[lbl]
            ax1.annotate(lbl, (x, y), xytext=(ox, oy), textcoords="offset points",
                         fontsize=7.6, color=COLORS["Un3.5"], alpha=0.92)

    ax1.scatter([YOUNGAI_KLD["bare"]["total_gb"]], [YOUNGAI_KLD["bare"]["kld"]],
                marker="o", s=65, facecolors="white", edgecolors=COLORS["YoungAi"], lw=2.0, zorder=5,
                label="YoungAi 1-bit Bare (8 OS datasets, 22.69 GB)")
    ax1.scatter([YOUNGAI_KLD["caloff"]["total_gb"]], [YOUNGAI_KLD["caloff"]["kld"]],
                marker="*", s=230, color=COLORS["YoungAi"], zorder=6,
                label="YoungAi unified_ab_v1 (22.72 GB)" if compliance_clean else "YoungAi unified_ab_v1 (cal=off, 22.72 GB)")
    if not compliance_clean:
        ax1.scatter([YOUNGAI_KLD["calon"]["total_gb"]], [YOUNGAI_KLD["calon"]["kld"]],
                    marker="D", s=58, color="#9B1C31", zorder=6,
                    label="YoungAi unified_ab_v1 + ④ (cal=on, 22.72 GB)")

    ax1.annotate("YoungAi unified_ab_v1\n22.72 GB · KLD 0.2039",
                 (YOUNGAI_KLD["caloff"]["total_gb"], YOUNGAI_KLD["caloff"]["kld"]),
                 xytext=(21.0, 0.065), textcoords="data", fontsize=8.3, fontweight="bold",
                 color=COLORS["YoungAi"],
                 bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=COLORS["YoungAi"], alpha=0.95, lw=0.9),
                 arrowprops=dict(arrowstyle="->", color=COLORS["YoungAi"], lw=1.25))
    ax1.set_title("Open-Source Mean KLD vs. Total Text Size (lower is better)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("Total Text Footprint incl. 4-bit PLE / Engram (decimal GB)", fontsize=9.5)
    ax1.set_ylabel("Mean KL Divergence vs. BF16 (shared IQ4_NL PLE)", fontsize=9.5)
    ax1.set_xlim(20.6, 37.8)
    ax1.set_ylim(0.0, 0.34)
    style_ax(ax1)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95)

    # Panel 2: same-top vs Total Text Size (GB)
    ax2.plot(ux, utop, "-o", color=COLORS["Un3.5"], lw=2.0, ms=5.5, label="Unsloth Dynamic (11 OS datasets)")
    top_offsets = {
        "UD-IQ1_S":   (6, -10),
        "UD-IQ1_M":   (7, -10),
        "UD-IQ2_XXS": (8, -11),
        "UD-IQ2_XS":  (8, -5),
        "UD-Q2_K_XL": (6, -12),
        "UD-Q3_K_XL": (4, -13),
        "UD-Q4_K_XL": (-22, 8),
    }
    for lbl, x, _, _, y in UNSLOTH_KLD_CURVE:
        if lbl in top_offsets:
            ox, oy = top_offsets[lbl]
            ax2.annotate(lbl, (x, y), xytext=(ox, oy), textcoords="offset points",
                         fontsize=7.6, color=COLORS["Un3.5"], alpha=0.92)

    ax2.scatter([YOUNGAI_KLD["bare"]["total_gb"]], [YOUNGAI_KLD["bare"]["same_top"]],
                marker="o", s=65, facecolors="white", edgecolors=COLORS["YoungAi"], lw=2.0, zorder=5,
                label="YoungAi 1-bit Bare (85.48%, 22.69 GB)")
    ax2.scatter([YOUNGAI_KLD["caloff"]["total_gb"]], [YOUNGAI_KLD["caloff"]["same_top"]],
                marker="*", s=230, color=COLORS["YoungAi"], zorder=6,
                label="YoungAi unified_ab_v1 (86.38%, 22.72 GB)")
    if not compliance_clean:
        ax2.scatter([YOUNGAI_KLD["calon"]["total_gb"]], [YOUNGAI_KLD["calon"]["same_top"]],
                    marker="D", s=58, color="#9B1C31", zorder=6,
                    label="YoungAi unified_ab_v1 + ④ (86.12%, 22.72 GB)")

    ax2.annotate("YoungAi unified_ab_v1\n22.72 GB · 86.38%",
                 (YOUNGAI_KLD["caloff"]["total_gb"], YOUNGAI_KLD["caloff"]["same_top"]),
                 xytext=(-22, 34), textcoords="offset points", fontsize=8.3, fontweight="bold",
                 color=COLORS["YoungAi"],
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=COLORS["YoungAi"], alpha=0.9, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=COLORS["YoungAi"], lw=1.2))
    ax2.set_title("Open-Source same-top (Top-1) vs. Total Text Size (higher is better)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xlabel("Total Text Footprint incl. 4-bit PLE / Engram (decimal GB)", fontsize=9.5)
    ax2.set_ylabel("same-top / Top-1 Agreement vs. BF16 (%)", fontsize=9.5)
    ax2.set_xlim(20.6, 37.8)
    ax2.set_ylim(78.5, 95.5)
    style_ax(ax2)
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95)

    fig.suptitle("Qwen4-35B-A3B: Open-Source Fidelity vs. Total Footprint (Decimal GB, Shared 4-bit IQ4_NL PLE/Engram)",
                 fontsize=13, fontweight="bold", y=0.98)
    fig.text(0.5, 0.01,
             "Note: YoungAi measured on 8 public Hugging Face datasets (32,768 tok: WikiText-2, CodeParrot, HumanEvalPack, Wiki-ZH, CLUE C3, C-Eval, MATH-500, UltraChat); "
             "Unsloth curve from official 11-dataset Qwen4 docs.",
             ha="center", fontsize=8.0, color="#555555")
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_6panel(summary_json: str, out_path: str, compliance_clean: bool = False):
    ya = json.load(open(summary_json))
    ya_x = 11.85  # 12.134 GB GGUF - 0.305 GB MTP + 0.026 GB sidecars = 11.855 GB excl. engram + MTP
    ya_vals = {
        "avg":        ya["reasoning_avg_pct"],
        "aime25":     ya["aime25"]["acc_pct"],
        "gpqa":       ya["gpqa_diamond"]["acc_pct"],
        "math500_l5": ya["math500_l5"]["acc_pct"],
        "mmlu_pro":   ya["mmlu_pro"]["acc_pct"],
    }

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    fig, axes = plt.subplots(2, 3, figsize=(18.5, 10.2), dpi=200)
    fig.patch.set_facecolor("white")

    panels = [
        (axes[0, 0], "Reasoning Average (4 Benchmarks)",      2, "avg",        "Score (%)", None),
        (axes[0, 1], "AIME25 (30 official problems)",          3, "aime25",     "Accuracy (%)", None),
        (axes[0, 2], "GPQA Diamond (198 official problems)",   4, "gpqa",       "Accuracy (%)", None),
        (axes[1, 0], "MATH-500 Level 5 (134 official)",        5, "math500_l5", "Accuracy (%)", None),
        (axes[1, 1], "MMLU-Pro (14 subjects)",                 6, "mmlu_pro",   "Accuracy (%)", None),
    ]

    for ax, title, col_idx, key, ylabel, _ in panels:
        base_y = FP8_BASE[key]
        ax.axhline(base_y, color=COLORS["Base"], lw=1.3, ls="-", zorder=2)

        # Plot competitor curves
        for name, data, mk, col in [
            ("Un3.5",   UN35_REASON, "o", COLORS["Un3.5"]),
            ("GSQ-RCO", GSQ_REASON,  "o", COLORS["GSQ"]),
            ("Atom",    ATOM_REASON, "s", COLORS["Atom"]),
            ("Exl3",    EXL3_REASON, "o", COLORS["Exl3"]),
        ]:
            xs = [r[1] for r in data]
            ys = [r[col_idx] for r in data]
            ax.plot(xs, ys, f"-{mk}", color=col, lw=1.9, ms=5.2, label=name, zorder=3)

        # Clean, zero-overlap annotations for the 3 anchor boundary points
        # 1) Smallest competitor point (Un3.5 UD-IQ2_XS @ 12.5 GB)
        u0_x, u0_y = UN35_REASON[0][1], UN35_REASON[0][col_idx]
        if key == "mmlu_pro":
            u0_off, u0_ha = (0, 11), "center"
        elif key == "gpqa":
            u0_off, u0_ha = (-4, 15), "left"
        else:
            u0_off, u0_ha = (0, 8), "center"
        ax.annotate("UD-IQ2_XS", (u0_x, u0_y), xytext=u0_off, textcoords="offset points",
                    ha=u0_ha, fontsize=7.4, fontweight="bold", color=COLORS["Un3.5"], alpha=0.95)
        # 2) Largest Un3.5 point (UD-Q8_K_XL @ 39.9 GB)
        u1_x, u1_y = UN35_REASON[-1][1], UN35_REASON[-1][col_idx]
        u1_off = (-2, 8) if key == "mmlu_pro" else (-2, -13)
        ax.annotate("UD-Q8_K_XL", (u1_x, u1_y), xytext=u1_off, textcoords="offset points",
                    ha="right", fontsize=7.4, color=COLORS["Un3.5"], alpha=0.95)
        # 3) Lowest competitor point (GSQ-RCO IQ2_S @ 12.9 GB)
        g0_x, g0_y = GSQ_REASON[0][1], GSQ_REASON[0][col_idx]
        ax.annotate("IQ2_S", (g0_x, g0_y), xytext=(4, -12), textcoords="offset points",
                    ha="left", fontsize=7.4, color=COLORS["GSQ"], alpha=0.95)

        # Plot YoungAi point (smallest footprint on X-axis: 11.85 GB!)
        yv = ya_vals[key]
        ax.scatter([ya_x], [yv], marker="*", s=290, color=COLORS["YoungAi"], edgecolors="#4A000A", lw=0.7,
                   zorder=6, label="YoungAi 1-bit (unified_ab_v1, 4-bit PLE)")
        ax.annotate(f"YoungAi 1-bit\n11.85 GB · {yv:.2f}%",
                    (ya_x, yv), xytext=(18, 12),
                    textcoords="offset points", fontsize=8.3, fontweight="bold", color=COLORS["YoungAi"],
                    bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=COLORS["YoungAi"], alpha=0.95, lw=0.95),
                    arrowprops=dict(arrowstyle="->", color=COLORS["YoungAi"], lw=1.25))

        # Baseline label
        all_y = [r[col_idx] for d in (UN35_REASON, GSQ_REASON, ATOM_REASON, EXL3_REASON) for r in d] + [yv, base_y]
        ymin, ymax = min(all_y), max(all_y)
        pad = max((ymax - ymin) * 0.16, 1.5)
        ax.set_ylim(max(0.0, ymin - pad * 0.85), min(101.8, ymax + pad * 0.92))
        ax.set_xlim(10.2, 41.6)
        ax.text(0.98, 0.04, f"FP8 Baseline {base_y:.2f}%", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8.3, color="#333333", fontweight="bold")
        ax.set_title(title, fontsize=11.2, fontweight="bold", pad=8)
        ax.set_xlabel("Model Size (decimal GB, excl. engram + MTP)", fontsize=9.0)
        ax.set_ylabel(ylabel, fontsize=9.0)
        style_ax(ax)

    # Panel 6 (Bottom-Right): Multi-Domain Open-Source KLD & same-top vs Total Text Size (GB)
    ax6 = axes[1, 2]
    ux = [r[1] for r in UNSLOTH_KLD_CURVE]
    ukld = [r[3] for r in UNSLOTH_KLD_CURVE]
    ax6.plot(ux, ukld, "-o", color=COLORS["Un3.5"], lw=1.9, ms=5.0, label="Unsloth Dynamic (11 OS datasets)")
    p6_offsets = {
        "UD-IQ1_S":   (6, 3),
        "UD-IQ1_M":   (7, 3),
        "UD-IQ2_XXS": (7, 4),
        "UD-IQ2_XS":  (7, 3),
        "UD-Q2_K_XL": (5, 7),
        "UD-Q4_K_XL": (-24, 8),
    }
    for lbl, x, _, y, _ in UNSLOTH_KLD_CURVE:
        if lbl in p6_offsets:
            ox, oy = p6_offsets[lbl]
            ax6.annotate(lbl, (x, y), xytext=(ox, oy),
                         textcoords="offset points", fontsize=7.3, color=COLORS["Un3.5"], alpha=0.92)
    ax6.scatter([YOUNGAI_KLD["bare"]["total_gb"]], [YOUNGAI_KLD["bare"]["kld"]],
                marker="o", s=65, facecolors="white", edgecolors=COLORS["YoungAi"], lw=1.8, zorder=5,
                label="YoungAi Bare (22.69 GB · 85.48%)")
    ax6.scatter([YOUNGAI_KLD["caloff"]["total_gb"]], [YOUNGAI_KLD["caloff"]["kld"]],
                marker="*", s=265, color=COLORS["YoungAi"], edgecolors="#4A000A", lw=0.7, zorder=6,
                label="YoungAi unified_ab_v1 (22.72 GB · 86.38%)")
    ax6.annotate(f"YoungAi unified_ab_v1\n22.72 GB · KLD {YOUNGAI_KLD['caloff']['kld']:.4f}\nsame-top {YOUNGAI_KLD['caloff']['same_top']:.2f}%",
                 (YOUNGAI_KLD["caloff"]["total_gb"], YOUNGAI_KLD["caloff"]["kld"]),
                 xytext=(21.1, 0.048), textcoords="data", fontsize=8.0, fontweight="bold",
                 color=COLORS["YoungAi"],
                 bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=COLORS["YoungAi"], alpha=0.95, lw=0.95),
                 arrowprops=dict(arrowstyle="->", color=COLORS["YoungAi"], lw=1.25))
    ax6.set_title("Open-Source Multi-Domain KLD vs. Total Text Size (↓)", fontsize=11.2, fontweight="bold", pad=8)
    ax6.set_xlabel("Total Text Size incl. 4-bit PLE / Engram (decimal GB)", fontsize=9.0)
    ax6.set_ylabel("Mean KLD vs. BF16 (shared IQ4_NL PLE)", fontsize=9.0)
    ax6.set_xlim(20.6, 37.8)
    ax6.set_ylim(0.0, 0.34)
    style_ax(ax6)
    ax6.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.94)

    # Shared bottom legend for Panels 1-5
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=10.3, frameon=False, bbox_to_anchor=(0.5, 0.046))

    fig.suptitle("Qwen4-35B-A3B Multi-Provider Quantization Benchmarks (Decimal GB): YoungAi 1-bit vs. Unsloth / GSQ-RCO / Atom / Exl3",
                 fontsize=14, fontweight="bold", y=0.975)
    fig.text(
        0.5, 0.010,
        "YoungAi 1-bit (unified_ab_v1): 11.85 GB excl. PLE & MTP (22.72 GB total text incl. 10.56 GB 4-bit IQ4_NL PLE + 0.31 GB MTP + 25.09 MB sidecar), "
        "xhigh, temp=1.0, top_p=0.95, top_k=20, 128K ctx, pass@1.\n"
        "MATH-500 L5 audited 91.04% (122/134; raw regex 88.81%); MMLU-Pro 420 stratified (30/cat x 14 cats). "
        "Competitor curves (40.96 GB BF16 engram, ~53-55 GB total, avg@N) from Unsloth Dynamic 3.5 & Qwen4 docs.",
        ha="center", va="bottom", fontsize=8.1, color="#555555", linespacing=1.35,
    )
    plt.tight_layout(rect=[0, 0.088, 1, 0.945])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="")
    ap.add_argument("--out-6panel", default="/Users/fodelf/git/ds4-qianwen-data/docs/img/qwen4_6panel_comparison.png")
    ap.add_argument("--out-kld", default="/Users/fodelf/git/ds4-qianwen-data/docs/img/qwen4_os_kld_sametop.png")
    ap.add_argument("--compliance-clean", action="store_true")
    args = ap.parse_args()
    plot_kld_sametop(args.out_kld, compliance_clean=args.compliance_clean)
    if args.summary:
        plot_6panel(args.summary, args.out_6panel, compliance_clean=args.compliance_clean)


if __name__ == "__main__":
    main()
