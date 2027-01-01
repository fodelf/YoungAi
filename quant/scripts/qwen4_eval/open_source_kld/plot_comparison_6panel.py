#!/usr/bin/env python3
"""Generate publication-grade multi-provider comparison charts for Qwen4-35B-A3B-1bit (Gate-1 + Q4RS v3.1).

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

# Exact published multi-provider data from Unsloth Dynamic 3.5 & Qwen4-35B-A3B docs
# X-axis for Reasoning panels: decimal GB (excl. engram + MTP)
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

# Exact published Unsloth Qwen4-35B-A3B 11-dataset KLD & Top-1 (decimal GB, incl. 11.52 GB IQ4_NL engram)
UNSLOTH_KLD_CURVE = [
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

# Latest Gate-1 v2-base + Q4RS v3.1 (38.31 MB single-file sidecar) 8-OS metrics (32,768 tokens)
YOUNGAI_KLD = {
    "bare": {"total_gb": 22.69, "body_gb": 12.13, "kld": 0.1858, "same_top": 86.84},
    "v31":  {"total_gb": 22.73, "body_gb": 12.17, "kld": 0.1403, "same_top": 88.74},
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


def plot_kld_sametop(out_path: str):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=200)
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
        "UD-IQ2_S":   (7, 3),
        "UD-Q2_K_XL": (5, 7),
        "UD-Q3_K_XL": (5, 7),
        "UD-Q4_K_XL": (-14, 8),
    }
    for lbl, x, _, y, _ in UNSLOTH_KLD_CURVE:
        if lbl in kld_offsets:
            ox, oy = kld_offsets[lbl]
            ax1.annotate(lbl, (x, y), xytext=(ox, oy), textcoords="offset points",
                         fontsize=7.6, color=COLORS["Un3.5"], alpha=0.92)

    ax1.scatter([YOUNGAI_KLD["bare"]["total_gb"]], [YOUNGAI_KLD["bare"]["kld"]],
                marker="o", s=68, facecolors="white", edgecolors=COLORS["YoungAi"], lw=2.0, zorder=5,
                label="YoungAi Gate-1 Bare (8 OS datasets, 22.69 GB)")
    ax1.scatter([YOUNGAI_KLD["v31"]["total_gb"]], [YOUNGAI_KLD["v31"]["kld"]],
                marker="*", s=265, color=COLORS["YoungAi"], edgecolors="#4A000A", lw=0.7, zorder=6,
                label="YoungAi Gate-1 + Q4RS v3.1 (22.73 GB, 38.31 MB sidecar)")

    ax1.annotate("YoungAi Q4RS v3.1\n22.73 GB · KLD 0.1403\n(beats UD-IQ2_XS 24.52 GB)",
                 (YOUNGAI_KLD["v31"]["total_gb"], YOUNGAI_KLD["v31"]["kld"]),
                 xytext=(21.0, 0.036), textcoords="data", fontsize=8.2, fontweight="bold",
                 color=COLORS["YoungAi"],
                 bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=COLORS["YoungAi"], alpha=0.95, lw=0.95),
                 arrowprops=dict(arrowstyle="->", color=COLORS["YoungAi"], lw=1.25))
    ax1.set_title("Open-Source Mean KLD vs. Total Text Size (lower is better)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("Total Text Footprint incl. 4-bit PLE / Engram (decimal GB)", fontsize=9.5)
    ax1.set_ylabel("Mean KL Divergence vs. BF16 (shared IQ4_NL PLE)", fontsize=9.5)
    ax1.set_xlim(20.6, 37.8)
    ax1.set_ylim(0.0, 0.34)
    style_ax(ax1)
    ax1.legend(loc="upper right", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.95)

    # Panel 2: same-top vs Total Text Size (GB)
    ax2.plot(ux, utop, "-o", color=COLORS["Un3.5"], lw=2.0, ms=5.5, label="Unsloth Dynamic (11 OS datasets)")
    top_offsets = {
        "UD-IQ1_S":   (6, -10),
        "UD-IQ1_M":   (7, -10),
        "UD-IQ2_XXS": (7, -11),
        "UD-IQ2_XS":  (7, -10),
        "UD-IQ2_M":   (7, -10),
        "UD-Q2_K_XL": (6, -11),
        "UD-Q3_K_XL": (4, -12),
        "UD-Q4_K_XL": (-22, 8),
    }
    for lbl, x, _, _, y in UNSLOTH_KLD_CURVE:
        if lbl in top_offsets:
            ox, oy = top_offsets[lbl]
            ax2.annotate(lbl, (x, y), xytext=(ox, oy), textcoords="offset points",
                         fontsize=7.6, color=COLORS["Un3.5"], alpha=0.92)

    ax2.scatter([YOUNGAI_KLD["bare"]["total_gb"]], [YOUNGAI_KLD["bare"]["same_top"]],
                marker="o", s=68, facecolors="white", edgecolors=COLORS["YoungAi"], lw=2.0, zorder=5,
                label="YoungAi Gate-1 Bare (86.84%, 22.69 GB)")
    ax2.scatter([YOUNGAI_KLD["v31"]["total_gb"]], [YOUNGAI_KLD["v31"]["same_top"]],
                marker="*", s=265, color=COLORS["YoungAi"], edgecolors="#4A000A", lw=0.7, zorder=6,
                label="YoungAi Gate-1 + Q4RS v3.1 (88.74%, 22.73 GB)")

    ax2.annotate("YoungAi Q4RS v3.1\n22.73 GB · 88.74%\n(beats UD-IQ2_M 26.60 GB)",
                 (YOUNGAI_KLD["v31"]["total_gb"], YOUNGAI_KLD["v31"]["same_top"]),
                 xytext=(21.1, 92.2), textcoords="data", fontsize=8.2, fontweight="bold",
                 color=COLORS["YoungAi"],
                 bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=COLORS["YoungAi"], alpha=0.95, lw=0.95),
                 arrowprops=dict(arrowstyle="->", color=COLORS["YoungAi"], lw=1.25))
    ax2.set_title("Open-Source same-top (Top-1) vs. Total Text Size (higher is better)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xlabel("Total Text Footprint incl. 4-bit PLE / Engram (decimal GB)", fontsize=9.5)
    ax2.set_ylabel("same-top / Top-1 Agreement vs. BF16 (%)", fontsize=9.5)
    ax2.set_xlim(20.6, 37.8)
    ax2.set_ylim(78.5, 95.8)
    style_ax(ax2)
    ax2.legend(loc="lower right", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.95)

    fig.suptitle("Qwen4-35B-A3B: Open-Source Fidelity vs. Total Footprint (Decimal GB, Shared 4-bit IQ4_NL PLE/Engram)",
                 fontsize=13, fontweight="bold", y=0.98)
    fig.text(0.5, 0.01,
             "YoungAi Gate-1 + Q4RS v3.1 (38.31 MB single file) measured on 8 public HF datasets (32,768 tok: WikiText-2, CodeParrot, HumanEvalPack, Wiki-ZH, CLUE C3, C-Eval, MATH-500, UltraChat); "
             "Unsloth curve from official 11-dataset Qwen4 docs.",
             ha="center", fontsize=8.0, color="#555555")
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_6panel(summary_json: str, out_path: str):
    ya = json.load(open(summary_json))
    ya_x = float(ya.get("protocol", {}).get("size_excl_engram_mtp_gb", 11.87))

    def bench_entry(jkey):
        b = ya.get(jkey)
        if not isinstance(b, dict):
            return None, "queued", 0, 0
        return b.get("acc_pct"), b.get("status", "final"), b.get("correct", 0), b.get("n_runs", b.get("n_items", 0))

    avg_v = ya.get("reasoning_avg_pct")
    ya_map = {
        "avg":        (avg_v, "final" if avg_v is not None else "queued", 0, 0),
        "aime25":     bench_entry("aime25"),
        "gpqa":       bench_entry("gpqa_diamond"),
        "math500_l5": bench_entry("math500_l5"),
        "mmlu_pro":   bench_entry("mmlu_pro"),
    }

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    fig, axes = plt.subplots(2, 3, figsize=(18.5, 10.4), dpi=200)
    fig.patch.set_facecolor("white")

    panels = [
        (axes[0, 0], "Reasoning Average (4 Benchmarks)",      2, "avg",        "Score (%)"),
        (axes[0, 1], "AIME25 (30 official problems)",          3, "aime25",     "Accuracy (%)"),
        (axes[0, 2], "GPQA Diamond (198 official problems)",   4, "gpqa",       "Accuracy (%)"),
        (axes[1, 0], "MATH-500 Level 5 (134 official)",        5, "math500_l5", "Accuracy (%)"),
        (axes[1, 1], "MMLU-Pro (14 subjects)",                 6, "mmlu_pro",   "Accuracy (%)"),
    ]

    legend_handles = None
    legend_labels = None

    for ax, title, col_idx, key, ylabel in panels:
        base_y = FP8_BASE[key]
        ax.axhline(base_y, color=COLORS["Base"], lw=1.3, ls="-", zorder=2)

        for name, data, mk, col in [
            ("Un3.5",   UN35_REASON, "o", COLORS["Un3.5"]),
            ("GSQ-RCO", GSQ_REASON,  "o", COLORS["GSQ"]),
            ("Atom",    ATOM_REASON, "s", COLORS["Atom"]),
            ("Exl3",    EXL3_REASON, "o", COLORS["Exl3"]),
        ]:
            xs = [r[1] for r in data]
            ys = [r[col_idx] for r in data]
            ax.plot(xs, ys, f"-{mk}", color=col, lw=1.9, ms=5.2, label=name, zorder=3)

        u0_x, u0_y = UN35_REASON[0][1], UN35_REASON[0][col_idx]
        if key == "mmlu_pro":
            u0_off, u0_ha = (-4, 16), "center"
        elif key == "gpqa":
            u0_off, u0_ha = (-8, 22), "left"
        elif key == "aime25":
            u0_off, u0_ha = (-10, 12), "left"
        else:
            u0_off, u0_ha = (-4, 9), "center"
        ax.annotate("UD-IQ2_XS", (u0_x, u0_y), xytext=u0_off, textcoords="offset points",
                    ha=u0_ha, fontsize=7.4, fontweight="bold", color=COLORS["Un3.5"], alpha=0.95)
        u1_x, u1_y = UN35_REASON[-1][1], UN35_REASON[-1][col_idx]
        u1_off = (-2, 8) if key == "mmlu_pro" else (-2, -13)
        ax.annotate("UD-Q8_K_XL", (u1_x, u1_y), xytext=u1_off, textcoords="offset points",
                    ha="right", fontsize=7.4, color=COLORS["Un3.5"], alpha=0.95)
        g0_x, g0_y = GSQ_REASON[0][1], GSQ_REASON[0][col_idx]
        ax.annotate("IQ2_S", (g0_x, g0_y), xytext=(4, -12), textcoords="offset points",
                    ha="left", fontsize=7.4, color=COLORS["GSQ"], alpha=0.95)

        yv, st, corr, nruns = ya_map[key]
        all_y = [r[col_idx] for d in (UN35_REASON, GSQ_REASON, ATOM_REASON, EXL3_REASON) for r in d] + [base_y]
        if yv is not None:
            all_y.append(yv)
            if st == "final":
                ax.scatter([ya_x], [yv], marker="*", s=300, color=COLORS["YoungAi"], edgecolors="#4A000A", lw=0.7,
                           zorder=6, label="YoungAi 1-bit (Gate-1 + Q4RS v3.1, 4-bit PLE)")
                off_map = {
                    "avg":        (22, -14),
                    "aime25":     (18, -12),
                    "gpqa":       (22, -26),
                    "math500_l5": (20, -24),
                    "mmlu_pro":   (20, -6),
                }
                off = off_map.get(key, (18, -18))
                ax.annotate(f"YoungAi Q4RS v3.1\n{ya_x:.2f} GB · {yv:.2f}%",
                            (ya_x, yv), xytext=off, textcoords="offset points",
                            fontsize=8.2, fontweight="bold", color=COLORS["YoungAi"],
                            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=COLORS["YoungAi"], alpha=0.95, lw=0.95),
                            arrowprops=dict(arrowstyle="->", color=COLORS["YoungAi"], lw=1.25))
            else:
                ax.scatter([ya_x], [yv], marker="*", s=290, facecolors="white", edgecolors=COLORS["YoungAi"], lw=1.7,
                           zorder=6, label="YoungAi 1-bit (Gate-1 + Q4RS v3.1, 4-bit PLE)")
                ax.annotate(f"YoungAi Q4RS v3.1 (live)\n{ya_x:.2f} GB · {yv:.2f}% ({corr}/{nruns})",
                            (ya_x, yv), xytext=(18, 12), textcoords="offset points",
                            fontsize=8.1, fontweight="bold", color=COLORS["YoungAi"],
                            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=COLORS["YoungAi"], ls="--", alpha=0.95, lw=0.95),
                            arrowprops=dict(arrowstyle="->", color=COLORS["YoungAi"], lw=1.2))
        else:
            # Dummy scatter off-chart so legend always carries the solid red star entry
            ax.scatter([], [], marker="*", s=290, color=COLORS["YoungAi"], edgecolors="#4A000A", lw=0.7,
                       label="YoungAi 1-bit (Gate-1 + Q4RS v3.1, 4-bit PLE)")
            ax.text(0.42, 0.16,
                    f"YoungAi Q4RS v3.1 ({ya_x:.2f} GB)\n128K Official Eval Running",
                    transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=8.4, fontweight="bold", color=COLORS["YoungAi"],
                    bbox=dict(boxstyle="round,pad=0.34", fc="#FFF5F5", ec=COLORS["YoungAi"], ls="--", lw=0.95))

        if key == "aime25" or legend_handles is None:
            legend_handles, legend_labels = ax.get_legend_handles_labels()

        ymin, ymax = min(all_y), max(all_y)
        pad = max((ymax - ymin) * 0.18, 1.5)
        ax.set_ylim(max(0.0, ymin - pad * 0.90), min(101.8, ymax + pad * 0.85))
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
                label="YoungAi Gate-1 Bare (22.69 GB · 86.84%)")
    ax6.scatter([YOUNGAI_KLD["v31"]["total_gb"]], [YOUNGAI_KLD["v31"]["kld"]],
                marker="*", s=275, color=COLORS["YoungAi"], edgecolors="#4A000A", lw=0.7, zorder=6,
                label="YoungAi Q4RS v3.1 (22.73 GB · 88.74%)")
    ax6.annotate(f"YoungAi Q4RS v3.1\n22.73 GB · KLD {YOUNGAI_KLD['v31']['kld']:.4f}\nsame-top {YOUNGAI_KLD['v31']['same_top']:.2f}%",
                 (YOUNGAI_KLD["v31"]["total_gb"], YOUNGAI_KLD["v31"]["kld"]),
                 xytext=(21.0, 0.034), textcoords="data", fontsize=8.0, fontweight="bold",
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

    fig.legend(legend_handles, legend_labels, loc="lower center", ncol=5, fontsize=10.2, frameon=False, bbox_to_anchor=(0.5, 0.046))

    fig.suptitle("Qwen4-35B-A3B Multi-Provider Quantization Benchmarks (Decimal GB): YoungAi 1-bit (Gate-1 + Q4RS v3.1) vs. Competitors",
                 fontsize=13.8, fontweight="bold", y=0.975)
    m5 = ya.get("math500_l5", {})
    m5_txt = f"MATH-500 L5 audited {m5.get('acc_pct', 96.27):.2f}% ({m5.get('correct', 129)}/134; raw regex {m5.get('raw_acc_pct', 94.03):.2f}%)"
    fig.text(
        0.5, 0.010,
        f"YoungAi 1-bit (Gate-1 + Q4RS v3.1): {ya_x:.2f} GB excl. PLE & MTP (22.73 GB total text incl. 10.56 GB 4-bit IQ4_NL PLE + 0.31 GB MTP + 38.31 MB single-file sidecar), "
        "xhigh, temp=1.0, top_p=0.95, top_k=20, 128K ctx, pass@1.\n"
        f"{m5_txt}; MMLU-Pro 420 stratified (30/cat x 14 cats); 782/782 (100.0%) clean think closure, 0 empty predictions. "
        "Competitor curves (40.96 GB BF16 engram, ~53-81 GB total, avg@N) from Unsloth Dynamic 3.5 & Qwen4 docs.",
        ha="center", va="bottom", fontsize=8.1, color="#555555", linespacing=1.35,
    )
    plt.tight_layout(rect=[0, 0.088, 1, 0.945])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="/Users/fodelf/git/ds4-qianwen-data/quant/scripts/qwen4_eval/open_source_kld/summary_official_128k.json")
    ap.add_argument("--out-6panel", default="/Users/fodelf/git/ds4-qianwen-data/docs/img/qwen4_6panel_comparison.png")
    ap.add_argument("--out-kld", default="/Users/fodelf/git/ds4-qianwen-data/docs/img/qwen4_os_kld_sametop.png")
    args = ap.parse_args()
    plot_kld_sametop(args.out_kld)
    if args.summary:
        plot_6panel(args.summary, args.out_6panel)


if __name__ == "__main__":
    main()
