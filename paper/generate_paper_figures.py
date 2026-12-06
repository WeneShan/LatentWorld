#!/usr/bin/env python3
"""Generate publication-grade IEEE RA-L vector figures from sealed JSON archives."""
from pathlib import Path
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

TEAL = "#006c78"
TEAL_LIGHT = "#34969a"
AMBER = "#c46210"
SLATE = "#1e323c"
GRAY = "#6c7a82"
RED = "#b53838"
BLUE = "#2b6cb0"
BG = "#f5f8f9"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#465963",
    "axes.linewidth": 0.7,
    "text.color": SLATE,
    "axes.labelcolor": SLATE,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
})


def save_both(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white", dpi=200)
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight", facecolor="white", dpi=220)
    plt.close(fig)


def make_fig1_teaser():
    """Fig. 1: (a) Real 3D VirtualHome split-screen comparison + (b) First-visit peer log-score gain."""
    fvs = json.loads(
        (ROOT / "results/2026-12-05_stage2_calibrated_voi/b2_stage2_first_visit_shift.json").read_text()
    )["groups"]["common"]["room_travel"]

    img_top = Image.open(ROOT / "assets/virtualhome/renders/upgrade3_case_study/comparison_split_keyframe.png")

    fig = plt.figure(figsize=(7.6, 2.7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.42, left=0.01, right=0.98, top=0.89, bottom=0.18)

    # Panel (a): 3D VirtualHome split-screen top-down keyframe
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.imshow(img_top)
    ax_a.axis("off")
    ax_a.set_title("(a) VirtualHome 3D Replay (Matched Marginals)", loc="left", fontweight="bold", pad=5, fontsize=8.3)
    ax_a.text(
        0.5, -0.06,
        "Left: SRF-Shuffled detours to home office (31.25 m, 5 visits)\nRight: SRF finishes inside dining room (13.75 m, 4 visits)",
        transform=ax_a.transAxes, ha="center", va="top", fontsize=6.5, color="#3b4d56", linespacing=1.28,
    )

    # Panel (b): First-visit non-owner true-location log-score gain (192 homes, 17,280 peer obs)
    ax_b = fig.add_subplot(gs[0, 1])
    items = [
        ("Exact Product", fvs["exact_product"]["overall"]["log_gain"], GRAY),
        ("Blind Bayesian", fvs["blind_bayesian"]["overall"]["log_gain"], GRAY),
        ("SRF-Shuffled", fvs["clean_flow_shuffled"]["overall"]["log_gain"], AMBER),
        ("Blind Chow-Liu", fvs["blind_chow_liu"]["overall"]["log_gain"], BLUE),
        ("SRF (Overall)", fvs["clean_flow"]["overall"]["log_gain"], TEAL),
        ("SRF Mixed C->C", fvs["clean_flow"]["mixed/C->C"]["log_gain"], TEAL_LIGHT),
        ("SRF Mixed C->I", fvs["clean_flow"]["mixed/C->I"]["log_gain"], "#8ea5ad"),
        ("SRF Linked/Miss", fvs["clean_flow"]["linked/redraw/miss"]["log_gain"], "#004a58"),
    ]
    labels = [x[0] for x in items]
    means = [x[1]["mean"] for x in items]
    lo = [x[1]["mean"] - x[1]["ci95"][0] for x in items]
    hi = [x[1]["ci95"][1] - x[1]["mean"] for x in items]
    colors = [x[2] for x in items]
    y = np.arange(len(items))

    ax_b.axvline(0.0, color="#8fa0a8", lw=0.8, ls="--", zorder=1)
    ax_b.barh(y, means, xerr=[lo, hi], color=colors, height=0.64,
              error_kw=dict(ecolor=SLATE, lw=0.8, capsize=2.0), zorder=3)
    ax_b.set_yticks(y, labels, fontsize=6.9)
    ax_b.invert_yaxis()
    ax_b.set_xlabel(r"Non-owner peer $\Delta \log b_j(x_j^*)$ (nats/target, 95% CI)")
    ax_b.set_title("(b) First-Visit Cross-Object Posterior Update (B2, 192 Homes)", loc="left", fontweight="bold", pad=4)
    ax_b.set_xlim(-0.07, 0.70)
    ax_b.grid(axis="x", alpha=0.25, lw=0.6, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    for idx, m in enumerate(means):
        if m >= 0:
            ax_b.text(m + hi[idx] + 0.014, idx, f"{m:+.3f}", va="center", ha="left", fontsize=6.4)
        else:
            ax_b.text(max(0.018, m + hi[idx] + 0.014), idx, f"{m:+.3f}", va="center", ha="left", fontsize=6.4, color=GRAY)

    save_both(fig, "fig1_teaser")


def make_fig2_architecture():
    """Fig. 2: Clean vector schematic of Selective Routine Flow + Unified MC Joint-VoI Planner."""
    fig, ax = plt.subplots(figsize=(9.6, 3.15))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc=BG, ec=TEAL, title_c=SLATE, lw=1.15):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.30,rounding_size=1.1",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
        ))
        title_lines = title.count("\n") + 1
        title_h = 2.4 * title_lines + 0.8
        ax.text(x + w / 2, y + h - 1.1, title, ha="center", va="top",
                fontsize=8.2, fontweight="bold", color=title_c, linespacing=1.15, zorder=3)
        ax.text(x + w / 2, y + (h - title_h) / 2 + 0.2, body, ha="center", va="center",
                fontsize=7.0, color="#30444e", linespacing=1.35, zorder=3)

    def arrow(x1, y1, x2, y2, color=SLATE, rad=0.0):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.0,head_width=3.0",
            color=color, linewidth=1.2, zorder=4
        ))

    # Stage bands
    for x0, w, lbl in [(0.5, 22.4, "1. Exposure-Censored Patrol"),
                       (24.4, 47.4, "2. Selective Routine Flow (SRF)"),
                       (73.3, 26.2, "3. Closed-Loop Search & VoI")]:
        ax.add_patch(FancyBboxPatch(
            (x0, 0.8), w, 32.2, boxstyle="round,pad=0.2,rounding_size=1.2",
            facecolor="#fbfcfd", edgecolor="#cfd9de", linewidth=0.8, linestyle="--", zorder=0
        ))
        ax.text(x0 + w / 2, 32.1, lbl, ha="center", va="top", fontsize=7.8, fontweight="bold", color=GRAY)

    # Boxes
    box(1.6, 17.0, 20.2, 11.4, "Sparse Patrol History",
        "Object-indexed $\\alpha_t(i,u)\\in[0,1]$\nINSIDE / ON / open surfaces\nInputs $(\\alpha_t, y_t, \\alpha_t(1\\!-\\!y_t))$",
        fc="#eef4f6", ec="#5a7684")
    box(1.6, 2.5, 20.2, 11.2, "Causal Episodic GRU",
        "Per-object unary logits $u_i$\nDecay hazard $\\lambda\\in(0,1)$\nRecurrence $n_{\\mathrm{eff}}(i,j)$",
        fc="#eef4f6", ec="#5a7684")

    box(25.6, 17.0, 21.4, 11.4, "Two-Stage Sparse Gate",
        "Zero edge-label supervision\nPre-gate $g_0 \\odot R$, L1-regularized\nCentered 2-hop + final gate $g$",
        fc="#e6f3f4", ec=TEAL, lw=1.25)
    box(25.6, 2.5, 21.4, 11.2, "Selective Pairwise Term",
        "Symmetric $W_{ij}$ with support mask\nSuppresses spurious edges ($g\\!\\to\\!0$)\nWorks in Flow, AR, or MRF",
        fc="#e6f3f4", ec=TEAL, lw=1.05)

    box(49.5, 7.8, 21.2, 16.0, "Conditional Masked\nDiscrete Flow",
        "Random pairs ($K^2$-state tokens)\nMixture path + gen.-KL loss\nDraws $N\\!=\\!1024$ particles $\\mathcal{S}_t$\n88.7 ms sampling @ $Q\\!=\\!12$",
        fc="#d8ecee", ec=TEAL, lw=1.4, title_c="#004a58")

    box(74.6, 17.0, 23.6, 11.4, "Shared-Library MC-VoI",
        "Min over shared route library $\\Pi$\nNonnegative free-query value\nAsk if $>\\tau(c, p_{\\mathrm{nr}})$; $\\leq 1.5$-check bound",
        fc="#fdf3ea", ec=AMBER, lw=1.2, title_c="#8c4308")
    box(74.6, 2.5, 23.6, 11.2, "Physical Container Visit",
        "Execute first site $u^*$, replan\nBayes update on hit/miss\nUpdates unseen coupled peers",
        fc="#eef6f1", ec="#2b7a52", lw=1.2, title_c="#1f593c")

    # Arrows
    arrow(11.7, 16.7, 11.7, 14.1)
    arrow(22.1, 22.7, 25.3, 22.7)
    arrow(22.1, 8.1, 25.3, 20.0, color=TEAL)
    arrow(36.3, 16.7, 36.3, 14.1, color=TEAL)
    arrow(47.3, 21.5, 49.2, 18.8, color=TEAL)
    arrow(47.3, 9.2, 49.2, 12.6, color=TEAL)
    arrow(71.0, 18.2, 74.3, 21.8, color=AMBER)
    arrow(71.0, 13.0, 74.3, 8.5, color="#2b7a52")
    arrow(86.4, 16.7, 86.4, 14.1, color=AMBER)

    save_both(fig, "fig2_architecture")


def make_fig3_b2_case():
    """Fig. 3: Reuse the exact verified pre-registered B2 Stage 3 vector figure."""
    shutil.copy2(
        ROOT / "results/2026-12-05_stage3_sensitivity_and_replay/stage3_b2_case.pdf",
        OUT / "fig3_b2_case.pdf",
    )
    shutil.copy2(
        ROOT / "results/2026-12-05_stage3_sensitivity_and_replay/stage3_b2_case.png",
        OUT / "fig3_b2_case.png",
    )


def make_fig4_voi_and_scaling():
    """Fig. 4: 2x2 panel covering Stage 2 cost/non-response calibration, Stage 3 5-scale sensitivity, and Part A Q=12 scaling."""
    s2_nr = json.loads(
        (ROOT / "results/2026-12-05_stage2_calibrated_voi/b2_stage2_nonresponse.json").read_text()
    )
    s2_paired = json.loads(
        (ROOT / "results/2026-12-05_stage2_calibrated_voi/b2_stage2_paired_summary.json").read_text()
    )["panels"]["room_travel"]
    s3 = json.loads(
        (ROOT / "results/2026-12-05_stage3_sensitivity_and_replay/stage3_sensitivity_summary.json").read_text()
    )
    scaling = json.loads(
        (ROOT / "results/2026-12-05_parta_exact_mrf_and_q12/b2_mrf_q12_scaling.json").read_text()
    )["profile"]["records"]

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.35), constrained_layout=True)

    # (a) Stage 2/3 cost-dependent net saving over Never Ask (room_travel, 192 homes 7900000+)
    ax = axes[0, 0]
    prices = np.array([1, 2, 4, 6, 8, 12], dtype=float)
    c1_cell = s3["b2"]["scales"]["1.0"]["prices"]["1"]["no_ask_minus_paid"]["voi"]["total_cost"]
    cal_cells = [c1_cell] + [s2_paired[str(int(p))]["clean_flow"]["no_ask_minus_calibrated"]["total_cost"] for p in prices[1:]]
    cal_net = np.array([c["mean"] for c in cal_cells])
    cal_lo = np.array([c["mean"] - c["ci95"][0] for c in cal_cells])
    cal_hi = np.array([c["ci95"][1] - c["mean"] for c in cal_cells])

    raw_prices = np.array([2, 4, 6, 8, 12], dtype=float)
    raw_net = np.array([
        s2_paired[str(int(p))]["clean_flow"]["no_ask"]["total_cost"]["mean"]
        - s2_paired[str(int(p))]["clean_flow"]["raw"]["total_cost"]["mean"]
        for p in raw_prices
    ])
    # Always-Ask at hub: mean free realized saving 5.7859 - c
    always_net = 5.78588 - prices

    ax.axhline(0.0, color="#8fa0a8", lw=0.8, ls="--")
    ax.axvline(5.786, color=GRAY, lw=0.8, ls=":")
    ax.text(5.98, 4.2, "Hub free\nsaving (5.79)", fontsize=6.0, color=GRAY, va="top")
    ax.plot(prices, always_net, ":", color="#6b7f8a", lw=1.2, label="Always Ask (hub)")
    ax.errorbar(prices, cal_net, yerr=[cal_lo, cal_hi], fmt="-o", color=TEAL, lw=1.55, ms=3.8, capsize=2.0,
                label="Calibrated MC-VoI")
    ax.plot(raw_prices, raw_net, "--s", color=AMBER, lw=1.35, ms=3.6, label="Uncalibrated Raw VoI")
    ax.set_xlabel("Query price $c$ (eq-m)")
    ax.set_ylabel("Net saving vs. Never Ask (eq-m)")
    ax.set_title("(a) Cost-Dependent Value of Asking (B2, 192 Homes)", loc="left", fontweight="bold")
    ax.set_xticks([1, 2, 4, 6, 8, 12])
    ax.set_ylim(-6.6, 5.6)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="lower left", fontsize=6.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) Non-response calibration at c = 6 (Stage 2)
    ax = axes[0, 1]
    p_vals = [0.0, 0.2, 0.4]
    x = np.arange(len(p_vals))
    w = 0.26
    cal_c = [s2_nr["scenarios"][f"matched_{p}"]["clean_flow"]["calibrated"]["total_cost"]["mean"] for p in p_vals]
    raw_c = [s2_nr["scenarios"][f"matched_{p}"]["clean_flow"]["raw"]["total_cost"]["mean"] for p in p_vals]
    shf_c = [cal_c[0]] + [s2_nr["scenarios"][f"shifted_{p}"]["clean_flow"]["calibrated"]["total_cost"]["mean"] for p in p_vals[1:]]
    noask = s2_nr["scenarios"]["matched_0.0"]["clean_flow"]["no_ask"]["total_cost"]["mean"]

    ax.axhline(noask, color=SLATE, lw=0.9, ls="--", label=f"Never Ask ({noask:.2f})")
    ax.bar(x - w, cal_c, width=w, color=TEAL, label="Matched Calibrated")
    ax.bar(x, raw_c, width=w, color=AMBER, label="Uncalibrated Raw VoI")
    ax.bar(x + w, shf_c, width=w, color=RED, alpha=0.82, label="Unadapted (Shift)")
    ax.set_xticks(x, ["$p=0.0$", "$p=0.2$", "$p=0.4$"])
    ax.set_ylim(75.5, 79.3)
    ax.set_xlabel("Human non-response probability $p_{\\mathrm{nr}}$")
    ax.set_ylabel("Total cost at $c=6$ (eq-m)")
    ax.set_title("(b) Non-Response Calibration at $c=6$ (B2)", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="upper left", fontsize=6.3, ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (c) Stage 3 Matched Ask-Rate Travel Reduction Across 5 Map Scales
    ax = axes[1, 0]
    scales = [0.5, 0.75, 1.0, 1.25, 1.5]
    for bench, rate, col, mk, ls, lbl in [
        ("b2", "0.25", TEAL, "o", "-", "B2 (25% ask)"),
        ("b2", "0.5", TEAL_LIGHT, "s", "--", "B2 (50% ask)"),
        ("homer", "0.25", AMBER, "^", "-", "HOMER+ (25% ask)"),
        ("homer", "0.5", RED, "d", "--", "HOMER+ (50% ask)"),
    ]:
        ys, lo, hi = [], [], []
        for s in scales:
            cell = s3[bench]["scales"][str(s)]["matched_rate"][rate]["entropy_minus_voi_walk"]
            m = cell["mean"]
            ys.append(m)
            lo.append(m - cell["ci95"][0])
            hi.append(cell["ci95"][1] - m)
        ax.errorbar(scales, ys, yerr=[lo, hi], color=col, marker=mk, ls=ls, lw=1.35, ms=3.8, capsize=2.2, label=lbl)
    ax.axhline(0.0, color="#8fa0a8", lw=0.8, ls="--")
    ax.set_xlabel("Cross-room hub edge scale $s$ ($d_{\\mathrm{hub}}=3.5s$ m)")
    ax.set_ylabel("Entropy $-$ MC-VoI walk (m)")
    ax.set_title("(c) Matched Ask-Rate Travel Saving", loc="left", fontweight="bold")
    ax.set_xticks(scales)
    ax.set_ylim(-0.04, 1.32)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="upper right", fontsize=6.2, ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (d) Part A RTX 3090 Runtime Scaling Crossover (Q = 4..12)
    ax = axes[1, 1]
    qs = [r["q"] for r in scaling]
    flow_ms = [r["flow_1024_end_to_end"]["median_ms"] for r in scaling]
    exact_ms = [r["exact_1024_end_to_end"]["median_ms"] for r in scaling]
    ax.plot(qs, flow_ms, "-o", color=TEAL, lw=1.7, ms=4.5, label="SRF (Clean Flow, 1024 draws)")
    ax.plot(qs, exact_ms, "--s", color=AMBER, lw=1.6, ms=4.3, label="Exact Streaming Enumeration")
    ax.annotate("3.07x faster\n(88.7 vs 272.6 ms)", xy=(12, 88.7), xytext=(8.3, 185),
                arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.9),
                fontsize=6.5, fontweight="bold", color=TEAL)
    ax.set_xlabel("Queried objects $Q$ ($4^Q$ joint states)")
    ax.set_ylabel("Forecast sampling latency (ms)")
    ax.set_title("(d) RTX 3090 Forecast Sampling ($Q=4 \\to 12$)", loc="left", fontweight="bold")
    ax.set_xticks(qs, [f"{q}\n($4^{{{q}}}$)" if q < 10 else f"{q}\n($4^{{{q}}}$)" for q in qs], fontsize=6.5)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="upper left", fontsize=6.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_both(fig, "fig4_voi_and_scaling")


if __name__ == "__main__":
    make_fig1_teaser()
    make_fig2_architecture()
    make_fig3_b2_case()
    make_fig4_voi_and_scaling()
    print("Generated all 4 IEEE RA-L paper figures in", OUT)
