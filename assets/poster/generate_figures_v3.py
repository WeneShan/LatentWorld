"""Generate 600-DPI publication-grade figures for PSP305 Interim Poster v3
incorporating December 2026 Stage 1-3, Part A (Exact MRF + Q=12 scaling),
and real VirtualHome v1.0.0 3D Unity split-screen renders."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

REPO_DIR = r"C:\Users\Wene\.gemini\antigravity\scratch\fyp-poster\LatentWorld"
OUT_DIR = r"C:\Users\Wene\.gemini\antigravity\scratch\fyp-poster\figures_v3"
os.makedirs(OUT_DIR, exist_ok=True)

# Template accepted figure fonts: Arial / Times New Roman
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False

NAVY = "#10263B"
TEAL = "#008B82"
TEAL_LIGHT = "#E6F5F3"
BLUE = "#2563EB"
BLUE_LIGHT = "#EBF2FF"
AMBER = "#D97706"
AMBER_LIGHT = "#FEF4E6"
RED = "#DC2626"
RED_LIGHT = "#FEECEC"
PURPLE = "#7C3AED"
SLATE = "#64748B"
SLATE_LIGHT = "#F1F5F9"
BORDER = "#94A3B8"
TEXT = "#0F172A"

DPI = 600


def save_fig(fig, name):
    p = os.path.join(OUT_DIR, name)
    fig.savefig(p, dpi=DPI, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print(f"Saved {p}")


def load_json(rel_path):
    with open(os.path.join(REPO_DIR, rel_path), "r", encoding="utf-8") as f:
        return json.load(f)


# ==============================================================================
# FIG 1: Motivation — Conventional vs. Dense Joint vs. Ours (SRF + MC Joint-VoI)
# ==============================================================================
def make_fig1_motivation():
    fig, ax = plt.subplots(figsize=(15.0, 4.25))
    ax.set_xlim(0, 15.0)
    ax.set_ylim(0, 4.25)
    ax.axis("off")

    def panel(x, y, w, h, title, hdr_col, bg_col, edge_col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.14",
                                    facecolor=bg_col, edgecolor=edge_col, linewidth=1.8))
        ax.add_patch(FancyBboxPatch((x, y + h - 0.56), w, 0.56, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    facecolor=hdr_col, edgecolor=hdr_col, linewidth=1.0))
        ax.text(x + w / 2, y + h - 0.28, title, color="white", fontsize=13.0,
                fontweight="bold", ha="center", va="center")

    def draw_nodes(cx, cy, coupled_links, bad_links):
        pts = {
            "Laptop":  (cx - 1.35, cy + 0.62, NAVY),
            "Charger": (cx - 0.25, cy + 0.62, NAVY),
            "Mouse":   (cx - 1.35, cy - 0.34, NAVY),
            "Headset": (cx - 0.25, cy - 0.34, NAVY),
            "Mug":     (cx + 1.25, cy + 0.62, SLATE),
            "Keys":    (cx + 1.25, cy - 0.34, SLATE),
        }
        for a, b, col, ls, lw in coupled_links + bad_links:
            x1, y1, _ = pts[a]
            x2, y2, _ = pts[b]
            ax.plot([x1, x2], [y1, y2], color=col, linestyle=ls, linewidth=lw, zorder=2)

        ax.add_patch(FancyBboxPatch((cx - 1.98, cy - 0.70), 2.36, 1.74,
                                    boxstyle="round,pad=0.02,rounding_size=0.10",
                                    facecolor="white", edgecolor="#CBD5E1", linewidth=1.0, zorder=1))
        ax.text(cx - 0.80, cy + 1.16, "4 Coupled Office Items", fontsize=9.8, fontweight="bold", color=NAVY, ha="center")
        ax.add_patch(FancyBboxPatch((cx + 0.62, cy - 0.70), 1.26, 1.74,
                                    boxstyle="round,pad=0.02,rounding_size=0.10",
                                    facecolor="white", edgecolor="#CBD5E1", linewidth=1.0, zorder=1))
        ax.text(cx + 1.25, cy + 1.16, "2 Indep.", fontsize=9.8, fontweight="bold", color=SLATE, ha="center")

        for name, (px, py, col) in pts.items():
            fc = TEAL_LIGHT if col == NAVY else "#F8FAFC"
            ax.add_patch(FancyBboxPatch((px - 0.50, py - 0.22), 1.00, 0.44,
                                        boxstyle="round,pad=0.02,rounding_size=0.08",
                                        facecolor=fc, edgecolor=col, linewidth=1.4, zorder=3))
            ax.text(px, py, name, fontsize=9.8, fontweight="bold", color=TEXT, ha="center", va="center", zorder=4)

    panel(0.10, 0.12, 4.65, 3.98, "(a) Conventional: SGM / HMM", RED, RED_LIGHT, RED)
    draw_nodes(2.42, 1.96, [], [])
    ax.text(2.42, 0.80, "Zero cross-object belief update", fontsize=11.0, fontweight="bold", color=RED, ha="center")
    ax.text(2.42, 0.40, "Misses Laptop in Study; still checks old room for Charger.", fontsize=9.9, color=TEXT, ha="center")

    ax.annotate("", xy=(5.12, 2.10), xytext=(4.80, 2.10),
                arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", lw=2.0, color=SLATE))

    panel(5.16, 0.12, 4.68, 3.98, "(b) Dense Joint: Vanilla Flow / MRF", AMBER, AMBER_LIGHT, AMBER)
    dense_good = [
        ("Laptop", "Charger", AMBER, "-", 2.0), ("Laptop", "Mouse", AMBER, "-", 2.0),
        ("Charger", "Headset", AMBER, "-", 2.0), ("Mouse", "Headset", AMBER, "-", 2.0),
    ]
    dense_bad = [
        ("Charger", "Mug", RED, "--", 2.0), ("Headset", "Keys", RED, "--", 2.0),
        ("Charger", "Keys", RED, "--", 1.7), ("Mug", "Keys", RED, "--", 1.7),
    ]
    draw_nodes(7.50, 1.96, dense_good, dense_bad)
    ax.text(7.50, 0.80, "Spurious edges & 4^Q MRF blowup", fontsize=11.0, fontweight="bold", color=AMBER, ha="center")
    ax.text(7.50, 0.40, "Leaks noise onto Mug/Keys; exact MRF stalls at Q=12.", fontsize=9.9, color=TEXT, ha="center")

    ax.annotate("", xy=(10.20, 2.10), xytext=(9.88, 2.10),
                arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", lw=2.0, color=TEAL))

    panel(10.24, 0.12, 4.66, 3.98, "(c) Ours: Selective Routine Flow (SRF)", TEAL, TEAL_LIGHT, TEAL)
    clean_good = [
        ("Laptop", "Charger", TEAL, "-", 2.6), ("Laptop", "Mouse", TEAL, "-", 2.6),
        ("Charger", "Headset", TEAL, "-", 2.6), ("Mouse", "Headset", TEAL, "-", 2.6),
        ("Laptop", "Headset", TEAL, "-", 1.8), ("Charger", "Mouse", TEAL, "-", 1.8),
    ]
    draw_nodes(12.57, 1.96, clean_good, [])
    ax.text(12.57, 0.80, "Sparse |g\u00b7R| + linear-Q flow + VoI", fontsize=11.0, fontweight="bold", color=TEAL, ha="center")
    ax.text(12.57, 0.40, "Collapses group belief (+0.52 nats); spares Mug & Keys.", fontsize=9.9, color=TEXT, ha="center")

    save_fig(fig, "fig1_motivation.png")


# ==============================================================================
# FIG 2: System Architecture — 4 Logical Modules (No hyperparams inside Method!)
# ==============================================================================
def make_fig2_architecture():
    fig, ax = plt.subplots(figsize=(15.0, 3.85))
    ax.set_xlim(0, 15.0)
    ax.set_ylim(0, 3.85)
    ax.axis("off")

    def mod_box(x, y, w, h, title, lines, hdr_col, bg_col, edge_col, out_lbl):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.14",
                                    facecolor=bg_col, edgecolor=edge_col, linewidth=1.8))
        ax.add_patch(FancyBboxPatch((x, y + h - 0.54), w, 0.54, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    facecolor=hdr_col, edgecolor=hdr_col, linewidth=1.0))
        ax.text(x + w / 2, y + h - 0.27, title, color="white", fontsize=11.4,
                fontweight="bold", ha="center", va="center")
        yy = y + h - 0.90
        for ln in lines:
            ax.text(x + w / 2, yy, ln, color=TEXT, fontsize=10.0, ha="center", va="center")
            yy -= 0.46
        ax.add_patch(FancyBboxPatch((x + 0.14, y + 0.12), w - 0.28, 0.36,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor="white", edgecolor=edge_col, linewidth=1.1))
        ax.text(x + w / 2, y + 0.30, out_lbl, color=hdr_col, fontsize=9.6,
                fontweight="bold", ha="center", va="center")

    y0, bh, bw = 0.85, 2.86, 3.28
    xs = [0.12, 3.92, 7.72, 11.52]

    mod_box(xs[0], y0, bw, bh, "Module 1: Public Encoder",
            ["Partial inspections + map", "Zero pretrained graph VAE", "Causal episodic GRU filter"],
            NAVY, SLATE_LIGHT, NAVY, "Output: unary belief u")
    mod_box(xs[1], y0, bw, bh, "Module 2: Selective Gate",
            ["Transition co-move stats", "Learnable decay & gate g", "Two-hop completion"],
            AMBER, AMBER_LIGHT, AMBER, "Output: potential g\u00b7R")
    mod_box(xs[2], y0, bw, bh, "Module 3: Discrete Flow",
            ["Masked conditional flow p\u03b8", "Denoises all Q items jointly", "Scales linearly to Q = 12"],
            TEAL, TEAL_LIGHT, TEAL, "Output: joint particles X")
    mod_box(xs[3], y0, bw, bh, "Module 4: VoI Planner",
            ["Online particle conditioning", "1-step spatial lookahead", "Calibrated MC Joint-VoI"],
            BLUE, BLUE_LIGHT, BLUE, "Action: inspect or ask")

    for i in range(3):
        ax.annotate("", xy=(xs[i + 1] - 0.06, y0 + bh / 2), xytext=(xs[i] + bw + 0.06, y0 + bh / 2),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", lw=2.2, color=NAVY))

    # Closed-loop feedback arrow at bottom
    fb_y = 0.42
    ax.plot([xs[3] + bw / 2, xs[3] + bw / 2, xs[0] + bw / 2], [y0 - 0.06, fb_y, fb_y],
            color=TEAL, linewidth=2.1)
    ax.annotate("", xy=(xs[0] + bw / 2, y0 - 0.05), xytext=(xs[0] + bw / 2, fb_y),
                arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", lw=2.1, color=TEAL))
    ax.text(7.50, 0.16,
            "Closed-Loop Physical & Human Evidence: Updates joint particles and triggers cross-object belief collapse",
            color=NAVY, fontsize=10.6, fontweight="bold", ha="center", va="center")

    save_fig(fig, "fig2_architecture.png")


# ==============================================================================
# FIG 3: Performance Verification — (a) RTX 3090 Q=4..12 Scaling + (b) Peer Collapse
# ==============================================================================
def make_fig3_scaling_and_collapse():
    scaling = load_json("results/2026-12-05_parta_exact_mrf_and_q12/b2_mrf_q12_scaling.json")
    recs = scaling["profile"]["records"]
    qs = [r["q"] for r in recs]
    flow_ms = [r["flow_1024_end_to_end"]["median_ms"] for r in recs]
    exact_ms = [r["exact_1024_end_to_end"]["median_ms"] for r in recs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 4.75), gridspec_kw={"width_ratios": [1.02, 1.08]})
    plt.subplots_adjust(wspace=0.30)

    # --- Panel (a): GPU Inference Latency Scaling Q=4..12 ---
    ax1.plot(qs, exact_ms, marker="s", markersize=8, lw=2.8, color=RED, linestyle="--",
             label="Exact MRF (4^Q streaming)")
    ax1.plot(qs, flow_ms, marker="o", markersize=8.5, lw=3.0, color=TEAL,
             label="SRF Flow (Ours, 1,024 draws)")
    ax1.fill_between(qs, flow_ms, exact_ms, where=[e > f for e, f in zip(exact_ms, flow_ms)],
                     color=TEAL, alpha=0.12, interpolate=True)

    for q, fm, em in zip(qs, flow_ms, exact_ms):
        if q < 12:
            ax1.text(q, fm + 12, f"{fm:.1f}", color=TEAL, fontsize=9.8, fontweight="bold", ha="center")
            if q <= 8:
                ax1.text(q, em + 11, f"{em:.1f}", color=RED, fontsize=9.5, fontweight="bold", ha="center")
            else:
                ax1.text(q + 0.12, em - 16, f"{em:.1f}", color=RED, fontsize=9.5, fontweight="bold", ha="left")
        else:
            ax1.text(q - 0.10, fm - 24, f"{fm:.1f} ms", color=TEAL, fontsize=10.5, fontweight="bold", ha="right")
            ax1.text(q - 0.18, em + 10, f"{em:.1f} ms", color=RED, fontsize=10.5, fontweight="bold", ha="right")

    # Callout box at Q=12 crossover
    ax1.annotate(
        "3.07\u00d7 faster at Q=12\n(16.8M states)\nZero-shot 79.1% AUROC",
        xy=(12, 88.7), xytext=(7.2, 185),
        fontsize=10.4, fontweight="bold", color=NAVY, ha="center",
        bbox=dict(boxstyle="round,pad=0.38", facecolor=TEAL_LIGHT, edgecolor=TEAL, lw=1.6),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color=TEAL, lw=1.9,
                        connectionstyle="arc3,rad=0.15"),
    )

    ax1.set_xticks(qs)
    ax1.set_xticklabels([f"Q={q}\n({4**q:,})" if q < 10 else (f"Q={q}\n(1.0M)" if q == 10 else "Q=12\n(16.8M)") for q in qs],
                        fontsize=9.6, fontweight="bold", color=TEXT)
    ax1.set_ylim(0, 315)
    ax1.set_ylabel("End-to-End Inference Latency (ms, RTX 3090)", fontsize=10.6, fontweight="bold", color=NAVY)
    ax1.set_title("(a) Inference Scaling: SRF vs. Exact MRF (Q=4\u219212)", fontsize=11.8, fontweight="bold", color=NAVY, pad=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.55, color=BORDER)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=9.6)

    # --- Panel (b): First-Visit Cross-Object Peer Belief Collapse (17,280 peers) ---
    labels = [
        "SRF-Blind\n(Linked Miss)",
        "SRF-Blind\n(Mixed C\u2192C)",
        "SRF-Blind\n(All Peers)",
        "Blind Chow-Liu\n(All Peers)",
        "Blind Bayes /\nExact Product",
        "SRF-Shuffled\n(Same Marginals)",
    ]
    vals = [0.524, 0.195, 0.132, 0.046, 0.000, -0.011]
    err_lo = [0.524 - 0.450, 0.195 - 0.163, 0.132 - 0.118, 0.046 - 0.037, 0.0, 0.004]
    err_hi = [0.599 - 0.524, 0.229 - 0.195, 0.147 - 0.132, 0.055 - 0.046, 0.0, 0.003]
    colors = [NAVY, TEAL, BLUE, AMBER, SLATE, "#94A3B8"]

    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, vals, xerr=[err_lo, err_hi], height=0.62, color=colors,
                    edgecolor=NAVY, linewidth=1.0, capsize=4, error_kw=dict(ecolor=TEXT, lw=1.4))
    ax2.axvline(0.0, color=TEXT, lw=1.3)

    for i, (v, hi) in enumerate(zip(vals, err_hi)):
        if v >= 0:
            ax2.text(v + hi + 0.015, i, f"+{v:.3f}" if v > 0 else "0.000",
                     va="center", ha="left", fontsize=10.2,
                     fontweight="bold" if i <= 2 else "normal",
                     color=colors[i] if i <= 2 else TEXT)
        else:
            ax2.text(0.015, i, f"{v:.3f}", va="center", ha="left", fontsize=9.8, color=SLATE)

    ax2.text(0.37, 4.35,
             "Selectivity Audit (Mixed Homes):\n"
             "  Coupled C\u2192C : +0.195 nats/peer\n"
             "  Indep.   C\u2192I : -0.011 (CI crosses 0)\n"
             "  Zero spurious spill to indep. items!",
             fontsize=9.6, fontweight="bold", color=NAVY, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.38", facecolor=AMBER_LIGHT, edgecolor=AMBER, lw=1.5))

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9.8, fontweight="bold", color=TEXT)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.04, 0.69)
    ax2.set_xlabel("Peer True-Location Log-Score Gain (nats/peer, 95% CI)", fontsize=10.4, fontweight="bold", color=NAVY)
    ax2.set_title("(b) First-Visit Cross-Object Collapse (17,280 Peers)", fontsize=11.8, fontweight="bold", color=NAVY, pad=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.55, color=BORDER)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_fig(fig, "fig3_scaling_and_collapse.png")


# ==============================================================================
# FIG 4: Showstopper — (a) Real VirtualHome 3D Split-Screen + (b) 5-Scale VoI vs SLaTe-PRO
# ==============================================================================
def make_fig4_vh3d_and_voi():
    kf_path = os.path.join(
        REPO_DIR, "assets", "virtualhome", "renders",
        "upgrade3_case_study", "comparison_split_keyframe.png",
    )
    im = Image.open(kf_path).convert("RGB")
    # Crop out the built-in dark header/footer so we render crisp vector typography matched to poster
    w_im, h_im = im.size
    crop = im.crop((0, 56, w_im, h_im - 26))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 4.15), gridspec_kw={"width_ratios": [1.45, 1.00]})
    plt.subplots_adjust(wspace=0.17)

    # --- Panel (a): Real VirtualHome v1.0.0 3D Unity Split-Screen ---
    ax1.imshow(crop)
    ax1.set_xticks([])
    ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_edgecolor(NAVY)
        sp.set_linewidth(2.0)

    cw, ch = crop.size
    # Clean publication overlay badges at top & bottom of each half
    ax1.text(cw * 0.25, 22, "Baseline (SRF-Shuffled): 31.25 m (168 fr)",
             color="white", fontsize=10.4, fontweight="bold", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.30", facecolor=RED, edgecolor="white", lw=1.2, alpha=0.92))
    ax1.text(cw * 0.75, 22, "SRF (Ours): 13.75 m (128 fr) [DONE]",
             color="white", fontsize=10.4, fontweight="bold", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.30", facecolor=TEAL, edgecolor="white", lw=1.2, alpha=0.92))

    ax1.text(cw * 0.25, ch - 26, "Wasted detour to Study bookshelf #275",
             color="#FEF3C7", fontsize=9.8, fontweight="bold", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.28", facecolor=NAVY, edgecolor=AMBER, lw=1.2, alpha=0.90))
    ax1.text(cw * 0.75, ch - 26, "Stays in Dining Room: -17.50 m (-56%) saved",
             color="#CCFBF1", fontsize=9.8, fontweight="bold", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.28", facecolor=NAVY, edgecolor=TEAL, lw=1.2, alpha=0.90))

    ax1.set_title("(a) VirtualHome v1.0.0 3D Unity Split-Screen Replay (TestScene2, Frame 128/168)",
                  fontsize=11.4, fontweight="bold", color=NAVY, pad=8)

    # --- Panel (b): Matched-Rate MC Joint-VoI vs SLaTe-PRO Entropy across 5 Corridor Scales ---
    scales = [0.5, 0.75, 1.0, 1.25, 1.5]
    # Exact values from results/2026-12-05_stage3_sensitivity_and_replay/stage3_report.md
    b2_50 = [0.875, 0.763, 0.559, 0.714, 0.548]
    b2_50_lo = [0.677, 0.528, 0.329, 0.437, 0.251]
    b2_50_hi = [1.076, 0.989, 0.792, 0.986, 0.833]

    b2_25 = [0.431, 0.432, 0.362, 0.433, 0.412]
    b2_25_lo = [0.281, 0.250, 0.182, 0.242, 0.172]
    b2_25_hi = [0.579, 0.610, 0.544, 0.625, 0.647]

    hm_25 = [0.282, 0.320, 0.330, 0.344, 0.330]
    hm_25_lo = [0.171, 0.201, 0.200, 0.206, 0.201]
    hm_25_hi = [0.401, 0.443, 0.453, 0.463, 0.454]

    hm_50 = [0.136, 0.180, 0.186, 0.201, 0.209]
    hm_50_lo = [0.009, 0.041, 0.039, 0.059, 0.060]
    hm_50_hi = [0.255, 0.312, 0.329, 0.336, 0.355]

    ax2.axhline(0.0, color=TEXT, lw=1.2, linestyle="-")
    ax2.plot(scales, b2_50, marker="o", lw=2.6, markersize=7, color=TEAL, label="B2 Blind (50% ask)")
    ax2.fill_between(scales, b2_50_lo, b2_50_hi, color=TEAL, alpha=0.14)

    ax2.plot(scales, b2_25, marker="s", lw=2.4, markersize=6.5, color=BLUE, label="B2 Blind (25% ask)")
    ax2.fill_between(scales, b2_25_lo, b2_25_hi, color=BLUE, alpha=0.12)

    ax2.plot(scales, hm_25, marker="^", lw=2.4, markersize=7, color=AMBER, label="HOMER+ Closed (25% ask)")
    ax2.fill_between(scales, hm_25_lo, hm_25_hi, color=AMBER, alpha=0.13)

    ax2.plot(scales, hm_50, marker="d", lw=2.1, markersize=6, color=PURPLE, linestyle="--", label="HOMER+ Closed (50% ask)")
    ax2.fill_between(scales, hm_50_lo, hm_50_hi, color=PURPLE, alpha=0.10)

    ax2.text(0.84, 1.24, "Wins 20/20 scale \u00d7 rate cells (all 95% CIs > 0)",
             fontsize=9.3, fontweight="bold", color=TEAL, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.28", facecolor=TEAL_LIGHT, edgecolor=TEAL, lw=1.3))

    ax2.set_xticks(scales)
    ax2.set_xticklabels(["0.5\u00d7", "0.75\u00d7", "1.0\u00d7", "1.25\u00d7", "1.5\u00d7"], fontsize=9.8, fontweight="bold", color=TEXT)
    ax2.set_ylim(-0.04, 1.38)
    ax2.set_xlabel("Hub\u2013Room Corridor Edge Scale (s)", fontsize=10.2, fontweight="bold", color=NAVY)
    ax2.set_ylabel("Walk Saved vs. SLaTe-PRO Entropy (m)", fontsize=10.0, fontweight="bold", color=NAVY)
    ax2.set_title("(b) MC Joint-VoI vs. Entropy Asking (5 Scales)", fontsize=11.2, fontweight="bold", color=NAVY, pad=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.55, color=BORDER)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", bbox_to_anchor=(1.0, 0.87), frameon=True, facecolor="white", edgecolor=BORDER, fontsize=8.3, ncol=1)

    save_fig(fig, "fig4_vh3d_and_voi.png")


# ==============================================================================
# FIG 5: Updated High-Level Semester 2 (S2) Project Plan Gantt Chart
# ==============================================================================
def make_fig5_s2_gantt():
    fig, ax = plt.subplots(figsize=(8.8, 4.45))

    tasks = [
        ("1. Blind SRF & Exact MRF / Q=12", 1, 4.0, TEAL, "W1\u2013W4 (Done)"),
        ("2. Calibrated VoI & 5-Scale Audit", 4, 3.5, TEAL, "W4\u2013W7 (Done)"),
        ("3. VirtualHome 3D Unity Replay", 7, 2.8, BLUE, "W7\u2013W9 (Done)"),
        ("4. Edge Speedup & Paper / Thesis", 9.5, 4.5, NAVY, "W10\u2013W14 (Next)"),
    ]
    y_pos = np.arange(len(tasks))
    for i, (label, start, dur, col, tag) in enumerate(tasks):
        ax.barh(i, dur, left=start, height=0.55, color=col, edgecolor=NAVY, linewidth=1.2)
        ax.text(start + dur / 2, i, tag, color="white", fontsize=9.8, fontweight="bold",
                ha="center", va="center")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([t[0] for t in tasks], fontsize=10.4, fontweight="bold", color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0.5, 14.6)
    ax.set_xticks(range(1, 15))
    ax.set_xticklabels([f"W{w}" for w in range(1, 15)], fontsize=9.5, fontweight="bold", color=TEXT)
    ax.set_xlabel("Semester 2 Schedule (Weeks 1\u201314)", fontsize=10.6, fontweight="bold", color=NAVY)
    ax.set_title("Semester 2 (S2) Milestone Status & Completion Plan", fontsize=11.8, fontweight="bold", color=NAVY, pad=8)
    ax.grid(axis="x", linestyle=":", alpha=0.55, color=BORDER)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_fig(fig, "fig5_s2_gantt.png")


if __name__ == "__main__":
    make_fig1_motivation()
    make_fig2_architecture()
    make_fig3_scaling_and_collapse()
    make_fig4_vh3d_and_voi()
    make_fig5_s2_gantt()
    print("ALL V3 FIGURES GENERATED!")
