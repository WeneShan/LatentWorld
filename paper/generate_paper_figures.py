#!/usr/bin/env python3
"""Generate publication-grade IEEE RA-L vector figures from prospective B* and sealed V5 archives."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "paper" / "figures"

TEAL = "#006c78"
TEAL_LIGHT = "#2d9596"
AMBER = "#c46210"
SLATE = "#1e323c"
GRAY = "#607078"
RED = "#b53838"
BLUE = "#2b6cb0"
GREEN = "#23744b"
PURPLE = "#6b46c1"
NAVY = "#1a365d"
BG = "#f5f8f9"

# Designed at exact IEEE two-column width (7.0 in) so rendered font sizes >= 7.5-9.0 pt with zero downscaling.
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "axes.titlesize": 8.6,
    "axes.labelsize": 8.1,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#465963",
    "axes.linewidth": 0.75,
    "text.color": SLATE,
    "axes.labelcolor": SLATE,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
})


def save_both(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white", dpi=260)
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", facecolor="white", dpi=260)
    plt.close(fig)


def _find_contrast_table(bstar_sum: dict, experiment: str, shift: str, clock: str,
                         family: str, draw_count: int, scenario: str = "nominal"):
    for tbl in bstar_sum["report"]["contrasts"]:
        if (tbl["experiment"] == experiment and tbl["shift"] == shift
                and tbl["clock"] == clock and tbl["family"] == family
                and tbl["draw_count"] == draw_count and tbl["scenario"] == scenario):
            return tbl
    raise KeyError((experiment, shift, clock, family, draw_count, scenario))


def _paired_delta(tbl: dict, method: str, reference: str):
    if method == reference:
        return 0.0, [0.0, 0.0]
    for p in tbl["paired_cost"]:
        if p["method"] == method and p["reference"] == reference:
            return float(p["delta"]), [float(p["ci95"][0]), float(p["ci95"][1])]
        if p["method"] == reference and p["reference"] == method:
            return float(-p["delta"]), [float(-p["ci95"][1]), float(-p["ci95"][0])]
    raise KeyError((method, reference))


def _family_avg_cost(bstar_sum: dict, experiment: str, shift: str, clock: str,
                     families: tuple, draw_count: int, scenario: str, method: str,
                     metric: str = "penalized_cost"):
    vals = []
    for fam in families:
        tbl = _find_contrast_table(bstar_sum, experiment, shift, clock, fam, draw_count, scenario)
        vals.append(float(tbl["means"][method][metric]))
    return float(np.mean(vals))


def make_fig1_teaser(bstar_sum: dict, out_dir: Path, *, smoke_mode: bool = False):
    """Fig. 1: (a) Correctly attributed VirtualHome 3D trace + (b) E1 Mixed H1/H2 + (c) E2 Q=12 paired gains."""
    img_top = Image.open(ROOT / "assets/virtualhome/renders/upgrade3_case_study/comparison_split_keyframe.png")

    fig = plt.figure(figsize=(7.7, 2.68))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 0.96, 0.98], wspace=0.56,
                          left=0.01, right=0.99, top=0.87, bottom=0.22)

    # (a) Illustrative VirtualHome 3D replay with exact provenance label
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.imshow(img_top)
    ax_a.axis("off")
    ax_a.set_title("(a) 3D VirtualHome Replay", loc="left",
                   fontweight="bold", pad=5, fontsize=8.5)
    ax_a.text(
        0.48, -0.06,
        "Legacy SRF vs. Shuffled-SRF (floorplan m):\n"
        "Office detour 31.25 m (5v) vs. Dining 13.75 m (4v)",
        transform=ax_a.transAxes, ha="center", va="top", fontsize=7.6, color="#2f414a", linespacing=1.28,
    )

    # (b) Prospective E1 Mixed (4,1,1) paired delta vs. Analytic Product (N=1024, 95% CIs)
    ax_b = fig.add_subplot(gs[0, 1])
    t_e1_mix = _find_contrast_table(bstar_sum, "E1", "random", "local", "mixed", 1024, "nominal")
    e1_specs = [
        ("Monolithic", "monolithic", RED),
        ("Adaptive Ctrl", "adaptive_regime_control", AMBER),
        ("B* Decision", "bstar_decision", TEAL),
        ("B* Predictive", "bstar_predictive", TEAL_LIGHT),
        ("Chow-Liu Tree", "chow_liu_tree", PURPLE),
        ("B* BF-Only", "bstar_bf_only", GRAY),
        ("Oracle Block", "oracle_partition", GREEN),
    ]
    yb = np.arange(len(e1_specs))
    means_b, lo_b, hi_b, cols_b = [], [], [], []
    for _, mkey, col in e1_specs:
        d_val, ci = _paired_delta(t_e1_mix, mkey, "analytic_product")
        sv = -d_val
        sv_lo, sv_hi = -ci[1], -ci[0]
        means_b.append(sv)
        lo_b.append(max(0.0, sv - sv_lo))
        hi_b.append(max(0.0, sv_hi - sv))
        cols_b.append(col)

    ax_b.axvline(0.0, color="#7d8f98", lw=0.9, ls="--", zorder=1)
    ax_b.barh(yb, means_b, xerr=[lo_b, hi_b], height=0.62, color=cols_b, alpha=0.92, zorder=3,
              error_kw=dict(ecolor=SLATE, lw=0.85, capsize=2.0))
    ax_b.set_yticks(yb, [x[0] for x in e1_specs], fontsize=7.4)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Saving vs. Product (eq-m $\\uparrow$)", fontsize=7.9)
    ax_b.set_title("(b) E1 Mixed $(4,1,1)$ ($Q\\!=\\!6$)", loc="left", fontweight="bold", pad=4, fontsize=8.4)
    ax_b.grid(axis="x", alpha=0.25, lw=0.6, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # (c) Prospective E2 Non-Bipartite Q=12 paired saving vs. Monolithic across all 192 homes (N=1024)
    ax_c = fig.add_subplot(gs[0, 2])
    e2_specs = [
        ("Oracle Block", "oracle_partition", GREEN),
        ("Analytic Prod.", "analytic_product", BLUE),
        ("Adaptive Ctrl", "adaptive_regime_control", AMBER),
        ("B* BF-Only", "bstar_bf_only", GRAY),
        ("B* Decision", "bstar_decision", TEAL),
        ("B* Predictive", "bstar_predictive", TEAL_LIGHT),
        ("Chow-Liu Tree", "chow_liu_tree", PURPLE),
    ]
    yc = np.arange(len(e2_specs))
    fams = ("linked", "mixed", "independent")
    means_c = []
    for _, mkey, _ in e2_specs:
        d_fams = [_paired_delta(_find_contrast_table(bstar_sum, "E2", "random", "local", f, 1024, "nominal"),
                                mkey, "monolithic")[0] for f in fams]
        means_c.append(-float(np.mean(d_fams)))
    cols_c = [x[2] for x in e2_specs]

    xerr_lo = np.zeros(len(e2_specs))
    xerr_hi = np.zeros(len(e2_specs))
    paired_means_path = ROOT / "results" / "2026-12-07_bstar_fresh_e1_e2" / "household_paired_means.json"
    if not smoke_mode and not paired_means_path.exists():
        raise FileNotFoundError(
            f"Missing required Git-tracked household paired snapshot for Fig. 1c CIs: {paired_means_path}"
        )
    if paired_means_path.exists():
        pm = json.loads(paired_means_path.read_text())
        by_fam = {
            c["family"]: c["penalized_cost"]
            for c in pm["cells"]
            if (c["experiment"], c["shift"], c["clock"], c["draw_count"], c["scenario"])
            == ("E2", "random", "local", 1024, "nominal")
        }
        if not smoke_mode and set(by_fam) != set(fams):
            raise ValueError(
                f"Incomplete E2 family snapshot in {paired_means_path}: got {sorted(by_fam)}, expected {sorted(fams)}"
            )
        if set(by_fam) == set(fams):
            for idx_m, (_, mkey, _) in enumerate(e2_specs):
                rng = np.random.default_rng(5001)
                f_boots = []
                for f in fams:
                    dif = np.asarray(by_fam[f]["monolithic"]) - np.asarray(by_fam[f][mkey])
                    cnts = rng.multinomial(len(dif), np.full(len(dif), 1.0 / len(dif)), size=10000)
                    f_boots.append((cnts @ dif) / len(dif))
                sv_lo, sv_hi = np.quantile(np.mean(f_boots, axis=0), [0.025, 0.975])
                xerr_lo[idx_m] = max(0.0, means_c[idx_m] - float(sv_lo))
                xerr_hi[idx_m] = max(0.0, float(sv_hi) - means_c[idx_m])
    else:
        h4_test = next((t for t in bstar_sum["report"]["tests"] if t["test"] == "H4"), None)
        if h4_test and h4_test.get("ci95") is not None:
            idx_dec = [x[1] for x in e2_specs].index("bstar_decision")
            sv_dec = -float(h4_test["delta"])
            sv_lo, sv_hi = -float(h4_test["ci95"][1]), -float(h4_test["ci95"][0])
            xerr_lo[idx_dec] = max(0.0, sv_dec - sv_lo)
            xerr_hi[idx_dec] = max(0.0, sv_hi - sv_dec)

    ax_c.axvline(0.0, color="#7d8f98", lw=0.9, ls="--", zorder=1)
    ax_c.barh(yc, means_c, xerr=[xerr_lo, xerr_hi], height=0.62, color=cols_c, alpha=0.92, zorder=3,
              error_kw=dict(ecolor=SLATE, lw=0.85, capsize=2.0))
    ax_c.set_yticks(yc, [x[0] for x in e2_specs], fontsize=7.4)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("Saving vs. Monolithic (eq-m $\\uparrow$)", fontsize=7.9)
    ax_c.set_title("(c) E2 Non-Bipartite ($Q\\!=\\!12$)", loc="left", fontweight="bold", pad=4, fontsize=8.4)
    span_c = max(0.4, max(v + h for v, h in zip(means_c, xerr_hi)))
    ax_c.set_xlim(-0.04, span_c * 1.32)
    for idx, (sv, hi_e) in enumerate(zip(means_c, xerr_hi)):
        ax_c.text(max(sv + hi_e, 0.0) + 0.03 * span_c, idx, f"{sv:+.2f}",
                  va="center", ha="left", fontsize=7.2, color=SLATE)
    ax_c.grid(axis="x", alpha=0.25, lw=0.6, zorder=0)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    save_both(fig, out_dir, "fig1_teaser")


def make_fig2_architecture(out_dir: Path):
    """Fig. 2: Publication-grade IEEE Architecture Diagram (zero border touches, crisp >= 6.2-7.0 pt rendered text)."""
    fig, ax = plt.subplots(figsize=(10.1, 2.92))
    ax.set_xlim(0, 151)
    ax.set_ylim(0, 40)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc=BG, ec=TEAL, title_c=SLATE, lw=1.25):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.1",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
        ))
        ax.text(x + w / 2, y + h - 1.0, title, ha="center", va="top",
                fontsize=8.9, fontweight="bold", color=title_c, linespacing=1.12, zorder=3)
        ax.text(x + w / 2, y + (h - 3.8) / 2 + 0.3, body, ha="center", va="center",
                fontsize=7.9, color="#233741", linespacing=1.32, zorder=3)

    def arrow(x1, y1, x2, y2, color=SLATE, rad=0.0):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.0,head_width=3.0",
            color=color, linewidth=1.25, zorder=4
        ))

    bands = [
        (0.6, 50.8, "1. General-Q Selective Flow"),
        (53.2, 50.6, "2. Observable-Outcome B* Selection"),
        (105.6, 44.8, "3. Packed Revisitable Search"),
    ]
    for x0, w, lbl in bands:
        ax.add_patch(FancyBboxPatch(
            (x0, 0.7), w, 38.4, boxstyle="round,pad=0.2,rounding_size=1.2",
            facecolor="#fbfcfd", edgecolor="#c8d4da", linewidth=0.9, linestyle="--", zorder=0
        ))
        ax.text(x0 + w / 2, 38.3, lbl, ha="center", va="top",
                fontsize=9.0, fontweight="bold", color="#4d5e68")

    # Band 1 (0.6 .. 51.4)
    box(1.8, 20.2, 23.0, 14.5, "Censored Patrols",
        "5-ch $(\\alpha,y,\\alpha\\bar{y})$+alt\n"
        "Causal GRU unaries\n"
        "Co-insp. $n_{\\mathrm{eff}}(i,j)$",
        fc="#eef4f6", ec="#5a7684")
    box(27.2, 20.2, 23.0, 14.5, "Two-Stage Gate",
        "Pre-gate $g_{\\mathrm{dir},ij}(\\delta_{\\mathrm{dir}}) R_{ij}$\n"
        "2-hop $\\delta_2 w_{ij} H_{ij}(\\delta_{\\mathrm{hop}})$\n"
        "Final gate $g_{ij}(z)$",
        fc="#e6f3f4", ec=TEAL, lw=1.25)
    box(1.8, 2.1, 48.4, 14.8, "General-Q Masked Discrete Flow",
        "$\\lfloor Q/2\\rfloor$ $K^2$-pairs + odd $K$-token ($N$ draws)\n"
        "$B_0(x\\mid h)=(1\\!-\\!\\epsilon)\\hat{p}_{\\mathrm{emp}}(x)+\\epsilon\\prod_i \\tilde{p}_i(x_i)$",
        fc="#d8ecee", ec=TEAL, lw=1.35, title_c="#004a58")

    # Band 2 (53.2 .. 103.8)
    box(54.5, 20.2, 48.0, 14.5, "Matched-Null BF & Subset DP (B*)",
        "Soft-map LLR $\\ell_{ij}^{\\mathrm{patrol}}$ ($K^K\\!=\\!256$, zero null)\n"
        "5-feat ratio-assoc. $\\hat{\\mu}_C$, exact $O(3^Q)$ DP ($|C|\\!\\leq\\!6$)",
        fc="#f3eefb", ec=PURPLE, lw=1.25, title_c="#442b84")
    box(54.5, 2.1, 48.0, 14.8, "Nested Menu & Block Projection",
        "$B_{\\mathcal{P}}^{\\mathrm{proj}}=\\prod_{C\\in\\mathcal{P}}\\mathrm{Marg}_C(B_0)$, $|\\Delta b_i^0|\\!\\leq\\!4{\\times}10^{-15}$\n"
        "Menu $\\mathcal{M}_{B^*}=\\mathcal{M}_{\\mathrm{ctrl}}\\cup\\{\\mathcal{P}_{B^*}(0.5\\lambda,1\\lambda,1.5\\lambda)\\}$",
        fc="#eaf4f4", ec=TEAL, lw=1.35, title_c="#004a58")

    # Band 3 (105.6 .. 150.4)
    box(106.9, 20.2, 42.2, 14.5, "Packed Contractions & VoI",
        "Unified blocks, tree & $M\\!=\\!2$ $F_B^\\pi(k)$\n"
        "Adaptive query $\\widehat{\\mathrm{VoI}}_\\Pi(q_j;B)\\!>\\!c_{\\mathrm{ask}}$",
        fc="#fdf3ea", ec=AMBER, lw=1.25, title_c="#8c4308")
    box(106.9, 2.1, 42.2, 14.8, "2-Branch Shared Occlusion",
        "Gate $O_{u,v}\\!\\sim\\!\\mathrm{Bern}(p_{\\mathrm{open}}(u))$, $d_{iu}\\mathbf{1}[x_i\\!=\\!u]$\n"
        "Exact open/closed posterior mixture",
        fc="#eef6f1", ec=GREEN, lw=1.25, title_c="#1f593c")

    # Connecting arrows
    arrow(25.1, 27.4, 26.9, 27.4, color=TEAL)
    arrow(13.3, 20.0, 13.3, 17.1, color="#5a7684")
    arrow(38.7, 20.0, 38.7, 17.1, color=TEAL)
    arrow(50.5, 9.5, 54.2, 9.5, color=TEAL)
    arrow(50.5, 27.0, 54.2, 27.0, color=PURPLE)
    arrow(78.5, 20.0, 78.5, 17.1, color=PURPLE)
    arrow(102.8, 11.0, 106.6, 24.6, color=TEAL, rad=-0.06)
    arrow(102.8, 8.6, 106.6, 8.6, color=GREEN)
    arrow(128.0, 20.0, 128.0, 17.1, color=AMBER)

    save_both(fig, out_dir, "fig2_architecture")


def make_fig3_mechanisms_and_homer(bstar_sum: dict, v5_e1_sum: dict, e4_occl_sum: dict, out_dir: Path):
    """Fig. 3: (a) E1 2x2 Schedules/Clocks, (b) E1 Common 12-Step Sensor/Query Sweep, (c) E3 2x2 Gate, (d) E4 Occlusion."""
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.38), constrained_layout=True)

    # (a) Prospective E1 Shift Schedule x Latent Clock on Coupled/Mixed (common 12-step sweep, N=1024)
    ax = axes[0, 0]
    designs = [
        ("Rand/\nLocal", "random", "local"),
        ("Rand/\nShared", "random", "shared"),
        ("Fixed/\nLocal", "fixed", "local"),
        ("Fixed/\nShared", "fixed", "shared"),
    ]
    x = np.arange(len(designs))
    w = 0.20
    bar_specs = [
        (-1.5 * w, "monolithic", "Monolithic", RED),
        (-0.5 * w, "analytic_product", "Product", BLUE),
        (0.5 * w, "adaptive_regime_control", "Adapt. Ctrl", AMBER),
        (1.5 * w, "bstar_decision", "B* Decision", TEAL),
    ]
    for offset, dep, lbl, col in bar_specs:
        vals = [
            _family_avg_cost(bstar_sum, "E1", sh, cl, ("linked", "mixed"), 1024, "nominal", dep)
            for _, sh, cl in designs
        ]
        ax.bar(x + offset, vals, width=w, color=col, label=lbl, alpha=0.92)
    ax.set_xticks(x, [d[0] for d in designs], fontsize=7.4)
    ax.set_ylabel("Coupled/Mixed cost (eq-m $\\downarrow$)", fontsize=7.8)
    ax.set_title("(a) E1 Shift $\\times$ Clock ($Q\\!=\\!6$, 12-Step)", loc="left", fontweight="bold")
    vals_all = [p.get_height() for p in ax.patches if np.isfinite(p.get_height()) and p.get_height() > 0]
    if vals_all:
        lo_v, hi_v = min(vals_all), max(vals_all)
        pad = max(1.2, 0.30 * (hi_v - lo_v))
        ax.set_ylim(max(0.0, lo_v - pad), hi_v + 1.55 * pad)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=6.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) Prospective E1 Imperfect Sensor, Occlusion & Adaptive Query Sweep (paired saving vs. Analytic Product!)
    ax = axes[0, 1]
    scen_list = [
        ("Perf.\n$1.0$", "perfect"),
        ("Nom.\n$.85$", "nominal"),
        ("Low\n$.70$", "low"),
        ("Mism.\n$.85/.70$", "mismatch"),
        ("Shr.\nOccl.", "shared"),
        ("Ask\n$c\\!=\\!1$", "ask_1"),
        ("Ask\n$c\\!=\\!6$", "ask_6"),
    ]
    xs = np.arange(len(scen_list))
    ax.axhline(0.0, color="#7d8f98", lw=0.85, ls="--")
    prod_ys = [
        _family_avg_cost(bstar_sum, "E1", "random", "local", ("linked", "mixed"), 1024, sc, "analytic_product")
        for _, sc in scen_list
    ]
    for dep, lbl, col, mk, ls in [
        ("monolithic", "Monolithic", RED, "s", "--"),
        ("adaptive_regime_control", "Adapt. Ctrl", AMBER, "d", "-."),
        ("bstar_predictive", "B* Pred.", TEAL_LIGHT, "P", "-"),
        ("bstar_decision", "B* Decision", TEAL, "o", "-"),
    ]:
        ys = [
            p_y - _family_avg_cost(bstar_sum, "E1", "random", "local", ("linked", "mixed"), 1024, sc, dep)
            for p_y, (_, sc) in zip(prod_ys, scen_list)
        ]
        ax.plot(xs, ys, marker=mk, ls=ls, color=col, lw=1.45, ms=4.2, label=lbl)
    ax.set_xticks(xs, [s[0] for s in scen_list], fontsize=7.0)
    ax.set_ylabel("Saving vs. Product (eq-m $\\uparrow$)", fontsize=7.8)
    ax.set_title("(b) E1 Sensor & Query Saving vs. Product", loc="left", fontweight="bold")
    ax.set_ylim(-0.08, 0.86)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="upper right", fontsize=6.9, ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (c) Sealed E3 Matched 2x2 Gate Interventions separating Linked vs. Mixed households
    ax = axes[1, 0]
    e3_rows = v5_e1_sum["report"].get("E3_household_paired", [])
    contrasts = [
        ("Direct\n(Hop On)", "direct_at_hop_on"),
        ("Direct\n(Hop Off)", "direct_at_hop_off"),
        ("2-Hop\n(Dir On)", "hop_at_direct_on"),
        ("2-Hop $\\times$\nDirect", "interaction"),
        ("Remove\n2-Hop", "remove_hop2"),
    ]
    xc = np.arange(len(contrasts))
    wc = 0.20
    for offset, dep, fam, lbl, col, al in [
        (-1.5 * wc, "monolithic", "linked", "Mono. Linked", RED, 0.92),
        (-0.5 * wc, "monolithic", "mixed", "Mono. Mixed", AMBER, 0.88),
        (0.5 * wc, "learned_factorized", "linked", "Proj. Linked", TEAL, 0.92),
        (1.5 * wc, "learned_factorized", "mixed", "Proj. Mixed", BLUE, 0.88),
    ]:
        vals_e3 = []
        for _, cname in contrasts:
            rec = next((r for r in e3_rows
                        if r["intervention"] == "retrained" and r["deployment"] == dep
                        and r["family"] == fam and r["contrast"] == cname), None)
            vals_e3.append(float(rec["delta_cost"]) if rec is not None else 0.0)
        ax.bar(xc + offset, vals_e3, width=wc, color=col, label=lbl, alpha=al)
    ax.axhline(0.0, color="#7d8f98", lw=0.85, ls="--")
    ax.set_xticks(xc, [c[0] for c in contrasts], fontsize=6.9)
    ax.set_ylim(-0.21, 0.63)
    ax.set_ylabel("$\\Delta$ Penalized cost (eq-m)", fontsize=7.8)
    ax.set_title("(c) E3 $2\\times 2$ Gate Audit (Linked vs. Mixed)", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="upper left", fontsize=6.5, ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (d) Prospective E4 Fixed-Environment Shared-Occlusion Filter (Exact 2-Branch minus Matched 0.7225 Indep.)
    ax = axes[1, 1]
    probes = e4_occl_sum["report"]["posterior_probe"]
    p_rows = [
        ("Within 31-Site\n($d\\!=\\!0.85$)", "within", "topological_31", 0.85),
        ("Within 3D XYZ\n($d\\!=\\!0.85$)", "within", "euclidean_xyz_covered", 0.85),
        ("LOHO 31-Site\n($d\\!=\\!0.85$)", "loho", "topological_31", 0.85),
        ("LOHO 3D XYZ\n($d\\!=\\!0.85$)", "loho", "euclidean_xyz_covered", 0.85),
    ]
    yd = np.arange(len(p_rows))
    wd = 0.26
    for offset, arm, albl, col in [
        (-wd, "monolithic_srf", "Monolithic SRF", RED),
        (0.0, "analytic_product", "Product Proj.", BLUE),
        (wd, "chow_liu_srf_projection", "Chow-Liu Proj.", PURPLE),
    ]:
        ms, los, his = [], [], []
        for _, mode, geom, det in p_rows:
            rec = next(r for r in probes if r["mode"] == mode and r["geometry"] == geom
                       and abs(r["conditional_detection"] - det) < 1e-6 and r["arm"] == arm)
            sm = rec["posterior_nll"]["shared_minus_matched"]
            m_v = float(sm["mean"])
            ms.append(m_v)
            los.append(max(0.0, m_v - float(sm["ci95"][0])))
            his.append(max(0.0, float(sm["ci95"][1]) - m_v))
        ax.barh(yd + offset, ms, xerr=[los, his], height=wd, color=col, label=albl, alpha=0.90,
                error_kw=dict(ecolor=SLATE, lw=0.75, capsize=1.8))
    ax.axvline(0.0, color=SLATE, lw=0.85, ls="--")
    ax.set_yticks(yd, [r[0] for r in p_rows], fontsize=7.1)
    ax.invert_yaxis()
    ax.set_xlim(-0.072, 0.048)
    ax.set_xlabel("$\\Delta$ Posterior NLL: Exact 2-Branch $-$ Matched (nats $\\downarrow$)", fontsize=7.5)
    ax.set_title("(d) E4 Fixed-Coin Shared-Occlusion Filter", loc="left", fontweight="bold")
    ax.grid(axis="x", alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="upper right", fontsize=6.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_both(fig, out_dir, "fig3_mechanisms_and_homer")


def make_fig4_scaling_and_pareto(bstar_sum: dict, e5_sum: dict, out_dir: Path):
    """Fig. 4: 1x3 Aligned-Budget Scaling & Pareto (E2 sample complexity, E5 stage latency, E5 aligned frontier)."""
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.58), constrained_layout=True)

    # (a) Aligned-Budget E2 Q=12 Penalized Cost across N in {256, 1024, 4096, 16384}
    ax = axes[0]
    budgets = sorted({tbl["draw_count"] for tbl in bstar_sum["report"]["contrasts"] if tbl["experiment"] == "E2"})
    fams = ("linked", "mixed", "independent")
    for dep, lbl, col, mk, ls in [
        ("monolithic", "Monolithic", RED, "s", "--"),
        ("analytic_product", "Product", BLUE, "^", ":"),
        ("adaptive_regime_control", "Adapt. Ctrl", AMBER, "v", "-."),
        ("bstar_predictive", "B* Pred.", TEAL_LIGHT, "P", "-"),
        ("bstar_decision", "B* Decision", TEAL, "o", "-"),
        ("chow_liu_tree", "Chow-Liu", PURPLE, "d", "--"),
    ]:
        ys = [
            _family_avg_cost(bstar_sum, "E2", "random", "local", fams, b, "nominal", dep, "penalized_cost")
            for b in budgets
        ]
        ax.plot(range(len(budgets)), ys, marker=mk, ls=ls, color=col, lw=1.4, ms=4.0, label=lbl)
    ax.set_xticks(range(len(budgets)), [str(b) for b in budgets], fontsize=7.4)
    ax.set_ylim(124.95, 126.02)
    ax.set_xlabel("Matched budget $N$ ($Q\\!=\\!12$)", fontsize=7.9)
    ax.set_ylabel("Penalized cost (eq-m $\\downarrow$)", fontsize=7.9)
    ax.set_title("(a) Aligned-Budget E2 Cost", loc="left", fontweight="bold")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="upper right", fontsize=6.8, ncol=2, handlelength=1.25, columnspacing=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) Homogeneous Xeon Gold 5218 + RTX 3090 E5 Stage-Resolved Whole-Episode Latency at Q=12, N=1024
    ax = axes[1]
    e5_cells = e5_sum["report"]["cells"]
    avail_n = sorted({c["draw_count"] for c in e5_cells if c["benchmark"] == "E2"})
    target_n = 1024 if 1024 in avail_n else avail_n[-1]
    cell_map = {(c["benchmark"], c["draw_count"], c["mode"]): c for c in e5_cells}

    modes_order = [
        ("Prod.", "analytic_product"),
        ("CL\nTree", "chow_liu_tree"),
        ("Mono.", "monolithic"),
        ("B*\nPred.", "bstar_predictive"),
        ("Adapt.\nCtrl", "adaptive_regime_control"),
        ("B*\nDec.", "bstar_decision"),
        ("Re-\nenc.", "reencode"),
    ]
    xb = np.arange(len(modes_order))
    bottoms = np.zeros(len(modes_order))
    stage_specs = [
        ("encoding", "Encode", "#5a7684"),
        ("shared_forecast_sampling", "Flow Draw", TEAL_LIGHT),
        ("causal_bf_and_selection", "BF + Select", PURPLE),
        ("block_solver", "Proj./MRF", AMBER),
        ("packed_full_episode", "Packed Search", GREEN),
    ]
    for stg_key, stg_lbl, stg_col in stage_specs:
        heights = np.array([
            float(cell_map[("E2", target_n, m)]["timing"][stg_key]["median_ms"] or 0.0)
            for _, m in modes_order
        ])
        ax.bar(xb, heights, bottom=bottoms, width=0.58, color=stg_col, label=stg_lbl)
        bottoms += heights
    for idx, tot in enumerate(bottoms):
        e2e = cell_map[("E2", target_n, modes_order[idx][1])]["timing"]["end_to_end"]["median_ms"]
        disp = e2e if e2e is not None else tot
        ax.text(idx, tot + 0.02 * max(bottoms.max(), 1.0), f"{disp:.0f}",
                ha="center", va="bottom", fontsize=6.8, color=SLATE)
    ax.set_xticks(xb, [m[0] for m in modes_order], fontsize=6.7)
    ax.set_ylim(0, max(bottoms.max() * 1.58, 10.0))
    ax.set_ylabel("Whole-episode latency (ms $\\downarrow$)", fontsize=7.9)
    ax.set_title(f"(b) E5 Latency ($Q\\!=\\!12, N\\!=\\!{target_n}$)", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="upper left", fontsize=6.8, ncol=2, handlelength=1.2, columnspacing=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (c) Aligned-Budget E5 Whole-Episode Latency vs. Full-Cohort E2 Cost (all 7 non-reencode modes!)
    ax = axes[2]
    mode_styles = [
        ("monolithic", "Monolithic", RED, "s"),
        ("analytic_product", "Product", BLUE, "^"),
        ("clock_m2_singleton", "Clock M=2", "#5a7684", "X"),
        ("chow_liu_tree", "Chow-Liu", PURPLE, "d"),
        ("adaptive_regime_control", "Adapt. Ctrl", AMBER, "v"),
        ("bstar_predictive", "B* Pred.", TEAL_LIGHT, "P"),
        ("bstar_decision", "B* Decision", TEAL, "o"),
    ]
    cohort_pts = []
    for mode_key, mlbl, mcol, mmk in mode_styles:
        xs_p, ys_p = [], []
        for b in budgets:
            if ("E2", b, mode_key) not in cell_map:
                continue
            tbl_chk = _find_contrast_table(bstar_sum, "E2", "random", "local", "linked", b, "nominal")
            if mode_key not in tbl_chk["means"]:
                continue
            lat = float(cell_map[("E2", b, mode_key)]["timing"]["end_to_end"]["median_ms"])
            cst = _family_avg_cost(bstar_sum, "E2", "random", "local", fams, b, "nominal", mode_key, "penalized_cost")
            xs_p.append(lat)
            ys_p.append(cst)
            cohort_pts.append((lat, cst))
        if not xs_p:
            continue
        ax.plot(xs_p, ys_p, ls="-", lw=1.2, color=mcol, alpha=0.80)
        ax.scatter(xs_p, ys_p, marker=mmk, s=28, color=mcol, label=mlbl, zorder=3)
    for x0, y0 in cohort_pts:
        dominated = any((x1 <= x0 and y1 <= y0) and (x1 < x0 or y1 < y0) for x1, y1 in cohort_pts)
        if not dominated:
            ax.scatter([x0], [y0], s=66, facecolors="none", edgecolors=SLATE, linewidths=1.05, zorder=4)
    ax.set_xscale("log")
    ax.set_ylim(124.95, 126.08)
    ax.set_xlabel("Whole-episode latency (ms, log $\\downarrow$)", fontsize=7.9)
    ax.set_ylabel("E2 cohort cost (eq-m $\\downarrow$)", fontsize=7.9)
    ax.set_title("(c) Aligned Cost-Latency Frontier", loc="left", fontweight="bold")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="upper right", fontsize=6.6, ncol=2, handlelength=1.1, columnspacing=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_both(fig, out_dir, "fig4_scaling_and_pareto")


def main():
    parser = argparse.ArgumentParser(description="Generate prospective B* and V5 IEEE RA-L vector figures.")
    parser.add_argument("--smoke-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--fig2-only", action="store_true")
    args = parser.parse_args()

    make_fig2_architecture(args.out_dir)
    if args.fig2_only:
        print(f"Generated fig2_architecture in {args.out_dir}")
        return

    res = ROOT / "results"
    if args.smoke_dir is not None:
        bstar_path = args.smoke_dir / "2026-12-07_bstar_fresh_e1_e2" / "summary.json"
        e4_occl_path = args.smoke_dir / "2026-12-07_bstar_e4_occlusion" / "summary.json"
        e5_path = args.smoke_dir / "2026-12-07_bstar_e5_timing" / "summary.json"
    else:
        bstar_path = res / "2026-12-07_bstar_fresh_e1_e2" / "summary.json"
        e4_occl_path = res / "2026-12-07_bstar_e4_occlusion" / "summary.json"
        e5_path = res / "2026-12-07_bstar_e5_timing" / "summary.json"

    v5_e1_path = res / "2026-12-06_v5_e1_e3" / "summary.json"

    bstar_sum = json.loads(bstar_path.read_text())
    v5_e1_sum = json.loads(v5_e1_path.read_text())
    e4_occl_sum = json.loads(e4_occl_path.read_text())
    e5_sum = json.loads(e5_path.read_text())

    make_fig1_teaser(bstar_sum, args.out_dir, smoke_mode=args.smoke_dir is not None)
    make_fig3_mechanisms_and_homer(bstar_sum, v5_e1_sum, e4_occl_sum, args.out_dir)
    make_fig4_scaling_and_pareto(bstar_sum, e5_sum, args.out_dir)
    print(f"Generated all 4 IEEE RA-L figures in {args.out_dir}")


if __name__ == "__main__":
    main()
