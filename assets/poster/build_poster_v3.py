"""Build PSP305 Interim Poster v3 on the official XJTLU template, incorporating
Stage 1-3 (Calibrated MC Joint-VoI, 5-scale topology sensitivity, first-visit
cross-object collapse), Part A (Exact MRF + zero-shot Q=12 3.07x scaling),
and real VirtualHome v1.0.0 3D Unity split-screen renders."""
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from pptx.oxml import parse_xml
from PIL import Image

TEMPLATE_PATH = r"C:\Users\Wene\Downloads\PSP305_Interim Poster Template.pptx"
OUT_DIR = r"C:\Users\Wene\.gemini\antigravity\scratch\fyp-poster"
FIG_DIR = os.path.join(OUT_DIR, "figures_v3")
OUT_PPTX = os.path.join(OUT_DIR, "Haoran_Zheng_2359982_PSP305_Interim_Poster.pptx")

# Colors harmonized with official template & v3 figures
C_NAVY = RGBColor(0x10, 0x26, 0x3B)
C_TEAL = RGBColor(0x00, 0x8B, 0x82)
C_BLUE = RGBColor(0x25, 0x63, 0xEB)
C_AMBER = RGBColor(0xC2, 0x70, 0x06)
C_TEXT = RGBColor(0x12, 0x1E, 0x2B)
C_SLATE = RGBColor(0x47, 0x55, 0x69)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_PALE = RGBColor(0xF1, 0xF5, 0xF9)
C_MINT = RGBColor(0xE6, 0xF5, 0xF3)
C_SAND = RGBColor(0xFE, 0xF4, 0xE6)
C_BLUE_BG = RGBColor(0xEB, 0xF2, 0xFF)
C_BORDER = RGBColor(0x94, 0xA3, 0xB8)

FONT_BODY = "Times New Roman"
FONT_TITLE = "Georgia"


def set_run(run, text, size_pt=25, bold=False, italic=False, color=C_TEXT, font_name=FONT_BODY):
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color


def clear_highlight(run):
    rPr = run._r.find(qn("a:rPr"))
    if rPr is not None:
        for hl in rPr.findall(qn("a:highlight")):
            rPr.remove(hl)


def add_textbox(slide, x, y, w, h, paragraphs, line_spacing=1.12, space_after_pt=5, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for pi, runs_spec in enumerate(paragraphs):
        p = tf.paragraphs[0] if pi == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after_pt)
        p.space_before = Pt(0)
        for spec in runs_spec:
            txt = spec[0]
            sz = spec[1] if len(spec) > 1 else 25
            bld = spec[2] if len(spec) > 2 else False
            itl = spec[3] if len(spec) > 3 else False
            col = spec[4] if len(spec) > 4 else C_TEXT
            r = p.add_run()
            set_run(r, txt, size_pt=sz, bold=bld, italic=itl, color=col)
    return tb


def add_card(slide, x, y, w, h, fill_rgb, border_rgb, accent_left_rgb=None, line_pt=1.5):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.08
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_rgb
    sh.line.color.rgb = border_rgb
    sh.line.width = Pt(line_pt)
    if accent_left_rgb is not None:
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y + 0.05), Inches(0.14), Inches(h - 0.10))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_left_rgb
        bar.line.fill.background()
    return sh


def set_cell_borders(cell, color_hex="94A3B8", width_emu="12700"):
    tcPr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        for old in tcPr.findall(qn(f"a:{edge}")):
            tcPr.remove(old)
        ln = parse_xml(
            f'<a:{edge} xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" w="{width_emu}" cap="flat" cmpd="sng" algn="ctr">'
            f'<a:solidFill><a:srgbClr val="{color_hex}"/></a:solidFill>'
            f'</a:{edge}>'
        )
        tcPr.append(ln)


def add_styled_table(
    slide, x, y, w, h, headers, rows, col_widths, font_size=24,
    highlight_row_idxs=None, bold_cells=None, aligns=None
):
    highlight_row_idxs = set(highlight_row_idxs or [])
    bold_cells = set(bold_cells or [])
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    for ci, htxt in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.04)
        cell.margin_right = Inches(0.04)
        cell.margin_top = Inches(0.025)
        cell.margin_bottom = Inches(0.025)
        set_cell_borders(cell, "10263B", "12700")
        p = cell.text_frame.paragraphs[0]
        p.alignment = aligns[ci] if aligns else (PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER)
        r = p.add_run()
        set_run(r, htxt, size_pt=font_size, bold=True, color=C_WHITE)

    for ri, row in enumerate(rows):
        is_hl = ri in highlight_row_idxs
        bg = C_MINT if is_hl else (C_WHITE if ri % 2 == 0 else C_PALE)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.04)
            cell.margin_right = Inches(0.04)
            cell.margin_top = Inches(0.012)
            cell.margin_bottom = Inches(0.012)
            set_cell_borders(cell, "B9C6D2", "9525")
            p = cell.text_frame.paragraphs[0]
            p.alignment = aligns[ci] if aligns else (PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER)
            is_best = (ri, ci) in bold_cells
            col = C_NAVY if (ci == 0 and is_hl) else (C_TEAL if (is_best and is_hl) else (C_NAVY if is_best else C_TEXT))
            r = p.add_run()
            set_run(r, val, size_pt=font_size, bold=(is_best or (ci == 0 and is_hl)), color=col)
    return tbl_shape


def add_picture_fitted(slide, img_path, x, y, max_w, max_h):
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    w = max_w
    h = w / aspect
    if h > max_h:
        h = max_h
        w = h * aspect
    cx = x + (max_w - w) / 2
    slide.shapes.add_picture(img_path, Inches(cx), Inches(y), width=Inches(w), height=Inches(h))
    return cx, y, w, h


def build():
    prs = Presentation(TEMPLATE_PATH)
    slide = prs.slides[0]

    # Remove yellow template instruction boxes
    for sh in [s for s in slide.shapes if s.name == "TextBox 7"]:
        sh._element.getparent().remove(sh._element)

    # Update Title & Metadata
    for sh in slide.shapes:
        if sh.name == "Title 5":
            sh.left = Inches(3.16)
            sh.top = Inches(0.16)
            sh.width = Inches(23.50)
            sh.height = Inches(2.50)
            tf = sh.text_frame
            tf.word_wrap = True
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf.margin_left = Inches(0.0)
            tf.margin_top = Inches(0.04)
            tf.margin_bottom = Inches(0.04)
            tf.clear()
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            p.line_spacing = 1.12
            r = p.add_run()
            set_run(
                r,
                "Adaptive Memory and World-State Learning for\nContinual Household Agents in Dynamic Environments",
                size_pt=50, bold=True, color=C_NAVY, font_name=FONT_TITLE,
            )
        elif sh.name == "Text Placeholder 5":
            sh.left = Inches(3.16)
            sh.top = Inches(2.82)
            sh.width = Inches(32.20)
            sh.height = Inches(3.25)
            tf = sh.text_frame
            tf.word_wrap = True
            tf.clear()
            meta_lines = [
                ("Student Name (ID number): ", "Haoran Zheng (2359982)"),
                ("Major: ", "BEng Computer Science and Technology"),
                ("Supervisor: ", "Dr. Gordon Boateng"),
                ("Academy of AI and Advanced Technology", ""),
            ]
            for idx, (k, v) in enumerate(meta_lines):
                p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
                p.alignment = PP_ALIGN.LEFT
                p.line_spacing = 1.15
                p.space_after = Pt(4)
                r1 = p.add_run()
                set_run(r1, k, size_pt=32, bold=(idx < 3), color=C_NAVY if idx < 3 else C_TEAL)
                clear_highlight(r1)
                if v:
                    r2 = p.add_run()
                    set_run(r2, v, size_pt=32, bold=False, color=C_TEXT)
                    clear_highlight(r2)

    # ==========================================================================
    # LEFT COLUMN (x = 3.45, usable width = 15.25)
    # ==========================================================================
    LX = 3.45
    LW = 15.25

    # --- 1. ABSTRACT (box y = 7.01 .. 13.17, h = 6.16) ---
    # Guideline 1.1: Background -> limitation -> solution -> testbed & qualitative conclusion (NO raw numbers!)
    add_textbox(
        slide, LX, 7.16, LW, 4.30,
        [
            [
                ("Service robots must retrieve multiple household objects under partial observability, closed containers, and unannounced human routines. Conventional ", 25.5, False, False, C_TEXT),
                ("Scene Graph Memory (SGM)", 25.5, True, False, C_NAVY),
                (" models track items independently, while dense joint models over-couple unrelated items and exact graphical inference scales exponentially with query size. We propose ", 25.5, False, False, C_TEXT),
                ("Selective Routine Flow (SRF)", 25.5, True, False, C_TEAL),
                (", a self-contained causal memory that learns sparse routine gates without edge labels, samples coherent joint beliefs via discrete flow, and guides closed-loop search and path-aware active querying. Across sealed dynamic household benchmarks, exact probabilistic baselines, and ", 25.5, False, False, C_TEXT),
                ("VirtualHome 3D HOMER+", 25.5, True, False, C_NAVY),
                (" closed-cabinet simulations, SRF cuts physical travel, selectively collapses peer beliefs, and scales cleanly to larger queries.", 25.5, False, False, C_TEXT),
            ]
        ],
        line_spacing=1.13, space_after_pt=2, align=PP_ALIGN.JUSTIFY,
    )

    # 3 Qualitative Core Pillar Cards (zero numbers in Abstract!)
    pillars = [
        (C_MINT, C_TEAL, C_TEAL, "Selective Edge Gating", "Couples routines; spares indep."),
        (C_BLUE_BG, C_BLUE, C_BLUE, "Fast Scaling & Collapse", "Beats exact MRF; scales zero-shot"),
        (C_SAND, C_AMBER, C_AMBER, "VoI & 3D VirtualHome", "Path-aware asks; Unity 3D replay"),
    ]
    cw, gap = 4.90, 0.275
    for i, (bg, bd, tc, hdr, sub) in enumerate(pillars):
        kx = LX + i * (cw + gap)
        add_card(slide, kx, 11.64, cw, 1.36, bg, bd, line_pt=1.6)
        add_textbox(
            slide, kx + 0.08, 11.74, cw - 0.16, 1.18,
            [
                [(hdr, 24.5, True, False, tc)],
                [(sub, 23.5, False, False, C_TEXT)],
            ],
            line_spacing=1.06, space_after_pt=3, align=PP_ALIGN.CENTER,
        )

    # --- 2. INTRODUCTION (box y = 14.08 .. 23.33, h = 9.25) ---
    add_textbox(
        slide, LX, 14.18, LW, 4.45,
        [
            [
                ("Continual household robots observe only open surfaces and inspected cabinets while humans relocate coupled item groups across rooms without notice.", 25, False, False, C_TEXT),
            ],
            [
                ("\u2022  Independent Memory: ", 24.5, True, False, C_NAVY),
                ("Scene Graph Memory (SGM) [1] and Hidden Markov Model (HMM) filters predict each item alone, missing cross-object cues.", 24.5, False, False, C_TEXT),
            ],
            [
                ("\u2022  Dense Joint & Entropy Baselines: ", 24.5, True, False, C_AMBER),
                ("Vanilla Flow [2] leaks spurious edges; Exact Markov Random Fields (MRF) stall exponentially; marginal-entropy querying ignores travel cost.", 24.5, False, False, C_TEXT),
            ],
            [
                ("\u2022  Our Approach: ", 24.5, True, False, C_TEAL),
                ("Selective Routine Flow (SRF) couples true routines via sparse gating and pairs linear-scaling flow with Monte Carlo Joint Value-of-Information (MC Joint-VoI).", 24.5, False, False, C_TEXT),
            ],
        ],
        line_spacing=1.08, space_after_pt=5,
    )

    add_styled_table(
        slide, LX, 18.78, LW, 3.12,
        headers=["Paradigm", "Key Capability", "Limitation / Advantage"],
        rows=[
            ["SGM / HMM [1]", "Per-object site history", "Zero cross-object belief update"],
            ["Vanilla Flow / MRF [2]", "Joint state sampling", "Spurious edges / 4^Q slow-down"],
            ["Marginal-Entropy VoI", "Entropy-guided asking", "Ignores multi-object route cost"],
            ["SRF + MC VoI (Ours)", "Sparse gated flow + VoI", "Selective, fast-scaling & path-aware"],
        ],
        col_widths=[4.45, 4.55, 6.25],
        font_size=23.5,
        highlight_row_idxs=[3],
        bold_cells={(3, 0), (3, 1), (3, 2)},
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
    )

    add_card(slide, LX, 22.08, LW, 1.08, C_MINT, C_TEAL, accent_left_rgb=C_TEAL, line_pt=1.5)
    add_textbox(
        slide, LX + 0.26, 22.15, LW - 0.36, 0.94,
        [
            [
                ("Core Gap: ", 25, True, False, C_TEAL),
                ("Prior models either miss multi-object routines, over-couple independent items, stall on large queries, or ask questions blind to physical travel cost.", 25, False, False, C_NAVY),
            ]
        ],
        line_spacing=1.06, space_after_pt=0,
    )

    # --- 3. MOTIVATION & RESEARCH QUESTIONS (box y = 24.28 .. 35.62, h = 11.34) ---
    _, _, _, h1 = add_picture_fitted(slide, os.path.join(FIG_DIR, "fig1_motivation.png"), LX, 24.42, LW, 4.35)
    add_textbox(
        slide, LX, 24.42 + h1 + 0.05, LW, 0.44,
        [[("Figure 1: ", 24, True, False, C_NAVY), ("Comparison of independent, dense joint/MRF, and Selective Routine Flow memory.", 24, False, True, C_SLATE)]],
        line_spacing=1.04, space_after_pt=0, align=PP_ALIGN.CENTER,
    )

    add_textbox(
        slide, LX, 29.36, LW, 6.08,
        [
            [
                ("Research Objective: ", 26, True, False, C_NAVY),
                ("Build a self-contained selective routine memory and path-aware active planner that scales across query sizes, corridor geometries, and 3D homes.", 25.5, False, False, C_TEXT),
            ],
            [
                ("Q1 (Selective Gating & Scaling): ", 25, True, False, C_TEAL),
                ("Can a sparse-gated discrete flow beat ungated Exact MRF while scaling zero-shot to larger composite queries without retraining?", 25, False, False, C_TEXT),
            ],
            [
                ("Q2 (Selective Cross-Object Collapse): ", 25, True, False, C_TEAL),
                ("After a single physical visit under blind changepoints, does SRF sharpen coupled peers while leaving independent items uncorrupted?", 25, False, False, C_TEXT),
            ],
            [
                ("Q3 (Path-Aware VoI & 3D Transfer): ", 25, True, False, C_TEAL),
                ("Does calibrated MC Joint-VoI outperform marginal-entropy asking across corridor scales and transfer to 3D VirtualHome closed-cabinet search [3]?", 25, False, False, C_TEXT),
            ],
        ],
        line_spacing=1.15, space_after_pt=8,
    )

    # --- 4. RESEARCH METHODOLOGY (box y = 36.63 .. 47.81, h = 11.18) ---
    _, _, _, h2 = add_picture_fitted(slide, os.path.join(FIG_DIR, "fig2_architecture.png"), LX, 36.74, LW, 3.80)
    add_textbox(
        slide, LX, 36.74 + h2 + 0.04, LW, 0.42,
        [[("Figure 2: ", 24, True, False, C_NAVY), ("Four-module self-contained Selective Routine Flow (SRF) and MC Joint-VoI pipeline.", 24, False, True, C_SLATE)]],
        line_spacing=1.04, space_after_pt=0, align=PP_ALIGN.CENTER,
    )

    add_textbox(
        slide, LX, 41.02, LW, 3.50,
        [
            [
                ("1. Public Encoder: ", 24, True, False, C_NAVY),
                ("Fuses partial inspections and public topology via a causal Gated Recurrent Unit (GRU) with zero pretrained graph autoencoder.", 24, False, False, C_TEXT),
            ],
            [
                ("2. Selective Gate: ", 24, True, False, C_AMBER),
                ("Weights transition co-moves with a learnable decay hazard and sparse gate before two-hop transitive completion.", 24, False, False, C_TEXT),
            ],
            [
                ("3. Discrete Flow: ", 24, True, False, C_TEAL),
                ("Samples coherent joint placements via conditional masked discrete flow matching [2] with linear latency in query size.", 24, False, False, C_TEXT),
            ],
            [
                ("4. VoI Planner: ", 24, True, False, C_BLUE),
                ("Conditions particles online, picks sites via spatial lookahead, and asks humans via validation-calibrated MC Joint-VoI.", 24, False, False, C_TEXT),
            ],
        ],
        line_spacing=1.06, space_after_pt=4,
    )

    # Clean numbered equations with razor-aligned (1)/(2)/(3) + lowercase "where"
    add_card(slide, LX, 44.62, LW, 3.04, C_PALE, C_BORDER, accent_left_rgb=C_NAVY, line_pt=1.4)
    add_textbox(
        slide, LX + 0.24, 44.68, LW - 1.35, 1.55,
        [
            [("(u, R, g) = E\u03c6(H\u209c);", 24, True, True, C_NAVY)],
            [("X ~ p\u03b8(\u00b7 | u, g \u00b7 R, q);", 24, True, True, C_TEAL)],
            [("VoI(j) = E[C_no-ask(X) \u2212 C_ask(X, j)] \u2212 c_ask.", 24, True, True, C_BLUE)],
        ],
        line_spacing=1.12, space_after_pt=4,
    )
    add_textbox(
        slide, LX + LW - 1.15, 44.68, 0.95, 1.55,
        [
            [("(1)", 24, True, False, C_NAVY)],
            [("(2)", 24, True, False, C_TEAL)],
            [("(3)", 24, True, False, C_BLUE)],
        ],
        line_spacing=1.12, space_after_pt=4, align=PP_ALIGN.RIGHT,
    )
    add_textbox(
        slide, LX + 0.24, 46.28, LW - 0.34, 1.32,
        [
            [
                ("where ", 23.5, True, False, C_NAVY),
                ("u is unary belief, g \u00b7 R is effective gated potential, X is sampled placement, H\u209c is inspection history, q is query, and c_ask is question price.", 23.5, False, False, C_TEXT),
            ],
        ],
        line_spacing=1.08, space_after_pt=0,
    )

    # ==========================================================================
    # RIGHT COLUMN (x = 19.74, usable width = 15.25)
    # ==========================================================================
    RX = 19.74
    RW = 15.25

    # --- 5. PERFORMANCE VERIFICATION (box y = 7.01 .. 23.33, h = 16.32) ---
    add_textbox(
        slide, RX, 7.10, RW, 2.32,
        [
            [
                ("Virtual Environments: ", 24, True, False, C_NAVY),
                ("We test on self-contained Blind Benchmark 2 (unit-check vs. 4-room travel; Q=6 and zero-shot Q=12) and external VirtualHome HOMER+ [3] with native closed-cabinet occlusion and real 3D Unity replay.", 24, False, False, C_TEXT),
            ],
            [
                ("Modes & Regimes: ", 24, True, False, C_TEAL),
                ("Homes are Linked, Mixed (4 coupled + 2 indep.), or Independent under blind changepoints. We sweep question price, 0\u201340% non-response, and 5 corridor scales (0.5\u00d7\u20131.5\u00d7).", 24, False, False, C_TEXT),
            ],
        ],
        line_spacing=1.07, space_after_pt=4,
    )

    add_textbox(
        slide, RX, 9.52, RW, 0.36,
        [[("Table 1: Simulation Setup", 24, True, False, C_NAVY)]],
        line_spacing=1.0, space_after_pt=0, align=PP_ALIGN.CENTER,
    )
    add_styled_table(
        slide, RX, 9.90, RW, 3.08,
        headers=["Parameter / Setting", "Benchmark 2 (Blind Public)", "External HOMER+ (VirtualHome 3D)"],
        rows=[
            ["Sealed Test Splits", "3\u00d7192 homes (3,456 evals/split)", "3 homes, 30 held-out days (1,620 evals)"],
            ["State & Occlusion", "4 rooms, 24 sites; Q=6\u219212 (16.8M)", "23\u201331 sites; 27.9% closed-cabinet masked"],
            ["Model & Regimes", "48-d causal GRU, width 64; no VAE", "Width 96, 48-step; 5 scales (0.5\u20131.5\u00d7)"],
            ["Inference & 3D Sim", "1,024 draws; RTX 3090; 3 seeds", "VirtualHome v1.0.0 Unity (209 3D bboxes)"],
        ],
        col_widths=[3.65, 5.75, 5.85],
        font_size=23.5,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
    )

    _, _, _, h3 = add_picture_fitted(slide, os.path.join(FIG_DIR, "fig3_scaling_and_collapse.png"), RX, 13.10, RW, 4.90)
    add_textbox(
        slide, RX, 13.10 + h3 + 0.03, RW, 0.42,
        [[("Figure 3: ", 24, True, False, C_NAVY), ("RTX 3090 latency scaling Q=4\u219212 (a) and first-visit cross-object peer belief collapse (b).", 24, False, True, C_SLATE)]],
        line_spacing=1.03, space_after_pt=0, align=PP_ALIGN.CENTER,
    )

    # Secondary metrics FIRST, Core search & VoI performance LAST!
    add_textbox(
        slide, RX, 18.54, RW, 4.65,
        [
            [
                ("1. Secondary Metrics (Scaling, Edges & Belief Collapse): ", 24.5, True, False, C_NAVY),
                ("At Q=12 (16.8M states), SRF runs in ", 24, False, False, C_TEXT),
                ("88.7 ms", 24, True, False, C_TEAL),
                (" vs. 272.6 ms for Exact MRF (3.07\u00d7 faster) while holding 79.1% all-66-pair Area Under the Receiver Operating Characteristic (AUROC) vs. 64.8% Vanilla Flow. On 17,280 non-owner peers, one visit gives +0.132 nats/peer (+0.524 on blind miss; +0.195 on mixed C\u2192C, \u22120.011 on C\u2192I).", 24, False, False, C_TEXT),
            ],
            [
                ("2. Core Navigation & Calibrated VoI Performance: ", 24.5, True, False, C_TEAL),
                ("Without asking, SRF saves ", 24, False, False, C_TEXT),
                ("6.13 eq-m", 24, True, False, C_TEAL),
                (" over exact-marginal SRF-Shuffled (+5.41 to +6.45 eq-m across 5 scales). Calibrated VoI saves +3.78 eq-m at c=2, cuts c=8 and 40%-refusal loss by +1.80 / +1.67 eq-m, and confirms breakeven at c=6 (realized saving 5.79 eq-m).", 24, False, False, C_TEXT),
            ],
        ],
        line_spacing=1.09, space_after_pt=6,
    )

    # --- 6. COMPARISON & EVALUATION (box y = 24.26 .. 35.61, h = 11.35) ---
    _, _, _, h4 = add_picture_fitted(slide, os.path.join(FIG_DIR, "fig4_vh3d_and_voi.png"), RX, 24.36, RW, 4.30)
    add_textbox(
        slide, RX, 24.36 + h4 + 0.03, RW, 0.42,
        [[("Figure 4: ", 24, True, False, C_NAVY), ("VirtualHome v1.0.0 3D split-screen replay (a) and MC Joint-VoI vs. entropy across 5 scales (b).", 24, False, True, C_SLATE)]],
        line_spacing=1.03, space_after_pt=0, align=PP_ALIGN.CENTER,
    )

    add_textbox(slide, RX, 29.10, 7.52, 0.36, [[("Table 2: Experiment Result", 24, True, False, C_NAVY)]], line_spacing=1.0, space_after_pt=0, align=PP_ALIGN.CENTER)
    add_textbox(slide, RX + 7.73, 29.10, 7.52, 0.36, [[("Table 3: Simulation Result", 24, True, False, C_NAVY)]], line_spacing=1.0, space_after_pt=0, align=PP_ALIGN.CENTER)

    # Table 2: B2 Blind Q=6 & Zero-Shot Q=12 (192 sealed homes, Part A)
    add_styled_table(
        slide, RX, 29.48, 7.52, 2.86,
        headers=["Method", "Q6\u2193", "Q6AU\u2191", "Q12\u2193", "Q12AU\u2191"],
        rows=[
            ["Blind Bayes", "83.94", "50.0%", "103.89", "50.0%"],
            ["Chow-Liu", "82.43", "59.2%", "105.65", "58.1%"],
            ["SRF-Shuffled", "84.13", "50.6%", "105.07", "50.3%"],
            ["Vanilla Flow", "78.44", "64.5%", "103.64", "64.8%"],
            ["Exact MRF", "78.25", "69.5%", "\u2014", "\u2014"],
            ["SRF (Ours)", "77.40", "79.2%", "103.04", "79.1%"],
        ],
        col_widths=[2.26, 1.24, 1.34, 1.34, 1.34],
        font_size=23.5,
        highlight_row_idxs=[5],
        bold_cells={(5, 1), (5, 2), (5, 3), (5, 4)},
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
    )

    # Table 3: External HOMER+ Native Closed-Cabinet (1,620 paired evals, 30 days)
    add_styled_table(
        slide, RX + 7.73, 29.48, 7.52, 2.86,
        headers=["Method", "NoAsk\u2193", "c=6\u2193", "Ask%", "\u0394@25%\u2191"],
        rows=[
            ["ECROM-HMM", "28.34", "28.64", "6.5%", "+0.37m"],
            ["SLaTe-PRO", "28.19", "28.19", "0.4%", "+0.34m"],
            ["Chow-Liu", "28.16", "28.08", "1.7%", "+0.09m"],
            ["Vanilla Flow", "28.09", "27.98", "1.4%", "+0.04m"],
            ["SRF-Shuffled", "28.18", "27.99", "1.3%", "+0.04m"],
            ["SRF (Ours)", "28.19", "28.01", "1.3%", "0.00m"],
        ],
        col_widths=[2.32, 1.26, 1.22, 1.18, 1.54],
        font_size=23.5,
        highlight_row_idxs=[5],
        bold_cells={(3, 1), (3, 2), (5, 4)},
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
    )

    # Evaluation Summary: Secondary metrics first, core performance last
    add_textbox(
        slide, RX, 32.86, RW, 2.64,
        [
            [
                ("Evaluation Summary: ", 24.5, True, False, C_NAVY),
                ("On secondary metrics, SRF reaches 79.2% / 79.1% AUROC at Q=6 / Q=12 (Exact MRF w/ gate: 76.4%), cuts HOMER+ Joint Negative Log-Likelihood (NLL) by 0.150 vs. SRF-Shuffled, and matches SRF w/ AR (77.31 / 102.91). On core search, SRF beats ungated Exact MRF (Holm p=0.042), saves +0.51 eq-m on HOMER+ at c=2, avoids ECROM-HMM\u2019s +0.30 eq-m over-asking loss at c=6, wins 20/20 scale\u00d7rate cells vs. SLaTe-PRO, and saves 17.50 m in 3D Unity replay.", 23.8, False, False, C_TEXT),
            ]
        ],
        line_spacing=1.07, space_after_pt=0,
    )

    # --- 7. CONCLUSION & PLAN FOR S2 (box y = 36.63 .. 42.98, h = 6.35) ---
    add_textbox(
        slide, RX, 36.70, 6.45, 2.95,
        [
            [("Conclusion & Remaining Work", 25, True, False, C_NAVY)],
            [
                ("SRF delivers selective coupling, 3.07\u00d7 Q=12 scaling, calibrated MC Joint-VoI, and verified VirtualHome 3D replay. Final Semester 2 (S2) work targets edge speedups and paper/thesis writing.", 23.8, False, False, C_TEXT),
            ],
        ],
        line_spacing=1.06, space_after_pt=3,
    )

    add_card(slide, RX, 39.82, 6.45, 3.02, C_SAND, C_AMBER, accent_left_rgb=C_AMBER, line_pt=1.5)
    add_textbox(
        slide, RX + 0.24, 39.88, 6.12, 2.90,
        [
            [("Risks, Ethics & Boundaries", 24.5, True, False, C_AMBER)],
            [("\u2022 Privacy: ", 23.5, True, False, C_NAVY), ("Routine logs stay local on-device.", 23.5, False, False, C_TEXT)],
            [("\u2022 VoI Limit: ", 23.5, True, False, C_NAVY), ("c=6 is breakeven; cal. stops loss.", 23.5, False, False, C_TEXT)],
            [("\u2022 Compute: ", 23.5, True, False, C_NAVY), ("88.7 ms at Q=12; edge pruning next.", 23.5, False, False, C_TEXT)],
        ],
        line_spacing=1.06, space_after_pt=2,
    )

    _, _, _, h5 = add_picture_fitted(slide, os.path.join(FIG_DIR, "fig5_s2_gantt.png"), 26.34, 36.76, 8.65, 5.45)
    add_textbox(
        slide, 26.34, 36.76 + h5 + 0.05, 8.65, 0.50,
        [[("Figure 5: ", 24, True, False, C_NAVY), ("Semester 2 (S2) milestone & completion plan.", 24, False, True, C_SLATE)]],
        line_spacing=1.04, space_after_pt=0, align=PP_ALIGN.CENTER,
    )

    # --- 8. REFERENCES (box y = 43.85 .. 47.81, h = 3.96) ---
    add_textbox(
        slide, RX, 44.02, RW, 3.60,
        [
            [
                ("[1] ", 25, True, False, C_NAVY),
                ("A. Kurenkov ", 25, False, False, C_TEXT),
                ("et al.", 25, False, True, C_TEXT),
                (", \"Modeling Dynamic Environments with Scene Graph Memory,\" in ", 25, False, False, C_TEXT),
                ("Proc. ICML", 25, False, True, C_TEXT),
                (", PMLR vol. 202, 2023.", 25, False, False, C_TEXT),
            ],
            [
                ("[2] ", 25, True, False, C_NAVY),
                ("I. Gat ", 25, False, False, C_TEXT),
                ("et al.", 25, False, True, C_TEXT),
                (", \"Discrete Flow Matching,\" in ", 25, False, False, C_TEXT),
                ("Adv. Neural Inf. Process. Syst.", 25, False, True, C_TEXT),
                (", vol. 37, 2024.", 25, False, False, C_TEXT),
            ],
            [
                ("[3] ", 25, True, False, C_NAVY),
                ("M. Patel, A. G. Prakash, and S. Chernova, \"Predicting Routine Object Usage for Proactive Robot Assistance,\" in ", 25, False, False, C_TEXT),
                ("Proc. CoRL", 25, False, True, C_TEXT),
                (", 2023.", 25, False, False, C_TEXT),
            ],
        ],
        line_spacing=1.18, space_after_pt=10,
    )

    prs.save(OUT_PPTX)
    print("SAVED V3 POSTER PPTX:", OUT_PPTX)


if __name__ == "__main__":
    build()
