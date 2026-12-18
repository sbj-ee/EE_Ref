#!/usr/bin/env python3
"""Generate the 9 Chapter 14 (NEC) figures in the EE-Book house style.

Figures:
  14.1.1  ch14_nec_hierarchy.png       NEC chapter hierarchy and modification rules
  14.2.3  ch14_conductor_sizing.png    Conductor-sizing flowchart (Art. 210/215/240/310)
  14.3.2  ch14_feeder_tap_rules.png    10-ft vs. 25-ft feeder tap rules (NEC 240.21(B))
  14.3.4  ch14_fault_oneline.png       Point-to-point fault one-line (Example 14.3.4)
  14.4.4  ch14_service_grounding.png   Service grounding & bonding (NEC Art. 250)
  14.5.4  ch14_motor_circuit.png       Motor branch-circuit one-line (NEC Art. 430)
  14.6.4  ch14_sds_grounding.png       Separately derived system grounding (Ex 14.6.4)
  14.7.5  ch14_dwelling_demand.png     Dwelling service demand stacked bar (Ex 14.7.5)
  14.8.1  ch14_transfer_timeline.png   Emergency & standby load-transfer timeline (Art. 700-702)

House style: ink #1b2733, DejaVu Sans (mathtext dejavusans), 300 dpi,
RGB on white, trimmed to drawing plus 0.15 in (45 px) margin.

Usage:  python3 scripts/generate_ch14_figures.py
"""
import os
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["mathtext.fontset"] = "dejavusans"
matplotlib.rcParams["font.family"] = "DejaVu Sans"
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon, FancyArrowPatch
import numpy as np
from PIL import Image, ImageChops

IMG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")

# House style palette
INK = "#1b2733"
MUTED = "#4a5a6a"
BLUE = "#1f5c99"
BLUE_BG = "#e8f1fa"
TEAL = "#1f7a5c"
TEAL_BG = "#e6f5ef"
AMBER = "#b86b00"
AMBER_BG = "#fef4e2"
RED = "#b33939"
RED_BG = "#fceaea"
PURPLE = "#5c4b8a"
PURPLE_BG = "#f0edf7"
SLATE_BG = "#f2f5f8"
SLATE_BD = "#8d9cab"
GND_GREEN = "#237a4b"

DPI, PAD = 300, 45
BG = (255, 255, 255)


def trim_png(path):
    """Trim to drawing plus PAD, flatten to RGB on white, 300 dpi."""
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        flat = Image.new("RGBA", im.size, BG + (255,))
        flat.alpha_composite(im)
        im = flat.convert("RGB")
    else:
        im = im.convert("RGB")
    W, H = im.size
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, BG)).getbbox()
    if bbox:
        x0, y0, x1, y1 = bbox
        im = im.crop((max(0, x0 - PAD), max(0, y0 - PAD), min(W, x1 + PAD), min(H, y1 + PAD)))
    im.save(path, dpi=(DPI, DPI))


def save_fig(fig, name):
    os.makedirs(IMG_DIR, exist_ok=True)
    path = os.path.join(IMG_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.05, facecolor="white", transparent=False)
    plt.close(fig)
    trim_png(path)
    print(f"  Saved {name}")


def box(ax, x, y, w, h, fc=SLATE_BG, ec=INK, lw=1.3, r=0.12, ls="-", zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def arrow(ax, p1, p2, color=INK, lw=1.4, style="-|>", rad=0.0, ls="-", zorder=3, ms=12):
    a = FancyArrowPatch(
        p1, p2,
        arrowstyle=style,
        mutation_scale=ms,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(a)
    return a


def draw_ground_symbol(ax, x, y, color=GND_GREEN, scale=1.0, lw=1.5):
    """Draw standard 3-bar earth ground symbol centered at (x, y) pointing down."""
    ax.plot([x, x], [y, y - 0.22 * scale], color=color, lw=lw, zorder=4)
    for i, w in enumerate([0.36, 0.24, 0.12]):
        yy = y - (0.22 + i * 0.11) * scale
        ax.plot([x - w * scale, x + w * scale], [yy, yy], color=color, lw=lw, zorder=4)


def draw_breaker_symbol(ax, x1, x2, y, color=INK, lw=1.6, label=None, label_y_offset=0.28):
    """Draw horizontal circuit breaker arc symbol between x1 and x2 at height y."""
    t = np.linspace(0, np.pi, 40)
    xm = (x1 + x2) / 2
    rx = (x2 - x1) / 2
    ry = rx * 0.65
    ax.plot(xm - rx * np.cos(t), y + ry * np.sin(t), color=color, lw=lw, zorder=4)
    ax.scatter([x1, x2], [y, y], s=18, color=color, zorder=5)
    if label:
        ax.text(xm, y + ry + label_y_offset, label, ha="center", va="bottom",
                fontsize=9.2, fontweight="bold", color=color)


def draw_xfmr_symbol(ax, xc, yc, r=0.45, color=INK, lw=1.6):
    """Draw two overlapping circles for one-line transformer symbol."""
    c1 = Circle((xc - r * 0.62, yc), r, facecolor="white", edgecolor=color, lw=lw, zorder=4)
    c2 = Circle((xc + r * 0.62, yc), r, facecolor="white", edgecolor=color, lw=lw, zorder=4)
    ax.add_patch(c1)
    ax.add_patch(c2)


# ==============================================================================
# Figure 14.1.1: NEC Chapter Hierarchy and Modification Rules
# ==============================================================================
def fig_14_1_1():
    fig, ax = plt.subplots(figsize=(11.2, 6.4))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    ax.text(5.6, 6.14, "NEC Chapter Hierarchy and Modification Rules (NFPA 70, 2023)",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color=INK)

    # Tier 1 container: Chapters 1-4 (Apply Generally)
    box(ax, 0.22, 3.98, 7.95, 1.78, fc=BLUE_BG, ec=BLUE, lw=1.5, r=0.14)
    ax.text(4.195, 5.54, "Chapters 1–4: General Requirements (Apply Generally — NEC 90.3)",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color=BLUE)

    ch14 = [
        ("Chapter 1", "General\nDefinitions, rules\n(Art. 90–110)"),
        ("Chapter 2", "Wiring & Protection\nServices, feeders,\nOCPD, grounding"),
        ("Chapter 3", "Wiring Methods\nConductors, raceways,\nboxes (Art. 300–399)"),
        ("Chapter 4", "General Equipment\nMotors, transformers,\npanels (Art. 400–495)"),
    ]
    for i, (t, d) in enumerate(ch14):
        bx = 0.40 + i * 1.92
        box(ax, bx, 4.14, 1.80, 1.18, fc="white", ec=BLUE, lw=1.1, r=0.08)
        ax.text(bx + 0.90, 5.10, t, ha="center", va="center", fontsize=9.4, fontweight="bold", color=INK)
        ax.text(bx + 0.90, 4.56, d, ha="center", va="center", fontsize=7.8, color=MUTED, linespacing=1.24)

    # Tier 2 container: Chapters 5-7 (Supplement or Modify)
    box(ax, 0.22, 1.58, 7.95, 1.82, fc=AMBER_BG, ec=AMBER, lw=1.5, r=0.14)
    ax.text(4.195, 3.18, "Chapters 5–7: Supplement or Modify Chapters 1–4 (Take Precedence)",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color=AMBER)

    ch57 = [
        ("Chapter 5", "Special Occupancies\nHazardous (Art. 500–506),\nHealthcare (Art. 517),\nAssembly occupancies"),
        ("Chapter 6", "Special Equipment\nFire pumps (Art. 695),\nEVs (625), PV (690),\nElevators (Art. 620)"),
        ("Chapter 7", "Special Conditions\nEmergency (Art. 700),\nLegally Req. (701), Opt. (702),\nFire Alarm (Art. 760)"),
    ]
    for i, (t, d) in enumerate(ch57):
        bx = 0.40 + i * 2.57
        box(ax, bx, 1.74, 2.44, 1.24, fc="white", ec=AMBER, lw=1.1, r=0.08)
        ax.text(bx + 1.22, 2.78, t, ha="center", va="center", fontsize=9.4, fontweight="bold", color=INK)
        ax.text(bx + 1.22, 2.22, d, ha="center", va="center", fontsize=7.6, color=MUTED, linespacing=1.24)

    # Arrows from Ch 5-7 up to Ch 1-4
    for xarr in [1.62, 4.195, 6.76]:
        arrow(ax, (xarr, 3.40), (xarr, 3.98), color=AMBER, lw=1.8, ms=13)
    ax.text(4.195, 3.69, "supplement / modify", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color=AMBER,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none"))

    # Dashed divider before Chapter 8
    ax.plot([8.45, 8.45], [1.58, 5.76], color=SLATE_BD, lw=1.3, ls="--")

    # Chapter 8: Independent
    box(ax, 8.70, 1.58, 2.28, 4.18, fc=PURPLE_BG, ec=PURPLE, lw=1.5, r=0.14)
    ax.text(9.84, 5.42, "Chapter 8", ha="center", va="center", fontsize=11.0, fontweight="bold", color=PURPLE)
    ax.text(9.84, 5.00, "Communications\nSystems", ha="center", va="center", fontsize=9.5, fontweight="bold", color=INK)
    ax.text(9.84, 4.30, "Art. 800–840:\nTelecom, radio/TV,\nCATV, broadband",
            ha="center", va="center", fontsize=8.2, color=MUTED, linespacing=1.28)
    box(ax, 8.88, 1.84, 1.92, 1.72, fc="white", ec=PURPLE, lw=1.1, ls="--", r=0.08)
    ax.text(9.84, 2.70, "INDEPENDENT\n\nNot subject to\nChapters 1–7\nunless specifically\nreferenced\n(NEC 90.3)",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=PURPLE, linespacing=1.24)

    # Bottom bar: Chapter 9 & Informative Annexes
    box(ax, 0.22, 0.22, 6.75, 1.04, fc=TEAL_BG, ec=TEAL, lw=1.4, r=0.12)
    ax.text(3.595, 0.98, "Chapter 9: Mandatory Reference Tables", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color=TEAL)
    ax.text(3.595, 0.54, "Conduit fill (Tables 1, 4, 5), DC conductor properties (Table 8),\nand AC resistance/reactance R & X (Table 9)",
            ha="center", va="center", fontsize=8.2, color=INK, linespacing=1.25)

    box(ax, 7.20, 0.22, 3.78, 1.04, fc=SLATE_BG, ec=SLATE_BD, lw=1.3, ls="--", r=0.12)
    ax.text(9.09, 0.98, "Informative Annexes A–J", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color=MUTED)
    ax.text(9.09, 0.54, "Non-mandatory: conduit fill examples\n(Annex C), load calculations (Annex D)",
            ha="center", va="center", fontsize=8.1, color=MUTED, linespacing=1.25)

    save_fig(fig, "ch14_nec_hierarchy.png")


# ==============================================================================
# Figure 14.2.3: Conductor-Sizing Flowchart
# ==============================================================================
def fig_14_2_3():
    fig, ax = plt.subplots(figsize=(10.4, 8.7))
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 8.7)
    ax.axis("off")

    cx = 4.75  # center of main column (leaves room on right for NO feedback loop)
    ax.text(5.2, 8.44, "NEC Conductor-Sizing Procedure (Articles 210, 215, 240, and 310)",
            ha="center", va="center", fontsize=13.0, fontweight="bold", color=INK)

    # Step 1
    box(ax, cx - 3.35, 7.26, 6.70, 0.86, fc=BLUE_BG, ec=BLUE, lw=1.4, r=0.12)
    ax.text(cx, 7.86, "1. Calculate Minimum Required Ampacity (210.19 / 215.2)",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color=BLUE)
    ax.text(cx, 7.50, r"$I_{\mathrm{req}} = 1.25\,I_{\mathrm{continuous}} + 1.00\,I_{\mathrm{non\text{-}continuous}}$  (continuous $\geq 3\ \mathrm{h}$)",
            ha="center", va="center", fontsize=9.1, color=INK)

    arrow(ax, (cx, 7.26), (cx, 6.86), color=INK)

    # Step 2
    box(ax, cx - 3.35, 6.00, 6.70, 0.86, fc=SLATE_BG, ec=INK, lw=1.3, r=0.12)
    ax.text(cx, 6.60, "2. Select Trial Conductor Size & Base Ampacities (Table 310.16)",
            ha="center", va="center", fontsize=9.4, fontweight="bold", color=INK)
    ax.text(cx, 6.24, r"Read base $I_{90^\circ\mathrm{C}}$ (for derating, e.g., THWN-2) and $I_{75^\circ\mathrm{C}}$ (termination rating)",
            ha="center", va="center", fontsize=8.7, color=MUTED)

    # Split arrows to 3A and 3B
    arrow(ax, (cx - 1.5, 6.00), (2.35, 5.48), color=INK)
    arrow(ax, (cx + 1.5, 6.00), (7.15, 5.48), color=INK)

    # Step 3A: Derating
    box(ax, 0.28, 4.18, 4.14, 1.30, fc=AMBER_BG, ec=AMBER, lw=1.4, r=0.12)
    ax.text(2.35, 5.23, "3A. Apply Derating to 90°C Column", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color=AMBER)
    ax.text(2.35, 4.68,
            r"• Ambient temp. $F_T$: Table 310.15(B)(1)(1)" + "\n"
            r"• Conductor count $F_N$: Table 310.15(C)(1)" + "\n"
            r"$I_{\mathrm{adj}} = I_{90^\circ\mathrm{C}} \times F_T \times F_N$",
            ha="center", va="center", fontsize=8.5, color=INK, linespacing=1.35)

    # Step 3B: Termination Cap
    box(ax, 4.78, 4.18, 4.24, 1.30, fc=TEAL_BG, ec=TEAL, lw=1.4, r=0.12)
    ax.text(6.90, 5.23, "3B. Enforce Termination Limit (110.14(C))", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color=TEAL)
    ax.text(6.90, 4.68,
            "• Circuits ≤ 100 A: 60°C (or 75°C if listed)\n"
            "• Circuits > 100 A: 75°C standard lugs\n"
            r"$I_{\mathrm{term}} = I_{75^\circ\mathrm{C}}$ (cannot exceed terminal rating)",
            ha="center", va="center", fontsize=8.4, color=INK, linespacing=1.35)

    # Converge to Step 4
    arrow(ax, (2.35, 4.18), (cx - 0.9, 3.65), color=INK)
    arrow(ax, (6.90, 4.18), (cx + 0.9, 3.65), color=INK)

    # Step 4: Usable ampacity check
    box(ax, cx - 3.05, 2.75, 6.10, 0.90, fc=BLUE_BG, ec=BLUE, lw=1.5, r=0.12)
    ax.text(cx, 3.41, r"4. Usable Ampacity:  $I_{\mathrm{use}} = \min(I_{\mathrm{adj}},\; I_{\mathrm{term}})$",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color=BLUE)
    ax.text(cx, 3.01, r"Does $I_{\mathrm{use}} \geq I_{\mathrm{req}}$  (and $\geq$ OCPD or next-size-up rule 240.4(B))?",
            ha="center", va="center", fontsize=8.9, color=INK)

    # Feedback loop for NO -> increase size (cleanly right of 3B!)
    rx = 9.72
    ax.plot([cx + 3.05, rx, rx, cx + 3.35], [3.20, 3.20, 6.43, 6.43], color=RED, lw=1.5, ls="--")
    arrow(ax, (rx - 0.3, 6.43), (cx + 3.35, 6.43), color=RED, lw=1.5)
    ax.text(8.75, 3.36, "NO", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=RED)
    ax.text(rx, 4.82, "Increase\nAWG / kcmil", ha="center", va="center", fontsize=8.2,
            fontweight="bold", color=RED,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=RED, lw=1.0))

    # YES downward to Step 5
    arrow(ax, (cx, 2.75), (cx, 2.30), color=TEAL, lw=1.6)
    ax.text(cx + 0.25, 2.52, "YES", ha="left", va="center", fontsize=9.0, fontweight="bold", color=TEAL)

    # Step 5: OCPD & 240.4(D)
    box(ax, 0.35, 1.26, 8.80, 1.04, fc=RED_BG, ec=RED, lw=1.4, r=0.12)
    ax.text(cx, 2.06, "5. Select Overcurrent Device (240.6(A)) & Check Small-Conductor Rule (240.4(D))",
            ha="center", va="center", fontsize=9.3, fontweight="bold", color=RED)
    ax.text(cx, 1.60,
            "Unless specifically permitted (e.g., motors Art. 430), maximum OCPD for copper is capped at:\n"
            "14 AWG → 15 A max   |   12 AWG → 20 A max   |   10 AWG → 30 A max   (even if derated 90°C ampacity is higher)",
            ha="center", va="center", fontsize=8.2, color=INK, linespacing=1.34)

    arrow(ax, (cx, 1.26), (cx, 0.90), color=INK)

    # Step 6: Final checks
    box(ax, 0.35, 0.14, 8.80, 0.76, fc=SLATE_BG, ec=INK, lw=1.3, r=0.12)
    ax.text(cx, 0.66, "6. Final Design Verification", ha="center", va="center",
            fontsize=9.4, fontweight="bold", color=INK)
    ax.text(cx, 0.34, "Voltage drop ≤ 3% branch / ≤ 5% total (210.19 / 215.2 Info. Notes)  •  Conduit fill ≤ 40% for >2 wires (Ch. 9 Table 1)",
            ha="center", va="center", fontsize=8.2, color=MUTED)

    save_fig(fig, "ch14_conductor_sizing.png")


# ==============================================================================
# Figure 14.3.2: 10-Foot vs. 25-Foot Feeder Tap Rules Side by Side
# ==============================================================================
def fig_14_3_2():
    fig, ax = plt.subplots(figsize=(11.2, 5.8))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    ax.text(5.6, 5.54, "NEC 240.21(B) Feeder Tap Rules: 10-Foot vs. 25-Foot Comparison",
            ha="center", va="center", fontsize=13.2, fontweight="bold", color=INK)

    panels = [
        dict(
            x0=0.22, title="10-Foot Tap Rule — NEC 240.21(B)(1)",
            color=BLUE, bg=BLUE_BG,
            length="≤ 10 ft max",
            ampacity="≥ 10% of upstream OCPD (and ≥ load)",
            bullets=[
                "• Length: ≤ 10 ft from tap point to termination",
                "• Ampacity: ≥ 10% of upstream OCPD rating (field-installed)",
                "• Protection: Enclosed in raceway from tap to OCPD",
                "• Termination: Single OCPD or panelboard/switchboard",
                "  rated ≥ tap ampacity (cannot extend beyond enclosure)",
            ],
            example="Example: 400 A feeder → ≥ 40 A tap (8 AWG Cu)\nup to 10 ft in raceway to single OCPD",
        ),
        dict(
            x0=5.78, title="25-Foot Tap Rule — NEC 240.21(B)(2)",
            color=TEAL, bg=TEAL_BG,
            length="≤ 25 ft max",
            ampacity="≥ 1/3 (33.3%) of upstream OCPD",
            bullets=[
                "• Length: ≤ 25 ft from tap point to termination",
                "• Ampacity: ≥ 1/3 of upstream OCPD rating",
                "• Protection: Protected from physical damage in raceway",
                "• Termination: Single circuit breaker or set of fuses",
                "  that limits load to tap conductor ampacity",
            ],
            example="Example 14.3.2: 400 A feeder → 20 ft tap →\n1/0 AWG Cu (150 A ≥ 133.3 A) → 100 A main",
        ),
    ]

    for p in panels:
        x0 = p["x0"]
        w = 5.20
        col = p["color"]
        box(ax, x0, 0.20, w, 5.05, fc="white", ec=col, lw=1.5, r=0.14)
        # Header band
        box(ax, x0, 4.75, w, 0.50, fc=p["bg"], ec=col, lw=1.4, r=0.10)
        ax.text(x0 + w / 2, 5.00, p["title"], ha="center", va="center",
                fontsize=10.0, fontweight="bold", color=col)

        # Mini schematic inside top half
        fy = 4.02
        ax.plot([x0 + 0.30, x0 + 0.85], [fy, fy], color=INK, lw=2.2)
        draw_breaker_symbol(ax, x0 + 0.85, x0 + 1.35, fy, color=INK, lw=1.7)
        ax.text(x0 + 1.10, fy + 0.24, "Feeder\nOCPD", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=INK)
        ax.plot([x0 + 1.35, x0 + 4.86], [fy, fy], color=INK, lw=2.4)
        ax.text(x0 + 3.70, fy + 0.14, "Main Feeder (larger ampacity)", ha="center", va="bottom", fontsize=7.8, color=MUTED)

        # Tap point dot
        tx = x0 + 2.18
        ax.scatter([tx], [fy], s=42, color=col, zorder=6)
        ax.text(tx - 0.12, fy - 0.14, "Tap Point\n(no OCPD)", ha="right", va="top", fontsize=7.5, color=col, fontweight="bold")

        # Tap conductor down and right into single OCPD
        ty = 3.16
        ax.plot([tx, tx, tx + 1.32], [fy, ty, ty], color=col, lw=2.0)
        box(ax, tx + 0.12, ty - 0.12, 1.08, 0.24, fc=p["bg"], ec=col, lw=0.9, ls="--", r=0.05, zorder=1)
        ax.text(tx + 0.66, ty + 0.20, p["length"], ha="center", va="bottom",
                fontsize=8.6, fontweight="bold", color=col)
        ax.text(tx + 0.66, ty - 0.20, "Raceway", ha="center", va="top", fontsize=7.5, color=MUTED)

        # Single OCPD box
        box(ax, tx + 1.32, ty - 0.34, 1.38, 0.68, fc=SLATE_BG, ec=INK, lw=1.2, r=0.07)
        draw_breaker_symbol(ax, tx + 1.48, tx + 1.92, ty + 0.02, color=INK, lw=1.5)
        ax.text(tx + 2.33, ty + 0.02, "Single\nOCPD", ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK)

        # Ampacity callout pill
        box(ax, x0 + 0.22, 2.30, w - 0.44, 0.42, fc=p["bg"], ec=col, lw=1.0, r=0.08)
        ax.text(x0 + w / 2, 2.51, "Min. Tap Ampacity: " + p["ampacity"],
                ha="center", va="center", fontsize=7.7, fontweight="bold", color=INK)

        # Requirements bullet list
        ax.text(x0 + 0.24, 2.16, "\n".join(p["bullets"]),
                ha="left", va="top", fontsize=7.9, color=INK, linespacing=1.34)

        # Bottom example strip (2 lines, plenty of margin)
        box(ax, x0 + 0.20, 0.32, w - 0.40, 0.54, fc=SLATE_BG, ec=SLATE_BD, lw=0.9, r=0.07)
        ax.text(x0 + w / 2, 0.59, p["example"], ha="center", va="center",
                fontsize=7.6, fontweight="bold", color=MUTED, linespacing=1.28)

    save_fig(fig, "ch14_feeder_tap_rules.png")


# ==============================================================================
# Figure 14.3.4: Point-to-Point Short-Circuit One-Line (Example 14.3.4)
# ==============================================================================
def fig_14_3_4():
    fig, ax = plt.subplots(figsize=(10.6, 4.9))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 4.9)
    ax.axis("off")

    ax.text(5.3, 4.64, "Point-to-Point Short-Circuit Current Calculation (Example 14.3.4)",
            ha="center", va="center", fontsize=13.0, fontweight="bold", color=INK)

    ym = 2.90

    # 1. Infinite Primary Bus
    ax.plot([0.55, 0.55], [ym - 0.65, ym + 0.65], color=INK, lw=3.2)
    ax.text(0.55, ym + 0.80, "Utility\nPrimary Bus", ha="center", va="bottom",
            fontsize=9.2, fontweight="bold", color=INK)
    ax.text(0.55, ym - 0.80, "Infinite Bus\n(Z = 0)", ha="center", va="top",
            fontsize=8.3, color=MUTED)

    ax.plot([0.55, 1.80], [ym, ym], color=INK, lw=2.0)

    # 2. Transformer
    draw_xfmr_symbol(ax, 2.45, ym, r=0.42, color=BLUE, lw=1.8)
    ax.text(2.45, ym + 0.62, "500 kVA Transformer", ha="center", va="bottom",
            fontsize=9.5, fontweight="bold", color=BLUE)
    ax.text(2.45, ym - 0.60, "480Y/277 V, 3Φ\nZ = 5.75% (0.0575 pu)\n" + r"$I_{\mathrm{FLA}} = 601.4\ \mathrm{A}$",
            ha="center", va="top", fontsize=8.4, color=INK, linespacing=1.28)

    ax.plot([3.12, 4.35], [ym, ym], color=INK, lw=2.0)

    # Fault Point 1 marker
    ax.scatter([4.05], [ym], s=48, color=RED, zorder=6)
    arrow(ax, (4.05, ym - 0.08), (4.05, 1.48), color=RED, lw=1.5, ls="--")
    box(ax, 2.75, 0.24, 2.65, 1.22, fc=RED_BG, ec=RED, lw=1.3, r=0.10)
    ax.text(4.075, 1.26, "Fault Point 1 (Xfmr Sec.)", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=RED)
    ax.text(4.075, 0.72, r"$I_{\mathrm{sc(xfmr)}} = \frac{I_{\mathrm{FLA}}}{Z_{\mathrm{pu}}} = \frac{601.4}{0.0575}$" + "\n" + r"$= \mathbf{10{,}459\ A}$",
            ha="center", va="center", fontsize=8.7, color=INK, linespacing=1.32)

    # 3. Conductor Impedance Segment
    box(ax, 4.35, ym - 0.34, 2.85, 0.68, fc=AMBER_BG, ec=AMBER, lw=1.4, r=0.08)
    ax.text(5.775, ym + 0.12, "500 kcmil Cu, L = 30 ft", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color=AMBER)
    ax.text(5.775, ym - 0.14, "C = 26,706   |   f = 0.04239", ha="center", va="center",
            fontsize=8.4, color=INK)

    ax.text(5.775, ym + 0.56, r"$f = \frac{1.732 \times 30 \times 10{,}459}{26{,}706 \times 480} = 0.04239$",
            ha="center", va="bottom", fontsize=8.8, color=MUTED)

    ax.plot([7.20, 8.35], [ym, ym], color=INK, lw=2.0)

    # 4. MDP Bus
    ax.plot([8.35, 8.35], [ym - 0.72, ym + 0.72], color=INK, lw=3.6)
    ax.text(8.35, ym + 0.84, "Main Distribution\nPanel (MDP)", ha="center", va="bottom",
            fontsize=9.3, fontweight="bold", color=INK)

    for dy, lbl in [(0.38, "Feeder 1"), (0.0, "Feeder 2"), (-0.38, "Feeder 3")]:
        ax.plot([8.35, 8.75], [ym + dy, ym + dy], color=INK, lw=1.5)
        draw_breaker_symbol(ax, 8.75, 9.15, ym + dy, color=INK, lw=1.4)
        ax.plot([9.15, 9.65], [ym + dy, ym + dy], color=INK, lw=1.5)
        ax.text(9.75, ym + dy, lbl, ha="left", va="center", fontsize=8.0, color=MUTED)

    # Fault Point 2 marker
    ax.scatter([8.35], [ym - 0.72], s=48, color=RED, zorder=6)
    arrow(ax, (8.35, ym - 0.76), (8.35, 1.48), color=RED, lw=1.5, ls="--")
    box(ax, 6.20, 0.24, 4.15, 1.22, fc=TEAL_BG, ec=TEAL, lw=1.4, r=0.10)
    ax.text(8.275, 1.26, "Fault Point 2 (MDP) — NEC 110.9 Rating", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=TEAL)
    ax.text(8.275, 0.72,
            r"$I_{\mathrm{sc(MDP)}} = \frac{10{,}459}{1 + 0.04239} = \mathbf{10{,}034\ A}$" + "\n"
            "Specify ≥ 14 kAIC  (10 kAIC = 10,000 A fails)",
            ha="center", va="center", fontsize=8.6, color=INK, linespacing=1.35)

    save_fig(fig, "ch14_fault_oneline.png")


# ==============================================================================
# Figure 14.4.4: Service Grounding and Bonding Diagram (NEC Art. 250)
# ==============================================================================
def fig_14_4_4():
    fig, ax = plt.subplots(figsize=(11.2, 6.9))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 6.9)
    ax.axis("off")

    ax.text(5.6, 6.64, "Service Entrance Grounding and Bonding System (NEC Article 250)",
            ha="center", va="center", fontsize=13.2, fontweight="bold", color=INK)

    # Utility Service Entrance on left
    box(ax, 0.20, 4.20, 1.60, 1.65, fc=SLATE_BG, ec=SLATE_BD, lw=1.3, r=0.10)
    ax.text(1.00, 5.50, "Utility\nService", ha="center", va="center", fontsize=9.4, fontweight="bold", color=INK)
    ax.text(1.00, 4.72, "L1, L2, L3\n(Ungrounded)\n+ Neutral (N)", ha="center", va="center",
            fontsize=8.0, color=MUTED, linespacing=1.25)

    # Service Equipment Enclosure (wider for clean margins)
    box(ax, 2.38, 3.15, 4.08, 3.02, fc="#fafcfd", ec=INK, lw=1.8, r=0.12)
    ax.text(4.42, 5.93, "Service Disconnecting Means (Main Panel)", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=INK)

    # Incoming phase & neutral wires
    ax.plot([1.80, 3.00], [5.40, 5.40], color=INK, lw=2.2)
    ax.text(2.09, 5.52, "L1–L3", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=INK)
    draw_breaker_symbol(ax, 3.00, 3.55, 5.40, color=INK, lw=1.8)
    ax.text(3.28, 5.06, "Main\nOCPD", ha="center", va="top", fontsize=7.6, color=MUTED)
    ax.plot([3.55, 7.65], [5.40, 5.40], color=INK, lw=2.2)

    # Neutral conductor to Neutral Bus
    ax.plot([1.80, 3.35], [4.50, 4.50], color=BLUE, lw=2.0)
    ax.text(2.09, 4.61, "Neutral", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=BLUE)

    # Neutral Bus in Service Panel
    box(ax, 3.35, 4.26, 1.50, 0.46, fc=BLUE_BG, ec=BLUE, lw=1.4, r=0.05)
    ax.text(4.10, 4.49, "Neutral Bus", ha="center", va="center", fontsize=8.4, fontweight="bold", color=BLUE)

    # Ground Bar in Service Panel
    box(ax, 4.88, 3.34, 1.40, 0.46, fc=TEAL_BG, ec=GND_GREEN, lw=1.4, r=0.05)
    ax.text(5.58, 3.57, "Ground Bar", ha="center", va="center", fontsize=8.4, fontweight="bold", color=GND_GREEN)

    # Main Bonding Jumper (MBJ) between Neutral Bus and Ground Bar
    ax.plot([4.50, 4.50, 4.88], [4.26, 3.57, 3.57], color=RED, lw=2.6)
    ax.scatter([4.50, 4.88], [4.26, 3.57], s=32, color=RED, zorder=6)
    ax.text(4.60, 4.02, "MBJ (250.28)", ha="left", va="center", fontsize=7.7, fontweight="bold", color=RED)

    # Single-bond callout badge cleanly to the left of the GEC line!
    box(ax, 2.52, 3.32, 1.32, 0.56, fc=RED_BG, ec=RED, lw=1.0, r=0.06)
    ax.text(3.18, 3.60, "ONLY N–G bond\nin the system", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=RED)

    # Downstream Subpanel (shifted right to leave clean gap for EGC label)
    box(ax, 7.62, 3.15, 3.38, 3.02, fc="#fafcfd", ec=SLATE_BD, lw=1.6, r=0.12)
    ax.text(9.31, 5.93, "Downstream Subpanel", ha="center", va="center",
            fontsize=9.4, fontweight="bold", color=INK)
    ax.text(9.31, 5.40, "L1–L3 Bus", ha="center", va="center", fontsize=8.4, fontweight="bold", color=INK,
            bbox=dict(boxstyle="round,pad=0.2", facecolor=SLATE_BG, edgecolor=INK, lw=1.0))

    # Isolated Neutral to Subpanel
    ax.plot([4.85, 8.15], [4.50, 4.50], color=BLUE, lw=1.8)
    ax.text(7.04, 4.62, "Neutral", ha="center", va="bottom", fontsize=7.8, color=BLUE)
    box(ax, 8.15, 4.26, 2.32, 0.46, fc=BLUE_BG, ec=BLUE, lw=1.3, r=0.05)
    ax.text(9.31, 4.49, "Isolated Neutral Bar", ha="center", va="center", fontsize=8.3, fontweight="bold", color=BLUE)

    # EGC to Subpanel Ground Bar (centered cleanly in gap x = 6.46..7.62)
    ax.plot([6.28, 8.15], [3.57, 3.57], color=GND_GREEN, lw=1.8)
    ax.text(7.04, 3.69, "EGC\n(T. 250.122)", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=GND_GREEN)
    box(ax, 8.15, 3.34, 2.32, 0.46, fc=TEAL_BG, ec=GND_GREEN, lw=1.3, r=0.05)
    ax.text(9.31, 3.57, "Bonded Ground Bar", ha="center", va="center", fontsize=8.3, fontweight="bold", color=GND_GREEN)

    # Red X between Neutral and Ground in Subpanel
    ax.text(9.31, 4.02, "✕  NO N–G bond downstream (250.24(B))",
            ha="center", va="center", fontsize=7.4, fontweight="bold", color=RED)

    # GEC vertical line down from Neutral Bus at x = 4.10 (cleanly right of red badge!)
    ax.plot([4.10, 4.10, 2.10], [4.26, 2.38, 2.38], color=GND_GREEN, lw=2.3)
    ax.plot([4.10, 5.72], [2.38, 2.38], color=GND_GREEN, lw=2.3)
    ax.plot([5.72, 9.20], [2.38, 2.38], color=GND_GREEN, lw=2.3)
    ax.scatter([4.10, 5.72], [2.38, 2.38], s=32, color=GND_GREEN, zorder=6)

    ax.text(4.32, 2.74, "Grounding Electrode Conductor (GEC)\nSized per Table 250.66",
            ha="left", va="center", fontsize=8.4, fontweight="bold", color=GND_GREEN,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=GND_GREEN, lw=0.9))

    # Electrode 1: Metal Water Pipe
    ax.plot([2.10, 2.10], [2.38, 1.98], color=GND_GREEN, lw=2.1)
    box(ax, 0.22, 0.26, 3.76, 1.72, fc=BLUE_BG, ec=BLUE, lw=1.3, r=0.10)
    ax.text(2.10, 1.74, "Metal Underground Water Pipe", ha="center", va="center",
            fontsize=8.9, fontweight="bold", color=BLUE)
    ax.text(2.10, 1.04,
            "• NEC 250.52(A)(1), 250.68(C)(1)\n"
            "• Connect within 5 ft of building entrance\n"
            "• Jumper around water meter / insulating joints\n"
            "• Full Table 250.66 size; supplemental electrode req.",
            ha="center", va="center", fontsize=7.5, color=INK, linespacing=1.32)

    # Electrode 2: Concrete-Encased Electrode (Ufer)
    ax.plot([5.72, 5.72], [2.38, 1.98], color=GND_GREEN, lw=2.1)
    box(ax, 4.22, 0.26, 3.00, 1.72, fc=AMBER_BG, ec=AMBER, lw=1.3, r=0.10)
    ax.text(5.72, 1.74, "Concrete-Encased (Ufer)", ha="center", va="center",
            fontsize=8.9, fontweight="bold", color=AMBER)
    ax.text(5.72, 1.04,
            "• NEC 250.52(A)(3)\n"
            "• ≥ 20 ft of #4 rebar or #4 Cu\n"
            "  in concrete footing\n"
            "• 250.66(B) cap: #4 AWG Cu max",
            ha="center", va="center", fontsize=7.6, color=INK, linespacing=1.32)

    # Electrode 3: Ground Rod / Pipe / Plate
    ax.plot([9.20, 9.20], [2.38, 1.98], color=GND_GREEN, lw=2.1)
    box(ax, 7.46, 0.26, 3.52, 1.72, fc=TEAL_BG, ec=GND_GREEN, lw=1.3, r=0.10)
    ax.text(9.22, 1.74, "Ground Rod / Pipe / Plate", ha="center", va="center",
            fontsize=8.9, fontweight="bold", color=GND_GREEN)
    ax.text(9.22, 1.04,
            "• NEC 250.52(A)(5) — ≥ 8 ft driven rod\n"
            "• Second rod required unless R ≤ 25 Ω\n"
            "  (250.53(A)(2), spaced ≥ 6 ft)\n"
            "• 250.66(A) cap: #6 AWG Cu max",
            ha="center", va="center", fontsize=7.6, color=INK, linespacing=1.32)

    draw_ground_symbol(ax, 0.72, 2.38, color=GND_GREEN, scale=0.85)
    ax.plot([0.72, 2.10], [2.38, 2.38], color=GND_GREEN, lw=1.4, ls=":")

    save_fig(fig, "ch14_service_grounding.png")


# ==============================================================================
# Figure 14.5.4: Motor Branch-Circuit One-Line Diagram (NEC Art. 430)
# ==============================================================================
def fig_14_5_4():
    fig, ax = plt.subplots(figsize=(11.4, 5.4))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    ax.text(5.7, 5.12, "Motor Branch-Circuit One-Line Diagram (NEC Article 430)",
            ha="center", va="center", fontsize=13.2, fontweight="bold", color=INK)

    ym = 2.95
    # Feeder supply
    ax.plot([0.45, 1.35], [ym, ym], color=INK, lw=2.2)
    ax.text(0.45, ym + 0.18, "Feeder\nSupply", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=INK)
    ax.scatter([0.45], [ym], s=36, color=INK, zorder=5)

    # 1. Disconnect Switch
    ax.plot([1.35, 1.50], [ym, ym], color=INK, lw=2.0)
    ax.plot([1.50, 2.00], [ym, ym + 0.34], color=BLUE, lw=2.2)
    ax.scatter([1.50, 2.05], [ym, ym], s=24, color=BLUE, zorder=5)
    ax.plot([2.05, 2.80], [ym, ym], color=INK, lw=2.0)

    # 2. SCGF Protection (breaker)
    draw_breaker_symbol(ax, 2.80, 3.50, ym, color=RED, lw=2.0)
    ax.plot([3.50, 3.75], [ym, ym], color=INK, lw=2.2)

    # 3. Branch-Circuit Conductors (box cleanly breaks line!)
    box(ax, 3.75, ym - 0.18, 1.30, 0.36, fc=AMBER_BG, ec=AMBER, lw=1.2, r=0.06, zorder=3)
    ax.text(4.40, ym, "Conductors", ha="center", va="center", fontsize=7.8, fontweight="bold", color=AMBER, zorder=4)
    ax.plot([5.05, 5.35], [ym, ym], color=INK, lw=2.2)

    # 4. Motor Controller / Contactor
    box(ax, 5.35, ym - 0.36, 1.08, 0.72, fc=PURPLE_BG, ec=PURPLE, lw=1.5, r=0.08, zorder=3)
    ax.text(5.89, ym, "Controller\n(Contactor)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PURPLE, zorder=4)
    ax.plot([6.43, 7.12], [ym, ym], color=INK, lw=2.0)

    # 5. Overload Relay
    box(ax, 7.12, ym - 0.36, 1.06, 0.72, fc=TEAL_BG, ec=TEAL, lw=1.5, r=0.08, zorder=3)
    ax.text(7.65, ym, "Overload\nRelay", ha="center", va="center", fontsize=8.0, fontweight="bold", color=TEAL, zorder=4)
    ax.plot([8.18, 9.12], [ym, ym], color=INK, lw=2.0)

    # 6. 3-Phase Motor circle
    mc = Circle((9.74, ym), 0.60, facecolor=BLUE_BG, edgecolor=INK, lw=2.0, zorder=4)
    ax.add_patch(mc)
    ax.text(9.74, ym + 0.08, "M", ha="center", va="center", fontsize=17, fontweight="bold", color=INK, zorder=5)
    ax.text(9.74, ym - 0.28, "3Φ", ha="center", va="center", fontsize=9.0, fontweight="bold", color=BLUE, zorder=5)

    # TOP callouts
    top_cards = [
        (0.22, 3.82, 2.85, 0.92, BLUE, BLUE_BG, (1.76, ym + 0.22),
         "Disconnecting Means (Part IX)",
         "• 430.110(A): ≥ 115% Table FLC\n• Within sight of motor & controller"),
        (3.30, 3.82, 2.88, 0.92, AMBER, AMBER_BG, (4.40, ym + 0.19),
         "Branch Conductors (Part II)",
         "• 430.22: ≥ 125% Table 430.250 FLC\n• Sized from table FLC, not nameplate"),
        (6.42, 3.82, 3.00, 0.92, TEAL, TEAL_BG, (7.65, ym + 0.37),
         "Overload Protection (Part III)",
         "• 430.32: 115%–125% nameplate FLA\n• 125% if SF ≥ 1.15; 115% otherwise"),
    ]
    for (bx, by, bw, bh, ec, fc, target, title, body) in top_cards:
        box(ax, bx, by, bw, bh, fc=fc, ec=ec, lw=1.3, r=0.10)
        ax.text(bx + bw / 2, by + bh - 0.21, title, ha="center", va="center",
                fontsize=8.3, fontweight="bold", color=ec)
        ax.text(bx + bw / 2, by + 0.33, body, ha="center", va="center",
                fontsize=7.6, color=INK, linespacing=1.30)
        arrow(ax, (target[0], by), target, color=ec, lw=1.2, ms=9)

    # BOTTOM callouts
    bot_cards = [
        (0.22, 0.26, 4.30, 1.48, RED, RED_BG, (3.15, ym - 0.08),
         "Short-Circuit & Ground-Fault Protection (Part IV)",
         "• Table 430.52 (Design B, % of Table FLC):\n"
         "  Inverse-time CB ≤ 250%  |  Dual-element fuse ≤ 175%\n"
         "  Non-time-delay fuse ≤ 300% (430.52(C)(1) Ex. 1)\n"
         "• Oversized to ride through 6–8× FLC starting inrush"),
        (4.74, 0.52, 2.38, 1.22, PURPLE, PURPLE_BG, (5.89, ym - 0.37),
         "Motor Controller (Part VII)",
         "• Horsepower-rated for motor\n• Starts, stops, or VFD control\n• 430.83 rating rules"),
        (7.34, 0.26, 3.84, 1.48, BLUE, SLATE_BG, (9.74, ym - 0.60),
         "Motor Ratings: Table vs. Nameplate",
         "• Table 430.250 FLC → conductors,\n  SCGF device, and disconnect\n"
         "• Nameplate FLA → overload relay only\n• Ex 14.5.3: 10 AWG, 60 A CB, 24.4 A OL"),
    ]
    for (bx, by, bw, bh, ec, fc, target, title, body) in bot_cards:
        box(ax, bx, by, bw, bh, fc=fc, ec=ec, lw=1.3, r=0.10)
        ax.text(bx + bw / 2, by + bh - 0.22, title, ha="center", va="center",
                fontsize=8.3, fontweight="bold", color=ec)
        ax.text(bx + bw / 2, by + (bh - 0.34) / 2, body, ha="center", va="center",
                fontsize=7.5, color=INK, linespacing=1.30)
        arrow(ax, (target[0], by + bh), target, color=ec, lw=1.2, ms=9)

    save_fig(fig, "ch14_motor_circuit.png")


# ==============================================================================
# Figure 14.6.4: Separately Derived System Grounding Diagram (Example 14.6.4)
# ==============================================================================
def fig_14_6_4():
    fig, ax = plt.subplots(figsize=(11.2, 6.6))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    ax.text(5.6, 6.34, "Separately Derived System Grounding (NEC 250.30 — Example 14.6.4)",
            ha="center", va="center", fontsize=13.0, fontweight="bold", color=INK)

    # Transformer Enclosure
    box(ax, 0.25, 2.58, 5.05, 3.36, fc="#fafcfd", ec=INK, lw=1.8, r=0.12)
    ax.text(2.775, 5.70, "225 kVA Transformer (480 V Δ / 208Y/120 V Wye)", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color=INK)

    # Primary Delta symbol (raised cleanly above SBJ box!)
    px, py = 1.22, 4.78
    tri = Polygon([[px - 0.38, py - 0.32], [px + 0.38, py - 0.32], [px, py + 0.38]],
                  closed=True, facecolor=SLATE_BG, edgecolor=INK, lw=1.6, zorder=4)
    ax.add_patch(tri)
    ax.text(px, py - 0.06, "Δ", ha="center", va="center", fontsize=12.5, fontweight="bold", color=INK, zorder=5)
    ax.text(px, py - 0.48, "Primary 480 V, 3Φ\n(no neutral)", ha="center", va="top", fontsize=7.8, color=MUTED, linespacing=1.2)

    # Magnetic core lines
    ax.plot([2.25, 2.25], [4.18, 5.20], color=SLATE_BD, lw=1.6)
    ax.plot([2.38, 2.38], [4.18, 5.20], color=SLATE_BD, lw=1.6)

    # Secondary Wye symbol
    sx, sy = 3.40, 4.55
    ax.plot([sx, sx], [sy, sy + 0.50], color=BLUE, lw=1.8)
    ax.plot([sx, sx - 0.44], [sy, sy - 0.32], color=BLUE, lw=1.8)
    ax.plot([sx, sx + 0.44], [sy, sy - 0.32], color=BLUE, lw=1.8)
    ax.scatter([sx], [sy], s=42, color=BLUE, zorder=6)
    ax.text(sx + 0.14, sy + 0.08, "X0", ha="left", va="bottom", fontsize=9.4, fontweight="bold", color=BLUE)
    ax.text(4.42, 4.78, "X1, X2, X3\n208Y/120 V", ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK)

    # Secondary Ground Bus inside transformer compartment
    box(ax, 3.72, 2.78, 1.40, 0.44, fc=TEAL_BG, ec=GND_GREEN, lw=1.4, r=0.05)
    ax.text(4.42, 3.00, "Ground / Encl.", ha="center", va="center", fontsize=8.1, fontweight="bold", color=GND_GREEN)

    # System Bonding Jumper (SBJ) from X0 to Ground Bus
    ax.plot([sx, sx, 3.72], [sy, 3.00, 3.00], color=RED, lw=2.6)
    ax.scatter([3.72], [3.00], s=32, color=RED, zorder=6)
    box(ax, 0.60, 2.76, 2.30, 0.78, fc=RED_BG, ec=RED, lw=1.2, r=0.07)
    ax.text(1.75, 3.15, "System Bonding Jumper\nSBJ: 2/0 AWG Cu\nTable 250.102(C)(1)",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=RED, linespacing=1.26)
    arrow(ax, (2.90, 3.15), (3.38, 3.15), color=RED, lw=1.2, ms=9)

    # Secondary conductors across wide clean gap (x = 5.30..7.65)
    ax.plot([4.42, 7.90], [5.15, 5.15], color=INK, lw=2.4)
    ax.text(6.48, 5.28, "2 × 400 kcmil Cu/ph\n(800 kcmil equiv., 670 A)", ha="center", va="bottom",
            fontsize=7.9, fontweight="bold", color=INK)

    # Neutral conductor (isolated)
    ax.plot([sx, 5.05, 5.05, 8.15], [sy, sy, 4.18, 4.18], color=BLUE, lw=1.9)
    ax.text(6.48, 4.29, "Neutral (isolated)", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=BLUE)

    # SSBJ / EGC
    ax.plot([5.12, 8.15], [3.00, 3.00], color=GND_GREEN, lw=2.0)
    ax.text(6.48, 3.12, "SSBJ / EGC", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=GND_GREEN)

    # 600 A Secondary Main Panel
    box(ax, 7.65, 2.58, 3.30, 3.36, fc="#fafcfd", ec=SLATE_BD, lw=1.6, r=0.12)
    ax.text(9.30, 5.70, "600 A Secondary Main Panel", ha="center", va="center",
            fontsize=9.4, fontweight="bold", color=INK)
    draw_breaker_symbol(ax, 7.90, 8.45, 5.15, color=INK, lw=1.7)
    ax.text(9.55, 5.15, "600 A Main\n" + r"($I_{\mathrm{sec}} = 624.5\ \mathrm{A}$)", ha="center", va="center", fontsize=7.8, color=INK,
            bbox=dict(boxstyle="round,pad=0.18", facecolor=SLATE_BG, edgecolor=INK, lw=0.9))

    box(ax, 8.15, 3.95, 2.30, 0.46, fc=BLUE_BG, ec=BLUE, lw=1.3, r=0.05)
    ax.text(9.30, 4.18, "Isolated Neutral Bar", ha="center", va="center", fontsize=8.3, fontweight="bold", color=BLUE)

    box(ax, 8.15, 2.77, 2.30, 0.46, fc=TEAL_BG, ec=GND_GREEN, lw=1.3, r=0.05)
    ax.text(9.30, 3.00, "Bonded Ground Bar", ha="center", va="center", fontsize=8.3, fontweight="bold", color=GND_GREEN)

    ax.text(9.30, 3.59, "✕  NO second N–G bond\n(prevents parallel neutral paths)",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=RED, linespacing=1.25)

    # GEC down from Ground Bus to Grounding Electrode
    ax.plot([4.42, 4.42], [2.78, 1.88], color=GND_GREEN, lw=2.4)
    ax.text(4.62, 2.24, "GEC: 2/0 AWG Cu (250.30(A)(5) & Table 250.66)\nfor 800 kcmil equiv. (over 600–1,100 kcmil)",
            ha="left", va="center", fontsize=8.2, fontweight="bold", color=GND_GREEN)

    # Grounding Electrode Box at bottom
    box(ax, 0.75, 0.24, 9.70, 1.60, fc=TEAL_BG, ec=GND_GREEN, lw=1.4, r=0.12)
    ax.text(5.60, 1.56, "Grounding Electrode (Nearest Effectively Grounded Electrode — NEC 250.30(A)(4))",
            ha="center", va="center", fontsize=9.3, fontweight="bold", color=GND_GREEN)
    ax.text(5.60, 0.86,
            "1. Structural Building Steel or Metal Underground Water Pipe  →  Full Table 250.66 size: 2/0 AWG Cu\n"
            "2. Sole connection to Concrete-Encased Electrode (250.66(B))  →  Capped at 4 AWG Cu\n"
            "3. Sole connection to Ground Rod, Pipe, or Plate (250.66(A))  →  Capped at 6 AWG Cu",
            ha="center", va="center", fontsize=8.2, color=INK, linespacing=1.40)

    draw_ground_symbol(ax, 1.32, 1.04, color=GND_GREEN, scale=0.85)

    save_fig(fig, "ch14_sds_grounding.png")


# ==============================================================================
# Figure 14.7.5: Dwelling Service Demand Stacked Bar Chart (Example 14.7.5)
# ==============================================================================
def fig_14_7_5():
    fig, ax = plt.subplots(figsize=(9.8, 5.8))

    categories = [
        ("General Lighting, Small Appl. & Laundry\n(Table 220.45: 100% first 3 kVA + 35% rem.)", 11.700, 6.045, BLUE),
        ("Electric Range (Table 220.55 Col. C)", 12.000, 8.000, TEAL),
        ("Clothes Dryer (Table 220.54)", 5.500, 5.500, AMBER),
        ("Water Heater (100%, < 4 fixed appl.)", 4.500, 4.500, PURPLE),
        ("Electric Furnace — Heating Governs (220.60)", 10.000, 10.000, RED),
        ("Air Conditioner — Omitted (Noncoincident, 220.60)", 6.000, 0.000, "#9aa8b6"),
    ]

    x = np.array([0.0, 1.18])
    width = 0.54

    bot_conn = 0.0
    bot_dem = 0.0

    for label, conn, dem, color in categories:
        ax.bar(x[0], conn, width, bottom=bot_conn, color=color, edgecolor="white", linewidth=1.2, alpha=0.88, label=label)
        if conn >= 3.5:
            ax.text(x[0], bot_conn + conn / 2, f"{conn:.1f} kVA",
                    ha="center", va="center", fontsize=8.8, fontweight="bold", color="white")
        bot_conn += conn

        if dem > 0:
            ax.bar(x[1], dem, width, bottom=bot_dem, color=color, edgecolor="white", linewidth=1.2, alpha=0.95)
            txt = f"{dem:.3f} kVA" if abs(dem - 6.045) < 0.001 else f"{dem:.1f} kVA"
            ax.text(x[1], bot_dem + dem / 2, txt,
                    ha="center", va="center", fontsize=8.8, fontweight="bold", color="white")
            bot_dem += dem

    ax.text(x[0], bot_conn + 1.0, f"Total Connected\n{bot_conn:.1f} kVA (49,700 VA)",
            ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=INK)
    ax.text(x[1], bot_dem + 1.0, f"NEC Demand\n{bot_dem:.3f} kVA (34,045 VA)",
            ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=BLUE)

    # Clean reduction arrow aimed at top-left edge of demand bar (no text overlap!)
    ax.annotate(
        "", xy=(x[1] - 0.30, bot_dem + 0.2), xytext=(x[0] + 0.30, bot_conn - 1.2),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.6, connectionstyle="arc3,rad=-0.16"),
    )
    ax.text(0.60, 44.5, "−31.5%\nDemand Reduction", ha="center", va="center",
            fontsize=8.5, fontweight="bold", color=TEAL,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=TEAL_BG, edgecolor=TEAL, lw=1.0))

    callout = (
        "Service Sizing (Example 14.7.5)\n"
        "──────────────────────────\n"
        "• Dwelling area: 2,400 ft²\n"
        "• Total demand: 34,045 VA\n"
        "• Current (240 V, 1Φ): 141.9 A\n"
        "• Selected service: 200 A (230.79)\n"
        "• Conductors (310.12, 83% rule):\n"
        "  0.83 × 200 = 166 A → 2/0 AWG Cu\n"
        "  (175 A at 75°C)"
    )
    ax.text(1.72, 22.8, callout, ha="left", va="top", fontsize=8.5, color=INK,
            linespacing=1.42,
            bbox=dict(boxstyle="round,pad=0.55", facecolor=SLATE_BG, edgecolor=BLUE, lw=1.3))

    ax.set_xlim(-0.50, 3.28)
    ax.set_ylim(0, 57.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["Connected Load", "NEC Standard-Method\nDemand Load"],
                       fontsize=10.2, fontweight="bold", color=INK)
    ax.set_ylabel("Apparent Power (kVA)", fontsize=10.5, fontweight="bold", color=INK)
    ax.set_title("Dwelling Service Load Breakdown: Connected vs. NEC Demand (Example 14.7.5)",
                 fontsize=12.4, fontweight="bold", color=INK, pad=12)

    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color=SLATE_BD)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)

    ax.legend(loc="upper right", bbox_to_anchor=(0.995, 0.99), frameon=True,
              facecolor="white", edgecolor=SLATE_BD, fontsize=7.9, title="Load Category",
              title_fontsize=8.5)

    save_fig(fig, "ch14_dwelling_demand.png")


# ==============================================================================
# Figure 14.8.1: Emergency & Standby Power Load-Transfer Timeline
# ==============================================================================
def fig_14_8_1():
    fig, ax = plt.subplots(figsize=(11.0, 5.9))
    ax.set_xlim(-1, 76)
    ax.set_ylim(0, 6.85)
    ax.axis("off")

    ax.text(37.5, 6.55, "Emergency and Standby Power Load-Transfer Timeline (NEC Articles 700–702 & NFPA 110)",
            ha="center", va="center", fontsize=12.4, fontweight="bold", color=INK)

    # Coordinate mapping: x in [13.5, 72.0] represents time t in [0, 65] s
    def tx(t):
        return 13.5 + (t / 65.0) * 58.5

    ay = 0.88
    ax.plot([tx(0), tx(65) + 1.4], [ay, ay], color=INK, lw=1.6)
    arrow(ax, (tx(65), ay), (tx(65) + 2.2, ay), color=INK, lw=1.6, ms=12)
    ax.text(tx(32.5), ay - 0.56, "Elapsed Time After Utility Failure (seconds)",
            ha="center", va="top", fontsize=9.0, fontweight="bold", color=INK)

    for t in [0, 5, 10, 15, 20, 30, 40, 50, 60]:
        xx = tx(t)
        ax.plot([xx, xx], [ay - 0.10, ay + 0.10], color=INK, lw=1.2)
        ax.text(xx, ay - 0.22, f"{t} s", ha="center", va="top", fontsize=8.4, color=INK)

    # Vertical dashed milestone lines (stopping at y = 5.42, cleanly below title!)
    ax.plot([tx(0), tx(0)], [ay, 5.42], color=INK, lw=1.5, ls="-")
    ax.text(tx(0), 5.50, "Utility\nFailure\n(t = 0 s)", ha="center", va="bottom",
            fontsize=8.2, fontweight="bold", color=INK)

    ax.plot([tx(10), tx(10)], [ay, 5.42], color=RED, lw=1.7, ls="--")
    ax.text(tx(10), 5.50, "Art. 700 Max\n10 s (Type 10)", ha="center", va="bottom",
            fontsize=8.2, fontweight="bold", color=RED)

    ax.plot([tx(60), tx(60)], [ay, 5.42], color=AMBER, lw=1.7, ls="--")
    ax.text(tx(60), 5.50, "Art. 701 Max\n60 s", ha="center", va="bottom",
            fontsize=8.2, fontweight="bold", color=AMBER)

    lanes = [
        dict(
            y=4.12, h=1.06, name="Emergency\n(Article 700)",
            sub="Life safety, egress,\nfire alarm", color=RED, bg=RED_BG,
            bars=[(0, 2.0, "Detect", "#d97777"),
                  (2.0, 6.5, "Gen Start", "#e59a9a"),
                  (6.5, 7.5, "ATS", RED)],
            badge=(13.0, "Must transfer ≤ 10 s (NFPA 110 Type 10)\nIndependent raceways • Selective coordination • 2 h fuel (96 h Class X)"),
        ),
        dict(
            y=2.68, h=1.06, name="Legally Required\nStandby (Art. 701)",
            sub="HVAC, comms,\nhazardous processes", color=AMBER, bg=AMBER_BG,
            bars=[(7.5, 12.5, "Priority\nDelay", "#f0c878"),
                  (12.5, 14.0, "ATS", AMBER)],
            badge=(17.5, "Must transfer ≤ 60 s  (step-loaded after Emergency)\nSeparate from normal & emergency raceways • Automatic transfer"),
        ),
        dict(
            y=1.24, h=1.06, name="Optional Standby\n(Article 702)",
            sub="Data centers, comfort\nHVAC, refrigeration", color=BLUE, bg=BLUE_BG,
            bars=[(14.0, 19.0, "Delay", "#9ec2e6"),
                  (19.0, 20.5, "ATS", BLUE)],
            badge=(23.8, "No NEC restoration-time limit  (automatic or manual transfer)\nNo wiring-independence requirement • Shed first if overloaded"),
        ),
    ]

    for ln in lanes:
        y, h, col = ln["y"], ln["h"], ln["color"]
        box(ax, 0.0, y, 12.2, h, fc=ln["bg"], ec=col, lw=1.3, r=0.18)
        ax.text(6.1, y + h * 0.67, ln["name"], ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=col)
        ax.text(6.1, y + h * 0.24, ln["sub"], ha="center", va="center",
                fontsize=7.2, color=MUTED, linespacing=1.15)

        ax.add_patch(Rectangle((tx(0), y + 0.08), tx(65) - tx(0), h - 0.16,
                               facecolor=ln["bg"], edgecolor="none", alpha=0.35, zorder=0))

        for (t0, t1, blbl, bcol) in ln["bars"]:
            x0, x1 = tx(t0), tx(t1)
            ax.add_patch(Rectangle((x0, y + 0.22), x1 - x0, h - 0.44,
                                   facecolor=bcol, edgecolor="white", lw=0.9, zorder=3))
            if (t1 - t0) >= 4.0:
                ax.text((x0 + x1) / 2, y + h / 2, blbl, ha="center", va="center",
                        fontsize=7.4, fontweight="bold", color="white" if bcol in (RED, AMBER, BLUE) else INK, zorder=4)
            elif blbl == "ATS":
                ax.text((x0 + x1) / 2, y + h - 0.16, "ATS", ha="center", va="bottom",
                        fontsize=7.2, fontweight="bold", color=col, zorder=4)
            else:
                ax.text((x0 + x1) / 2 + 0.5, y + 0.16, "1–3 s", ha="center", va="top",
                        fontsize=6.9, color=MUTED, zorder=4)

        bt, btxt = ln["badge"]
        box(ax, tx(bt), y + 0.14, tx(58.5) - tx(bt), h - 0.28, fc="white", ec=col, lw=1.0, r=0.14, zorder=3)
        ax.text((tx(bt) + tx(58.5)) / 2, y + h / 2, btxt, ha="center", va="center",
                fontsize=7.6, color=INK, linespacing=1.32, zorder=4)

    save_fig(fig, "ch14_transfer_timeline.png")


def main():
    print("Generating Chapter 14 (NEC) figures...")
    fig_14_1_1()
    fig_14_2_3()
    fig_14_3_2()
    fig_14_3_4()
    fig_14_4_4()
    fig_14_5_4()
    fig_14_6_4()
    fig_14_7_5()
    fig_14_8_1()
    print("All 9 Chapter 14 figures generated.")


if __name__ == "__main__":
    main()
