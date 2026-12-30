#!/usr/bin/env python3
"""Chapter 19 (Engineering Economics) figures added with the Chapter 19 figure PR.

Shared by three callers so the book PNGs and the notebook always agree:
  * scripts/generate_ch19_figures.py  writes the PNGs to images/
  * scripts/generate_images.py        calls generate_ch19_figures.main()
  * scripts/19_engineering_economics.py (marimo notebook) displays each figure

Every plotted value comes from the worked example (or problem) named in the
figure title; see the captions in Chapter-19.md.

Style follows the existing Chapter 19 figures (scripts/generate_images.py,
Chapter 19 block): matplotlib defaults, about 10 in wide, 300 dpi, light grid.
"""
import functools
import os
from itertools import combinations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.text import Text

IMG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")

BLUE = "blue"
RED = "red"
GREEN = "green"
ORANGE = "orange"
PURPLE = "purple"
GRAY = "gray"
MINUS = "\u2212"
NOTE_BOX = dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.9)


def npv(cash_flows, i):
    """Net present value of cash_flows[0..n] at rate i (cash_flows[0] at t = 0)."""
    return float(sum(cf / (1.0 + i) ** t for t, cf in enumerate(cash_flows)))


def pa(i, n):
    """(P/A, i, n)."""
    return ((1 + i) ** n - 1) / (i * (1 + i) ** n)


def ap(i, n):
    """(A/P, i, n)."""
    return 1.0 / pa(i, n)


def money(v):
    """$1,234 or U+2212$1,234."""
    return (MINUS + "$" if v < 0 else "$") + f"{abs(v):,.0f}"


# ---------------------------------------------------------------- 19.2.1
def fig_19_2_1():
    """Cash-flow diagram for Example 19.2.1."""
    cost, saving, salvage, n = 150_000, 35_000, 10_000, 6
    fig, ax = plt.subplots(figsize=(10, 5.2))
    scale = 1.0 / 50_000  # drawing units per dollar
    ax.annotate("", xy=(n + 0.8, 0), xytext=(-0.7, 0),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5))
    for t in range(n + 1):
        ax.plot([t, t], [-0.08, 0.08], color="black", lw=1.2)
        ax.text(t - 0.10 if t in (0, n) else t + 0.10, 0.18, str(t), ha="right" if t in (0, n) else "left", va="bottom", fontsize=10)
    ax.text(n + 0.85, -0.18, "Year", ha="right", va="top", fontsize=10)

    h = cost * scale
    ax.annotate("", xy=(0, -h), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.5, mutation_scale=18))
    ax.text(0, -h - 0.15, f"{MINUS}$150,000\ninitial cost", ha="center", va="top",
            fontsize=10, color=RED)

    hs = saving * scale
    for t in range(1, n + 1):
        ax.annotate("", xy=(t, hs), xytext=(t, 0),
                    arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.5, mutation_scale=18))
        if t < n:
            ax.text(t, hs + 0.1, "$35,000", ha="center", va="bottom", fontsize=9.5, color=GREEN)

    hv = salvage * scale
    ax.annotate("", xy=(n, hs + hv), xytext=(n, hs),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.5, mutation_scale=18))
    ax.plot([n - 0.18, n + 0.18], [hs, hs], color=GREEN, lw=1.2)
    ax.text(n + 0.12, hs * 0.55, "$35,000 savings", ha="left", va="center", fontsize=9.5, color=GREEN)
    ax.text(n + 0.12, hs + hv + 0.12, "$10,000 salvage", ha="left", va="bottom", fontsize=9.5, color=BLUE)
    ax.annotate(f"Net year 6: +${saving + salvage:,}", xy=(n - 0.03, hs + hv + 0.05),
                xytext=(n - 1.9, hs + hv + 1.25), fontsize=10, color="black",
                arrowprops=dict(arrowstyle="->", color="black"))

    ax.text(-0.65, 3.0, "Upward arrow: cash inflow (savings, salvage)", color=GREEN, fontsize=9.5)
    ax.text(-0.65, 2.68, "Downward arrow: cash outflow (cost)", color=RED, fontsize=9.5)
    ax.text(-0.65, -3.95, "End-of-period convention: each year's cash flow is placed at the end of that year.",
            fontsize=9, color="dimgray")

    ax.set_xlim(-0.8, n + 1.0)
    ax.set_ylim(-4.2, 3.3)
    ax.axis("off")
    ax.set_title("Cash Flow Diagram: $150,000 Transformer, $35,000/yr Savings, 6 Years, $10,000 Salvage\n(Example 19.2.1)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 19.3.4
def fig_19_3_4():
    """Arithmetic gradient series for Example 19.3.4."""
    A1, G, n = 5_000, 1_200, 10
    t = np.arange(1, n + 1)
    grad = (t - 1) * G
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(t, np.full(n, A1), width=0.62, color=BLUE, alpha=0.75,
           label=f"Base amount A\u2081 = ${A1:,}")
    ax.bar(t, grad, width=0.62, bottom=A1, color=ORANGE, alpha=0.85,
           label=f"Gradient part (t {MINUS} 1)G,  G = ${G:,}/yr")
    for k, tt in enumerate(t):
        total = A1 + grad[k]
        ax.text(tt, total + 250, f"${total:,.0f}", ha="center", va="bottom", fontsize=8.5)
        if k >= 1:
            ax.text(tt, A1 + grad[k] / 2, f"{k}G" if k > 1 else "G", ha="center", va="center",
                    fontsize=8.5, color="black")
    ax.axhline(A1, color=BLUE, linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xlabel("Year t")
    ax.set_ylabel("Maintenance Cost ($)")
    ax.set_xticks(t)
    ax.set_ylim(0, 19_000)
    ax.set_title("Arithmetic Gradient Series: A\u2081 = $5,000, G = $1,200/yr, 10 Years (Example 19.3.4)")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)
    ax.text(0.40, 0.95, "P = A\u2081(P/A, 8%, 10) + G(P/G, 8%, 10)\n= 5,000 \u00d7 6.7101 + 1,200 \u00d7 25.977 = $64,723",
            transform=ax.transAxes, ha="left", va="top", fontsize=9, bbox=NOTE_BOX)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 19.3.5
def fig_19_3_5():
    """Geometric gradient series for Example 19.3.5, with a g = i comparison."""
    A1, g, i, n = 200_000, 0.04, 0.09, 15
    t = np.arange(1, n + 1)
    cf_g = A1 * (1 + g) ** (t - 1)
    cf_i = A1 * (1 + i) ** (t - 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    ax1.bar(t, cf_g / 1000, width=0.65, color=BLUE, alpha=0.8)
    for tt, v in zip(t, cf_g):
        if tt in (1, 5, 10, 15):
            ax1.text(tt, v / 1000 + 8, f"${v/1000:,.0f}k", ha="center", va="bottom", fontsize=8.5)
    ax1.set_title("(a) Example 19.3.5: g = 4% < i = 9%", fontsize=11)
    ax1.text(0.03, 0.95, "P = 200,000 \u00d7 [1 \u2212 (1.04)\u00b9\u2075(1.09)\u207b\u00b9\u2075] / (0.09 \u2212 0.04)\n= $2,022,400",
             transform=ax1.transAxes, ha="left", va="top", fontsize=9, bbox=NOTE_BOX)

    ax2.bar(t, cf_i / 1000, width=0.65, color=GREEN, alpha=0.75)
    for tt, v in zip(t, cf_i):
        if tt in (1, 5, 10, 15):
            ax2.text(tt, v / 1000 + 8, f"${v/1000:,.0f}k", ha="center", va="bottom", fontsize=8.5)
    ax2.set_title("(b) Comparison: same A\u2081 with g = i = 9%", fontsize=11)
    ax2.text(0.03, 0.95, "Each cash flow's present worth is A\u2081/(1 + i),\nso P = A\u2081 \u00d7 n / (1 + i)\n= 200,000 \u00d7 15 / 1.09 = $2,752,294",
             transform=ax2.transAxes, ha="left", va="top", fontsize=9, bbox=NOTE_BOX)
    for ax in (ax1, ax2):
        ax.set_xlabel("Year t")
        ax.set_xticks(t)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_ylim(0, 880)
    ax1.set_ylabel("Cash Flow in Year t ($k)")
    fig.suptitle("Geometric Gradient Series: Cash Flow in Year t = A\u2081(1 + g)\u1d57\u207b\u00b9, A\u2081 = $200,000", fontsize=12)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 19.4.3
def fig_19_4_3():
    """LCM timeline for Example 19.4.3."""
    fig, ax = plt.subplots(figsize=(10, 5.6))
    y_oh, y_ug = 2.0, 0.0
    for x in (0, 15, 30):
        ax.plot([x, x], [-1.25, 3.35], color="lightgray", linestyle=":", lw=1.2, zorder=0)
    for y in (y_oh, y_ug):
        ax.annotate("", xy=(32.2, y), xytext=(-1.2, y),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.3))

    def down(x, y, length, color, label):
        ax.annotate("", xy=(x, y - length), xytext=(x, y),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=2.5, mutation_scale=18))
        ax.text(x, y - length - 0.1, label, ha="center", va="top", fontsize=9.5, color=color)

    down(0, y_oh, 1.0, RED, "$600,000")
    down(15, y_oh, 1.0, RED, "$600,000\n(rebuild)")
    for a, b in ((0, 15), (15, 30)):
        ax.add_patch(plt.Rectangle((a + 0.3, y_oh - 0.28), b - a - 0.6, 0.28,
                                   facecolor=ORANGE, alpha=0.35, edgecolor=ORANGE))
        ax.text((a + b) / 2, y_oh - 0.14, "maintenance $25,000/yr", ha="center", va="center", fontsize=9)
    ax.text(-1.4, y_oh + 0.5, "Overhead line (15-yr life)", ha="left", va="bottom", fontsize=10.5,
            color=RED, fontweight="bold")
    ax.text(30.0, y_oh + 0.5, "PW = \u2212$1,194,505", ha="right", va="bottom", fontsize=10, color=RED)

    down(0, y_ug, 1.0, BLUE, "$1,800,000")
    ax.add_patch(plt.Rectangle((0.3, y_ug - 0.28), 29.4, 0.28,
                               facecolor=ORANGE, alpha=0.35, edgecolor=ORANGE))
    ax.text(15, y_ug - 0.14, "maintenance $8,000/yr", ha="center", va="center", fontsize=9)
    ax.text(1.0, y_ug - 0.42, "Underground cable (30-yr life)", ha="left", va="top", fontsize=10.5,
            color=BLUE, fontweight="bold")
    ax.text(30.0, y_ug + 0.5, "PW = \u2212$1,910,120", ha="right", va="bottom", fontsize=10, color=BLUE)

    for x in (0, 15, 30):
        ax.text(x, -1.35, str(x), ha="center", va="top", fontsize=10)
    ax.text(32.3, -1.35, "Year", ha="right", va="top", fontsize=10)
    ax.text(7.5, 3.4, "First 15-year life", ha="center", fontsize=9.5, color="dimgray")
    ax.text(22.5, 3.4, "Repeat (identical replacement)", ha="center", fontsize=9.5, color="dimgray")

    ax.set_xlim(-1.6, 32.6)
    ax.set_ylim(-2.0, 3.7)
    ax.axis("off")
    ax.set_title("LCM Comparison over 30 Years: Overhead Line (15-yr Life, Repeated) vs Underground Cable (30-yr Life)\n(Example 19.4.3, i = 6%)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 19.6
def fig_19_6():
    """NPV vs discount rate: Example 19.6.1 (IRR, MARR) and Example 19.6.2 (crossover)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2))

    cf = [-180_000] + [38_000] * 8
    irr_txt = 0.1344  # interpolated value stated in Example 19.6.1
    rates = np.linspace(0.0, 0.25, 400)
    vals = np.array([npv(cf, r) for r in rates]) / 1000
    ax1.plot(rates * 100, vals, color=BLUE, lw=2, label="NPV of project")
    ax1.axhline(0, color="black", lw=0.8)
    ax1.fill_between(rates * 100, vals, 0, where=(vals >= 0), color=GREEN, alpha=0.10)
    ax1.fill_between(rates * 100, vals, 0, where=(vals < 0), color=RED, alpha=0.10)
    irr_npv = npv(cf, irr_txt) / 1000
    ax1.plot(irr_txt * 100, irr_npv, "ko", markersize=8, zorder=5)
    ax1.annotate("IRR = 13.44%\n(by interpolation)", xy=(irr_txt * 100, irr_npv),
                 xytext=(16.2, 22), fontsize=9.5,
                 arrowprops=dict(arrowstyle="->", color="black"), bbox=NOTE_BOX)
    marr_npv = npv(cf, 0.12) / 1000
    ax1.axvline(12, color=PURPLE, linestyle="--", lw=1.3)
    ax1.plot(12, marr_npv, "o", color=PURPLE, markersize=7, zorder=5)
    ax1.annotate(f"MARR = 12%\nNPV = ${marr_npv:.1f}k > 0\n\u2192 accept", xy=(12, marr_npv),
                 xytext=(0.8, 12), fontsize=9.5, color=PURPLE,
                 arrowprops=dict(arrowstyle="->", color=PURPLE))
    ax1.set_xlabel("Discount Rate i (%)")
    ax1.set_ylabel("NPV ($k)")
    ax1.set_xlim(0, 25)
    ax1.set_title("(a) Example 19.6.1: $180,000, $38,000/yr, 8 Years", fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9, loc="upper right")

    cfA = [-60_000] + [15_000] * 8
    cfB = [-100_000] + [23_000] * 8
    rates = np.linspace(0.0, 0.22, 400)
    vA = np.array([npv(cfA, r) for r in rates]) / 1000
    vB = np.array([npv(cfB, r) for r in rates]) / 1000
    ax2.plot(rates * 100, vA, color=RED, lw=2, linestyle="--", label="Option A ($60,000; $15,000/yr)")
    ax2.plot(rates * 100, vB, color=BLUE, lw=2, label="Option B ($100,000; $23,000/yr)")
    ax2.axhline(0, color="black", lw=0.8)
    diff = vB - vA
    k = np.where(np.diff(np.sign(diff)))[0][0]
    xc = rates[k] - diff[k] * (rates[k + 1] - rates[k]) / (diff[k + 1] - diff[k])
    yc = npv(cfA, xc) / 1000
    ax2.plot(xc * 100, yc, "ko", markersize=8, zorder=5)
    ax2.annotate("Crossover (Fisher intersection)\n\u0394IRR = 11.82%", xy=(xc * 100, yc),
                 xytext=(13.0, 36), fontsize=9.5,
                 arrowprops=dict(arrowstyle="->", color="black"), bbox=NOTE_BOX)
    ax2.axvline(10, color=PURPLE, linestyle="--", lw=1.3)
    ax2.text(10.3, -21, "MARR = 10%", color=PURPLE, fontsize=9.5, ha="left")
    ax2.text(1.5, -27, "Below the crossover,\nB has the higher NPV", fontsize=9, color=BLUE)
    ax2.text(15.0, 18, "Above the crossover,\nA has the higher NPV", fontsize=9, color=RED)
    ax2.set_xlabel("Discount Rate i (%)")
    ax2.set_ylabel("NPV ($k)")
    ax2.set_xlim(0, 22)
    ax2.set_ylim(-32, 90)
    ax2.set_title("(b) Example 19.6.2: Mutually Exclusive Options A and B", fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9, loc="upper right")
    fig.suptitle("NPV versus Discount Rate: IRR, MARR, and the Crossover of Two Alternatives", fontsize=12)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 19.6.3
ILLUS_CF = [-1000, 3000, -2200]


def fig_19_6_3():
    """Illustrative two-IRR cash flow (Example 19.6.3 has only one positive IRR)."""
    cf = ILLUS_CF
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw=dict(width_ratios=[1, 1.7]))
    ax1.annotate("", xy=(2.6, 0), xytext=(-0.5, 0), arrowprops=dict(arrowstyle="-|>", color="black", lw=1.4))
    scale = 1 / 1000
    for t, v in enumerate(cf):
        col = GREEN if v > 0 else RED
        ax1.annotate("", xy=(t, v * scale), xytext=(t, 0),
                     arrowprops=dict(arrowstyle="-|>", color=col, lw=2.5, mutation_scale=18))
        ax1.plot([t, t], [-0.06, 0.06], color="black", lw=1.2)
        ax1.text(t, -0.15, str(t), ha="center", va="top", fontsize=10)
        if v > 0:
            ax1.text(t + 0.1, v * scale + 0.1, f"+${v:,}", ha="left", va="bottom", fontsize=10, color=col)
        else:
            ax1.text(t + 0.1, v * scale - 0.1, f"{MINUS}${abs(v):,}", ha="left", va="top", fontsize=10, color=col)
    ax1.text(2.65, -0.15, "t", ha="right", va="top", fontsize=10)
    ax1.set_xlim(-0.6, 2.8)
    ax1.set_ylim(-3.4, 3.9)
    ax1.axis("off")
    ax1.set_title("(a) Illustrative cash flow\nSigns: \u2212 + \u2212  (2 sign changes)", fontsize=11)

    rates = np.linspace(0.0, 1.2, 600)
    vals = np.array([npv(cf, r) for r in rates])
    ax2.plot(rates * 100, vals, color=BLUE, lw=2)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.fill_between(rates * 100, vals, 0, where=(vals >= 0), color=GREEN, alpha=0.12)
    ax2.fill_between(rates * 100, vals, 0, where=(vals < 0), color=RED, alpha=0.10)
    for r, lab, dx in ((0.2764, "IRR\u2081 = 27.64%", 2), (0.7236, "IRR\u2082 = 72.36%", -14)):
        ax2.plot(r * 100, 0, "ko", markersize=8, zorder=5)
        ax2.annotate(lab, xy=(r * 100, 0), xytext=(r * 100 + dx, -150 if r < 0.5 else -110), fontsize=9.5,
                     arrowprops=dict(arrowstyle="->", color="black"), bbox=NOTE_BOX)
    kmax = int(np.argmax(vals))
    ax2.annotate(f"Maximum NPV = ${vals[kmax]:.2f}\nat i = {rates[kmax]*100:.1f}%",
                 xy=(rates[kmax] * 100, vals[kmax]), xytext=(62, 60), fontsize=9.5,
                 arrowprops=dict(arrowstyle="->", color="black"))
    ax2.text(3, -25, "NPV < 0", fontsize=9.5, color=RED)
    ax2.text(44, 8, "NPV > 0", fontsize=9.5, color=GREEN)
    ax2.text(100, -125, "NPV < 0", fontsize=9.5, color=RED)
    ax2.set_xlabel("Discount Rate i (%)")
    ax2.set_ylabel("NPV ($)")
    ax2.set_xlim(0, 120)
    ax2.set_ylim(-210, 90)
    ax2.grid(True, alpha=0.3)
    ax2.set_title("(b) NPV crosses zero twice", fontsize=11)
    fig.suptitle("Multiple Rates of Return: Illustrative Cash Flow \u2212$1,000, +$3,000, \u2212$2,200", fontsize=12)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 19.7.2
def fig_19_7_2():
    """Incremental B/C for Example 19.7.2."""
    apf = 0.08718
    costs_cap = [1_000_000, 2_500_000, 4_000_000]
    benefits = [180_000, 400_000, 600_000]
    C = [c * apf for c in costs_cap]  # 87,180; 217,950; 348,720
    x = np.arange(3)
    w = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.bar(x - w / 2, np.array(benefits) / 1000, w, color=GREEN, alpha=0.75, label="AW of benefits B")
    ax.bar(x + w / 2, np.array(C) / 1000, w, color=RED, alpha=0.7, label="AW of costs C")
    for k in range(3):
        ax.text(x[k] - w / 2, benefits[k] / 1000 + 8, f"${benefits[k]/1000:,.0f}k", ha="center", fontsize=9.5, color=GREEN)
        ax.text(x[k] + w / 2, C[k] / 1000 + 8, f"${C[k]/1000:,.2f}k", ha="center", fontsize=9.5, color=RED)
    notes = [
        "Level 1 vs do-nothing:\nB/C = 180,000/87,180 = 2.06 \u2265 1\n\u2192 Level 1 justified",
        "Level 2 vs Level 1:\n\u0394B/\u0394C = 220,000/130,770 = 1.68 \u2265 1\n\u2192 Level 2 justified",
        "Level 3 vs Level 2:\n\u0394B/\u0394C = 200,000/130,770 = 1.53 \u2265 1\n\u2192 Level 3 justified",
    ]
    for k in range(3):
        ax.text(x[k], 745, notes[k], ha="center", va="top", fontsize=9, bbox=NOTE_BOX)
    ax.set_xticks(x)
    ax.set_xticklabels(["Level 1\n($1,000,000)", "Level 2\n($2,500,000)", "Level 3\n($4,000,000)"])
    ax.set_ylabel("Annual Worth ($k/yr)")
    ax.set_ylim(0, 760)
    ax.set_title("Incremental B/C Analysis: Three Substation Automation Levels, 20 Years, i = 6% (Example 19.7.2)")
    ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 0.83))
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 19.9.1
def fig_19_9_1():
    """After-tax cash flow and depreciation tax shield, Example 19.9.1."""
    cost, btcf, life, T = 500_000, 120_000, 7, 0.25
    D = cost / life                  # 71,428.57 -> text $71,429
    tax = (btcf - D) * T             # text $12,143
    shield = D * T                   # text $17,857
    atcf = btcf - tax                # text $107,857
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.4), gridspec_kw=dict(width_ratios=[1, 1.6]))

    ax1.bar(0, atcf / 1000, 0.55, color=GREEN, alpha=0.75)
    ax1.bar(0, tax / 1000, 0.55, bottom=atcf / 1000, color=RED, alpha=0.65)
    ax1.bar(0, shield / 1000, 0.55, bottom=(atcf - shield) / 1000, color=ORANGE, alpha=0.9)
    ax1.plot([-0.275, 0.275], [(atcf - shield) / 1000] * 2, color="black", lw=1, linestyle=":")
    ax1.text(0, (atcf - shield) / 2000, f"BTCF \u00d7 (1 \u2212 T)\n{money(btcf*(1-T))}", ha="center", va="center", fontsize=9.5)
    ax1.text(0, (atcf - shield / 2) / 1000, f"Tax shield D \u00d7 T\n{money(shield)}", ha="center", va="center", fontsize=9.5)
    ax1.text(0, (atcf + tax / 2) / 1000, f"Tax\n{money(tax)}", ha="center", va="center", fontsize=9.5, color="white")
    ax1.annotate("", xy=(0.42, atcf / 1000), xytext=(0.42, 0),
                 arrowprops=dict(arrowstyle="<->", color=GREEN, lw=1.5))
    ax1.text(0.47, atcf / 2000, f"ATCF\n{money(atcf)}", ha="left", va="center", fontsize=9.5, color=GREEN)
    ax1.annotate("", xy=(-0.42, btcf / 1000), xytext=(-0.42, 0),
                 arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1.5))
    ax1.text(-0.47, btcf / 2000, f"BTCF\n{money(btcf)}", ha="right", va="center", fontsize=9.5, color=BLUE)
    ax1.set_xlim(-1.0, 1.0)
    ax1.set_ylim(0, 140)
    ax1.set_xticks([])
    ax1.set_ylabel("Annual Cash Flow ($k)")
    ax1.set_title("(a) One operating year (years 1\u20137)", fontsize=11)
    ax1.grid(True, axis="y", alpha=0.3)

    yrs = np.arange(1, life + 1)
    ax2.bar(0, -cost / 1000, 0.6, color=RED, alpha=0.7, label="Initial cost")
    ax2.text(0, -cost / 1000 - 25, f"{MINUS}$500k", ha="center", va="top", fontsize=9, color=RED)
    ax2.bar(yrs, np.full(life, (atcf - shield) / 1000), 0.6, color=GREEN, alpha=0.75,
            label="BTCF \u00d7 (1 \u2212 T) = $90,000")
    ax2.bar(yrs, np.full(life, shield / 1000), 0.6, bottom=(atcf - shield) / 1000, color=ORANGE, alpha=0.9,
            label="Depreciation tax shield D \u00d7 T = $17,857")
    ax2.text(4, atcf / 1000 + 8, "ATCF = $107,857/yr", ha="center", fontsize=9.5, color="black")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(np.arange(0, life + 1))
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Cash Flow ($k)")
    ax2.set_ylim(-600, 200)
    ax2.set_title("(b) After-tax cash flow by year", fontsize=11)
    ax2.legend(fontsize=8.5, loc="lower right")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.text(0.17, 0.36, "After-tax NPV at 8%\n= \u2212500,000 + 107,857 \u00d7 5.2064\n= $61,547",
             transform=ax2.transAxes, fontsize=9, va="center", bbox=NOTE_BOX)
    fig.suptitle("After-Tax Cash Flow and the Depreciation Tax Shield: T = 25%, D = $71,429/yr (Example 19.9.1)", fontsize=12)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 19.10.1
def esl_table(nmax=8):
    P, i, M1, Gm = 8_000, 0.10, 3_000, 800
    rows = []
    for n in range(1, nmax + 1):
        cr = P * ap(i, n)
        ag = (1 / i) - n / ((1 + i) ** n - 1)  # (A/G, i, n)
        maint = M1 + Gm * ag
        rows.append((n, cr, maint, cr + maint))
    return rows


def fig_19_10_1():
    """EUAC vs years of service, Example 19.10.1."""
    rows = esl_table(8)
    n = np.array([r[0] for r in rows])
    cr = np.array([r[1] for r in rows])
    mt = np.array([r[2] for r in rows])
    eu = np.array([r[3] for r in rows])
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.plot(n, cr, color=BLUE, linestyle="--", marker="s", markersize=6, lw=2, label="Capital recovery CR")
    ax.plot(n, mt, color=ORANGE, linestyle="-.", marker="^", markersize=6, lw=2, label="AW of maintenance")
    ax.plot(n, eu, color=RED, marker="o", markersize=7, lw=2.5, label="EUAC = CR + maintenance")
    table_euac = {1: 11_800, 2: 7_991, 3: 6_966, 4: 6_629, 5: 6_558, 6: 6_616}  # Example 19.10.1
    for k in range(len(n)):
        if n[k] <= 6:
            ax.text(n[k], eu[k] + (520 if n[k] == 5 else 220), f"${table_euac[int(n[k])]:,}", ha="center", va="bottom", fontsize=8.5, color=RED)
    ax.plot(5, eu[4], marker="*", markersize=20, color="black", zorder=6)
    ax.annotate("ESL = 5 years\nEUAC = $6,558/yr", xy=(5.12, eu[4] + 330), xytext=(5.6, 8_300), fontsize=10,
                arrowprops=dict(arrowstyle="->", color="black"), bbox=NOTE_BOX)
    ax.axvspan(5.5, 8.5, color=GRAY, alpha=0.08)
    ax.text(7.0, 12_500, "Extension beyond the\nExample 19.10.1 table\n(same model, zero salvage)",
            ha="center", va="top", fontsize=8.5, color="dimgray")
    ax.set_xlabel("Years of Additional Service n")
    ax.set_ylabel("Equivalent Uniform Annual Cost ($/yr)")
    ax.set_xticks(n)
    ax.set_ylim(0, 12_800)
    ax.set_title("Economic Service Life: EUAC vs Years of Service, $8,000 Market Value, i = 10% (Example 19.10.1)")
    ax.legend(fontsize=9, loc="center right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 19.10.3
def fig_19_10_3():
    """Study-period timeline, Example 19.10.3."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    h = 0.6
    ya = 1.4
    ax.add_patch(plt.Rectangle((0, ya), 10, h, facecolor=BLUE, alpha=0.55, edgecolor=BLUE))
    ax.text(5, ya + h / 2, "Challenger, EUAC = $19,000/yr (years 1\u201310)", ha="center", va="center", fontsize=10)
    ax.text(-0.2, ya + h / 2, "(a) Replace now", ha="right", va="center", fontsize=10.5, fontweight="bold")
    ax.text(10.2, ya + h / 2, "PW = $127,492", ha="left", va="center", fontsize=10, color=BLUE)

    yb = 0.2
    ax.add_patch(plt.Rectangle((0, yb), 4, h, facecolor=ORANGE, alpha=0.6, edgecolor=ORANGE))
    ax.add_patch(plt.Rectangle((4, yb), 6, h, facecolor=BLUE, alpha=0.55, edgecolor=BLUE))
    ax.text(2, yb + h / 2, "Defender\n$22,000/yr", ha="center", va="center", fontsize=9.5)
    ax.text(7, yb + h / 2, "Challenger, EUAC = $19,000/yr (years 5\u201310)", ha="center", va="center", fontsize=10)
    ax.text(-0.2, yb + h / 2, "(b) Replace at\nyear 4", ha="right", va="center", fontsize=10.5, fontweight="bold")
    ax.text(10.2, yb + h / 2, "PW = $137,426", ha="left", va="center", fontsize=10, color=RED)
    ax.annotate("Replace", xy=(4, yb + h), xytext=(4, yb + h + 0.25), ha="center", fontsize=9,
                arrowprops=dict(arrowstyle="->", color="black"))

    ax.annotate("", xy=(10.6, -0.25), xytext=(-0.05, -0.25), arrowprops=dict(arrowstyle="-|>", color="black", lw=1.3))
    for t in range(0, 11):
        ax.plot([t, t], [-0.32, -0.18], color="black", lw=1)
        ax.text(t, -0.38, str(t), ha="center", va="top", fontsize=9.5)
    ax.text(11.25, -0.38, "Year", ha="right", va="top", fontsize=9.5)
    ax.plot([10, 10], [-0.25, 2.2], color="gray", linestyle=":", lw=1.2)
    ax.text(5, -0.85, "10-year study period.  Replace now saves $137,426 \u2212 $127,492 = $9,934 in present worth (i = 8%).",
            ha="center", va="top", fontsize=9.5)
    ax.set_xlim(-2.6, 12.6)
    ax.set_ylim(-1.2, 2.5)
    ax.axis("off")
    ax.set_title("Replacement over a Fixed Study Period: Replace Now vs Keep the Defender to Year 4 (Example 19.10.3)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 19.11.1
def fig_19_11_1():
    """Actual-dollar vs constant-dollar cash flows, Example 19.11.1."""
    t = np.arange(1, 9)
    base = 50_000
    f, i_f = 0.03, 0.10
    i_r = (i_f - f) / (1 + f)
    actual = base * (1 + f) ** t
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2))
    w = 0.38
    ax1.bar(t - w / 2, np.full(8, base) / 1000, w, color=BLUE, alpha=0.75,
            label="Constant dollars: $50,000/yr (today's dollars)")
    ax1.bar(t + w / 2, actual / 1000, w, color=ORANGE, alpha=0.85,
            label="Actual dollars: $50,000 \u00d7 (1.03)\u1d57")
    for tt, v in zip(t, actual):
        if tt in (1, 4, 8):
            ax1.text(tt + w / 2, v / 1000 + 0.6, f"${v/1000:.1f}k", ha="center", va="bottom", fontsize=8.5, color="saddlebrown")
    ax1.set_xlabel("Year t")
    ax1.set_ylabel("Maintenance Cost ($k)")
    ax1.set_xticks(t)
    ax1.set_ylim(0, 82)
    ax1.set_title("(a) Cash flows as stated", fontsize=11)
    ax1.legend(fontsize=8.5, loc="upper left")
    ax1.grid(True, axis="y", alpha=0.3)

    pw_const = base / (1 + i_r) ** t
    pw_actual = actual / (1 + i_f) ** t
    ax2.plot(t, pw_const / 1000, color=BLUE, marker="o", markersize=7, lw=2,
             label=f"Constant $ discounted at i_r = {i_r*100:.3f}%")
    ax2.plot(t, pw_actual / 1000, color=ORANGE, marker="x", markersize=9, lw=0, mew=2,
             label="Actual $ discounted at i_f = 10%")
    ax2.set_xlabel("Year t")
    ax2.set_ylabel("Present Worth of Year-t Cost ($k)")
    ax2.set_xticks(t)
    ax2.set_title("(b) Present worth of each year's cost", fontsize=11)
    ax2.legend(fontsize=8.5, loc="upper right")
    ax2.grid(True, alpha=0.3)
    ax2.text(0.97, 0.58, "Sum, years 1\u20138:\nConstant $: 50,000 \u00d7 6.019 = $300,950\nActual $: $300,900\n(agree within rounding)",
             transform=ax2.transAxes, ha="right", va="center", fontsize=9, bbox=NOTE_BOX, multialignment="left")
    fig.suptitle("Inflation: Constant-Dollar vs Actual-Dollar Analysis, f = 3%, Market MARR = 10% (Example 19.11.1)", fontsize=12)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 19.12.1
def fig_19_12_1():
    """Bundle NPV vs investment, Example 19.12.1."""
    proj = {"A": (800, 120), "B": (1200, 210), "C": (600, 95), "D": (400, 55), "E": (1500, 190)}
    names = list(proj)
    bundles = []
    for k in range(0, 6):
        for c in combinations(names, k):
            inv = sum(proj[x][0] for x in c)
            val = sum(proj[x][1] for x in c)
            bundles.append(("+".join(c) if c else "none", inv, val))
    fig, ax = plt.subplots(figsize=(10, 5.8))
    feas = [b for b in bundles if b[1] <= 3000]
    over = [b for b in bundles if b[1] > 3000]
    ax.scatter([b[1] / 1000 for b in feas], [b[2] for b in feas], s=55, color=BLUE, zorder=4,
               label="Feasible bundle (investment \u2264 $3.0M)")
    ax.scatter([b[1] / 1000 for b in over], [b[2] for b in over], s=55, facecolors="none",
               edgecolors=GRAY, zorder=4, label="Exceeds the $3.0M budget")
    ax.axvline(3.0, color=RED, linestyle="--", lw=1.5, label="Budget = $3.0M")
    ax.axvspan(3.0, 4.8, color=RED, alpha=0.05)
    best = {}
    for b in feas:
        best[b[1]] = max(best.get(b[1], -1), b[2])
    xs = sorted(best)
    ax.step([x / 1000 for x in xs], [best[x] for x in xs], where="post", color=GREEN, lw=1.5, alpha=0.8,
            label="Best feasible NPV at each investment level")
    labels = {
        "A+B+C+D": ("B+C+A+D (optimal)\n$3.0M, NPV $480k", (2.95, 545), "right"),
        "B+E": ("B+E: $2.7M, NPV $400k", (2.90, 150), "right"),
        "A+B+C": ("A+B+C: NPV $425k", (2.20, 580), "right"),
        "A+B+C+E": ("A+B+C+E: NPV $615k\n(over budget)", (4.0, 585), "right"),
        "A+B+C+D+E": ("All five: $4.5M, NPV $670k", (4.42, 705), "right"),
    }
    for b in bundles:
        if b[0] in labels:
            txt, (tx, ty), ha = labels[b[0]]
            ax.annotate(txt, xy=(b[1] / 1000, b[2]), xytext=(tx, ty),
                        fontsize=8.5, ha=ha, va="center",
                        arrowprops=dict(arrowstyle="->", color="black", lw=0.8))
    ax.plot(3.0, 480, marker="*", markersize=20, color="gold", markeredgecolor="black", zorder=6)
    ax.set_xlabel("Total Investment ($M)")
    ax.set_ylabel("Total NPV of Bundle ($k)")
    ax.set_xlim(-0.1, 4.9)
    ax.set_ylim(-30, 740)
    ax.set_title("Capital Budgeting: NPV of All Project Bundles vs Investment, $3.0M Budget (Example 19.12.1)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 19.13.1
def fig_19_13_1():
    """Breakeven chart, Example 19.13.1, using the example's rounded values."""
    APf = 0.14903
    c_std0, c_pre0 = 6_000 * APf, 10_000 * APf
    k_std, k_pre = 32.43 * 0.10, 31.08 * 0.10  # $/h from the rounded kW values
    H = np.linspace(0, 8760, 200)
    std = c_std0 + k_std * H
    pre = c_pre0 + k_pre * H
    Hb = 4_416
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.plot(H, std / 1000, color=RED, lw=2, linestyle="--", label="Standard motor (92%, $6,000)")
    ax.plot(H, pre / 1000, color=BLUE, lw=2, label="Premium motor (96%, $10,000)")
    yb = (c_std0 + k_std * Hb) / 1000
    ax.plot(Hb, yb, "ko", markersize=9, zorder=5)
    ax.axvline(Hb, color="black", linestyle=":", lw=1.2)
    ax.annotate(f"Breakeven: {Hb:,} h/yr\nannual cost \u2248 ${yb:.2f}k", xy=(Hb, yb), xytext=(5200, 6.5),
                fontsize=10, arrowprops=dict(arrowstyle="->", color="black"), bbox=NOTE_BOX)
    ax.text(1300, 22, "Below breakeven:\nstandard motor cheaper", fontsize=9.5, color=RED)
    ax.text(6300, 17.5, "Above breakeven:\npremium motor cheaper", fontsize=9.5, color=BLUE)
    ax.axvline(6000, color=GREEN, linestyle="--", lw=1, alpha=0.6)
    ax.text(6060, 1.0, "6,000 h/yr\n(Example 19.13.1)", fontsize=8.5, color=GREEN)
    ax.set_xlabel("Operating Hours per Year H")
    ax.set_ylabel("Total Annual Cost ($k/yr)")
    ax.set_xlim(0, 8760)
    ax.set_ylim(0, 32)
    ax.set_title("Breakeven Operating Hours: Standard vs Premium 50 HP Motor, i = 8%, 10-Year Life (Example 19.13.1)")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 19.13.2a
def spider_data():
    """Problem 19.13.6: $400,000, savings $78,000, life 10 yr, MARR 9%."""
    base_s, base_n, base_i = 78_000, 10, 0.09
    pcts = [-20, -10, 0, 10, 20]
    sav, life, marr = [], [], []
    for p in pcts:
        sav.append(-400_000 + base_s * (1 + p / 100) * pa(base_i, base_n))
        life.append(-400_000 + base_s * pa(base_i, base_n * (1 + p / 100)))
        marr.append(-400_000 + base_s * pa(base_i * (1 + p / 100), base_n))
    return dict(pcts=pcts, savings=sav, life=life, marr=marr,
                base=-400_000 + base_s * pa(base_i, base_n))


def fig_19_13_2a():
    """Spider plot for Problem 19.13.6."""
    d = spider_data()
    pcts = d["pcts"]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    series = [
        ("savings", "Annual savings (base $78,000)", BLUE, "o", "-"),
        ("life", "Project life (base 10 yr)", ORANGE, "s", "--"),
        ("marr", "MARR (base 9%)", GREEN, "^", "-."),
    ]
    for key, lab, col, mk, ls in series:
        ax.plot(pcts, np.array(d[key]) / 1000, color=col, marker=mk, linestyle=ls, lw=2, markersize=7, label=lab)
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color=GRAY, lw=0.8, linestyle=":")
    b = d["base"] / 1000
    ax.annotate("Base NPV = $100,581", xy=(0, b), xytext=(-8.5, b + 48), fontsize=9.5,
                arrowprops=dict(arrowstyle="->", color="black"))
    for key, col in (("savings", BLUE), ("life", ORANGE), ("marr", GREEN)):
        ax.text(-20.6, d[key][0] / 1000, f"${d[key][0]/1000:,.1f}k", ha="right", va="center", fontsize=8.5, color=col)
        ax.text(20.6, d[key][-1] / 1000, f"${d[key][-1]/1000:,.1f}k", ha="left", va="center", fontsize=8.5, color=col)
    ax.set_xlabel("Change in Parameter from Base Value (%)")
    ax.set_ylabel("NPV ($k)")
    ax.set_xticks(pcts)
    ax.set_xticklabels(["\u221220%", "\u221210%", "0%", "+10%", "+20%"])
    ax.set_xlim(-27, 27)
    ax.set_ylim(-20, 230)
    ax.set_title("Spider Plot: NPV Sensitivity to Savings, Life, and MARR (Problem 19.13.6)")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 19.13.3
def fig_19_13_3():
    """Scenario NPV bars, Example 19.13.3."""
    labels = ["Pessimistic\n(25% CF, $280,000/yr)", "Most likely\n(32% CF, $360,000/yr)", "Optimistic\n(38% CF, $430,000/yr)"]
    vals = [-444_020, 286_260, 925_255]
    cols = [RED, BLUE, GREEN]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.bar(range(3), np.array(vals) / 1000, 0.55, color=cols, alpha=0.75)
    for k, v in enumerate(vals):
        if v >= 0:
            ax.text(k, v / 1000 + 25, money(v), ha="center", va="bottom", fontsize=10.5)
        else:
            ax.text(k, v / 1000 - 25, money(v), ha="center", va="top", fontsize=10.5)
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels)
    ax.set_ylabel("NPV ($k)")
    ax.set_ylim(-700, 1150)
    ax.set_title("Scenario Analysis: Wind Turbine NPV by Capacity-Factor Scenario, i = 9%, 20 Years (Example 19.13.3)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(handles=[Patch(facecolor=RED, alpha=0.75, label="NPV < 0 (not viable)"),
                       Patch(facecolor=BLUE, alpha=0.75, label="NPV > 0 (viable)"),
                       Patch(facecolor=GREEN, alpha=0.75, label="NPV > 0 (highly viable)")],
              fontsize=9, loc="upper left")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 19.14.1
def fig_19_14_1():
    """LCC breakdown, Example 19.14.1."""
    comps = ["Purchase", "Installation", "Annual maintenance (PW)", "Battery replacements (PW)", "Disposal (PW)"]
    A = [80_000, 15_000, 38_849, 15_668, 1_252]
    B = [120_000, 10_000, 19_424, 8_859, 835]
    colors = [BLUE, "cornflowerblue", ORANGE, PURPLE, GRAY]
    fig, ax = plt.subplots(figsize=(10, 5.8))
    botA = botB = 0
    for k, c in enumerate(comps):
        ax.bar(0, A[k] / 1000, 0.5, bottom=botA / 1000, color=colors[k], alpha=0.85, label=c)
        ax.bar(1, B[k] / 1000, 0.5, bottom=botB / 1000, color=colors[k], alpha=0.85)
        for xx, v, bot in ((0, A[k], botA), (1, B[k], botB)):
            if v >= 5_000:
                ax.text(xx, (bot + v / 2) / 1000, f"${v:,}", ha="center", va="center", fontsize=9,
                        color="white" if colors[k] != "cornflowerblue" else "black")
            else:
                ax.text(xx + 0.28, (bot + v / 2) / 1000, f"${v:,}", ha="left", va="center", fontsize=9)
        botA += A[k]
        botB += B[k]
    ax.text(0, botA / 1000 + 3, f"LCC = ${botA:,}", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    ax.text(1, botB / 1000 + 3, f"LCC = ${botB:,}", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["System A", "System B"])
    ax.set_xlim(-0.6, 1.7)
    ax.set_ylim(0, 185)
    ax.set_ylabel("Present Worth of Cost ($k)")
    ax.set_title("Life Cycle Cost Breakdown by Component: Two UPS Systems, 15 Years, i = 6% (Example 19.14.1)")
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 19.14.2
def fig_19_14_2():
    """LCOE breakdown, Example 19.14.2 and Problem 19.14.4."""
    ex = [12_000_000 / 200_970, 2_093_100 / 200_970, 0.0]
    pr = [18_000_000 / 453_250, 3_627_400 / 453_250, 745_500 / 453_250]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    colors = [BLUE, ORANGE, PURPLE]
    labels = ["Capital", "O&M (PW)", "Inverter replacement (PW)"]
    for xx, vals in ((0, ex), (1, pr)):
        bot = 0.0
        for k, v in enumerate(vals):
            if v == 0:
                continue
            ax.bar(xx, v, 0.5, bottom=bot, color=colors[k], alpha=0.85,
                   label=labels[k] if (xx == 0 or k == 2) else None)
            if k == 2:
                ax.annotate(f"${v:.2f}/MWh", xy=(xx + 0.25, bot + v / 2), xytext=(xx + 0.36, bot + v / 2 - 4.5),
                            ha="left", va="center", fontsize=9.5, color=PURPLE,
                            arrowprops=dict(arrowstyle="-", color=PURPLE, lw=0.8))
            else:
                ax.text(xx, bot + v / 2, f"${v:.2f}/MWh", ha="center", va="center", fontsize=9.5,
                        color="white" if k != 1 else "black")
            bot += v
    ax.text(0, sum(ex) + 1.2, "LCOE = $70.12/MWh", ha="center", fontsize=10.5, fontweight="bold")
    ax.text(1, sum(pr) + 1.2, "LCOE = $49.36/MWh", ha="center", fontsize=10.5, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Example 19.14.2\n10 MW PV, 25 yr, i = 7%\nPW energy 200,970 MWh",
                        "Problem 19.14.4\n20 MW PV, 30 yr, i = 6%\nPW energy 453,250 MWh"], fontsize=9)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 85)
    ax.set_ylabel("Contribution to LCOE ($/MWh)")
    ax.set_title("LCOE Breakdown by Cost Component (Example 19.14.2 and Problem 19.14.4)")
    handles, labs = ax.get_legend_handles_labels()
    order = [labs.index(l) for l in labels if l in labs]
    ax.legend([handles[j] for j in order], [labs[j] for j in order], fontsize=9, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def _literal_dollars(fn):
    """Wrap a figure function so dollar amounts are drawn as literal text.

    Matplotlib treats text between a pair of dollar signs as mathtext, which
    would garble labels such as "$3.0M, NPV $480k". These figures use Unicode
    for subscripts and superscripts, so no mathtext is needed.
    """
    @functools.wraps(fn)
    def wrapped():
        fig = fn()
        for t in fig.findobj(Text):
            t.set_parse_math(False)
        fig.tight_layout()
        return fig
    return wrapped


for _name, _fn in list(globals().items()):
    if _name.startswith("fig_") and callable(_fn):
        globals()[_name] = _literal_dollars(_fn)


FIGURES = [
    ("19.2.1", "ch19_cash_flow_diagram.png", fig_19_2_1),
    ("19.3.4", "ch19_arithmetic_gradient.png", fig_19_3_4),
    ("19.3.5", "ch19_geometric_gradient.png", fig_19_3_5),
    ("19.4.3", "ch19_lcm_timeline.png", fig_19_4_3),
    ("19.6.2", "ch19_npv_vs_rate.png", fig_19_6),
    ("19.6.3", "ch19_multiple_irr.png", fig_19_6_3),
    ("19.7.2", "ch19_incremental_bc.png", fig_19_7_2),
    ("19.9.1", "ch19_after_tax_cash_flow.png", fig_19_9_1),
    ("19.10.1", "ch19_economic_service_life.png", fig_19_10_1),
    ("19.10.3", "ch19_study_period.png", fig_19_10_3),
    ("19.11.1", "ch19_inflation_dollars.png", fig_19_11_1),
    ("19.12.1", "ch19_capital_budgeting.png", fig_19_12_1),
    ("19.13.1", "ch19_breakeven.png", fig_19_13_1),
    ("19.13.2a", "ch19_spider.png", fig_19_13_2a),
    ("19.13.3", "ch19_scenarios.png", fig_19_13_3),
    ("19.14.1", "ch19_lcc_breakdown.png", fig_19_14_1),
    ("19.14.2", "ch19_lcoe_breakdown.png", fig_19_14_2),
]


def save(fig, name, img_dir=None):
    path = os.path.join(img_dir or IMG_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
