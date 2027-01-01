#!/usr/bin/env python3
"""Appendix A (Imaginary Numbers and Phasors) figures.

Shared by three callers so the book PNGs and the notebook always agree:
  * scripts/generate_appa_figures.py  writes the PNGs to images/
  * scripts/generate_images.py        calls generate_appa_figures.main()
  * scripts/appendix_a_phasors.py (marimo notebook) displays each figure

Draws the four original Appendix A figures (A.3.1, A.4.3, A.4.4, A.5.3) and the
nine figures added with the Appendix A figures PR. Every plotted value comes
from the worked example (or problem) named in the figure title or caption; see
the captions in Appendix-A.md.

Style follows the original Appendix A figures: matplotlib defaults, 300 dpi,
equal aspect on the complex-plane plots, light grid, blue/red/green/orange.
Angle labels use two decimals, matching the text. Minus signs are U+2212.
"""
import math
import os

import numpy as np
import matplotlib.pyplot as plt

IMG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")

BLUE = "blue"
RED = "red"
GREEN = "green"
ORANGE = "orange"
PURPLE = "purple"
GRAY = "gray"
MINUS = "\u2212"
DEG = "\u00b0"
ANG = "\u2220"


def save(fig, name, img_dir=None):
    path = os.path.join(img_dir or IMG_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fmt(x, nd=2):
    """Number with a typographic minus sign."""
    s = f"{x:.{nd}f}"
    return s.replace("-", MINUS)


def pol(mag, ang, unit="", nd=2):
    """'116.62∠30.96° V' with a typographic minus in the angle."""
    return f"{mag}{ANG}{fmt(ang, nd)}{DEG}" + (f" {unit}" if unit else "")


def rect(a, b, nd=0, unit=""):
    """'3 + j4' / '6 − j2'."""
    sign = "+" if b >= 0 else MINUS
    s = f"{fmt(a, nd)} {sign} j{abs(b):.{nd}f}"
    return s + (f" {unit}" if unit else "")


def arrow(ax, start, end, color, lw=2.5, ls="-", zorder=3):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                linestyle=ls, shrinkA=0, shrinkB=0),
                zorder=zorder)


def arc(ax, a0, a1, r, color=GREEN, center=(0, 0), lw=1.5):
    t = np.linspace(math.radians(a0), math.radians(a1), 80)
    ax.plot(center[0] + r * np.cos(t), center[1] + r * np.sin(t), color=color,
            linewidth=lw)


def axes_cross(ax):
    ax.axhline(y=0, color="k", linewidth=0.5)
    ax.axvline(x=0, color="k", linewidth=0.5)


def right_angle(ax, corner, d1, d2, size):
    """Small square marking a right angle at corner, along unit directions d1, d2."""
    cx, cy = corner
    p1 = (cx + size * d1[0], cy + size * d1[1])
    p2 = (cx + size * (d1[0] + d2[0]), cy + size * (d1[1] + d2[1]))
    p3 = (cx + size * d2[0], cy + size * d2[1])
    ax.plot([p1[0], p2[0], p3[0]], [p1[1], p2[1], p3[1]], "k-", linewidth=1)


def label(ax, text, xy, color, fontsize=11, ha="left", va="baseline", bold=False,
          box=False):
    kw = {}
    if box:
        kw["bbox"] = dict(boxstyle="round,pad=0.15", facecolor="white",
                          edgecolor="none", alpha=0.85)
    ax.text(xy[0], xy[1], text, color=color, fontsize=fontsize, ha=ha, va=va,
            fontweight="bold" if bold else "normal", zorder=6, **kw)


# ---------------------------------------------------------------- A.1.2
def fig_a_1_2():
    """Powers of j as 90-degree rotations."""
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    axes_cross(ax)
    pts = [(1, 0, "$j^4 = j^0 = 1$", (1.68, 0.12), "right"),
           (0, 1, "$j^1 = j$", (0.12, 1.12), "left"),
           (-1, 0, "$j^2 = " + MINUS + "1$", (-1.68, 0.12), "left"),
           (0, -1, "$j^3 = " + MINUS + "j$", (0.12, -1.20), "left")]
    cols = [GREEN, BLUE, RED, ORANGE]
    for (x, y, t, (tx, ty), ha), c in zip(pts, cols):
        arrow(ax, (0, 0), (x, y), c, lw=2.5)
        ax.plot(x, y, "o", color=c, markersize=8, zorder=5)
        label(ax, t, (tx, ty), c, fontsize=12, ha=ha)
    # Increasing angle: counterclockwise, 1 -> j -> -1 -> -j -> 1.
    for k in range(4):
        r = 0.62
        a0 = math.radians(90 * k + 12)
        a1 = math.radians(90 * (k + 1) - 12)
        angles = np.linspace(a0, a1 - 0.10, 60)
        ax.plot(r * np.cos(angles), r * np.sin(angles), color=GRAY, linewidth=1.4)
        arrow(ax, (r * math.cos(a1 - 0.25), r * math.sin(a1 - 0.25)),
              (r * math.cos(a1), r * math.sin(a1)), GRAY, lw=1.4)
    for k, (x, y) in enumerate([(0.56, 0.56), (-0.56, 0.56), (-0.56, -0.56), (0.56, -0.56)]):
        label(ax, "$\\times j$", (x, y), GRAY, fontsize=11, ha="center", va="center")
    label(ax, "$j^5 = j$, $j^6 = " + MINUS + "1$, $\\ldots$ (cycle repeats)",
          (0, -1.62), "black", fontsize=11, ha="center", box=True)
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.8, 1.8)
    ax.set_xlabel("Real")
    ax.set_ylabel("Imaginary")
    ax.set_title("Powers of j: Each Factor of j Rotates 90° Counterclockwise")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- A.2.2
def fig_a_2_2():
    """Example A.2.2: addition head-to-tail vs multiplication as rotate-and-scale."""
    Z1 = 3 + 4j
    Z2 = 6 - 2j
    Zs = Z1 + Z2
    Zp = Z1 * Z2
    a1 = math.degrees(cmath_angle(Z1))
    a2 = math.degrees(cmath_angle(Z2))
    ap = math.degrees(cmath_angle(Zp))
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(13, 6.4))

    # (a) addition
    ax = axa
    axes_cross(ax)
    arrow(ax, (0, 0), (Z1.real, Z1.imag), BLUE)
    arrow(ax, (Z1.real, Z1.imag), (Zs.real, Zs.imag), RED)
    arrow(ax, (0, 0), (Zs.real, Zs.imag), GREEN)
    ax.plot([0, Z2.real], [0, Z2.imag], color=RED, linestyle="--", linewidth=1.2, alpha=0.7)
    ax.plot([Z2.real, Zs.real], [Z2.imag, Zs.imag], color=BLUE, linestyle="--",
            linewidth=1.2, alpha=0.7)
    label(ax, "$Z_1$ = " + rect(3, 4), (0.3, 4.6), BLUE, ha="left")
    label(ax, "$Z_2$ = " + rect(6, -2), (3.8, -2.45), RED)
    label(ax, "$Z_2$ = " + rect(6, -2) + "\n(from tip of $Z_1$)", (6.3, 4.3), RED)
    label(ax, "$Z_1 + Z_2$ = " + rect(Zs.real, Zs.imag), (4.6, 1.9), GREEN, bold=True, ha="center", box=True)
    ax.set_xlim(-2.5, 11.5)
    ax.set_ylim(-4, 7.2)
    ax.set_title("(a) Addition: head-to-tail (parallelogram)")
    ax.set_xlabel("Real")
    ax.set_ylabel("Imaginary")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    # (b) multiplication
    ax = axb
    axes_cross(ax)
    scaled = abs(Z2) * Z1
    arrow(ax, (0, 0), (scaled.real, scaled.imag), GRAY, lw=1.4, ls="--", zorder=2)
    arrow(ax, (0, 0), (Z1.real, Z1.imag), BLUE, lw=2.2)
    arrow(ax, (0, 0), (Z2.real, Z2.imag), RED, lw=2.2)
    arrow(ax, (0, 0), (Zp.real, Zp.imag), GREEN)
    rr = 16.0
    angles = np.linspace(math.radians(a1), math.radians(ap), 60)
    ax.plot(rr * np.cos(angles), rr * np.sin(angles), color=PURPLE, linewidth=1.5)
    ae = math.radians(ap)
    arrow(ax, (rr * math.cos(ae + .10), rr * math.sin(ae + .10)),
          (rr * math.cos(ae), rr * math.sin(ae)), PURPLE, lw=1.5)
    label(ax, f"rotate by {fmt(a2)}{DEG}", (18.0, 16.8), PURPLE, fontsize=10,
          ha="center", box=True)
    label(ax, "Scaled: |$Z_2$| $Z_1$ = " + pol(f"{abs(scaled):.2f}", a1),
          (1.0, 28.5), GRAY, fontsize=10)
    label(ax, "$Z_1$ = " + rect(3, 4) + "\n= " + pol(f"{abs(Z1):.0f}", a1),
          (1.0, 21.5), BLUE, fontsize=10)
    ax.annotate("", xy=(Z1.real, Z1.imag), xytext=(3.0, 20.8),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9))
    label(ax, "$Z_2$ = " + rect(6, -2) + " = " + pol(f"{abs(Z2):.2f}", a2),
          (6.8, -3.5), RED, fontsize=10)
    label(ax, "$Z_1$ × $Z_2$ = " + rect(Zp.real, Zp.imag) + "\n= "
          + pol(f"{abs(Zp):.2f}", ap), (16.5, 7.0), GREEN, fontsize=10, bold=True)
    label(ax, f"|$Z_1$ × $Z_2$| = {abs(Z1):.0f} × {abs(Z2):.2f} = {abs(Zp):.2f}\n"
          f"angle = {fmt(a1)}{DEG} {MINUS} {fmt(abs(a2))}{DEG} = {fmt(ap)}{DEG}",
          (8.0, -9.0), "black", fontsize=10)
    ax.set_xlim(-2, 33)
    ax.set_ylim(-11, 32)
    ax.set_title("(b) Multiplication: scale by |$Z_2$|, rotate by ∠$Z_2$", fontsize=11)
    ax.set_xlabel("Real")
    ax.set_ylabel("Imaginary")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def cmath_angle(z):
    return math.atan2(z.imag, z.real)


# ---------------------------------------------------------------- A.2.3
def fig_a_2_3():
    """Example A.2.3: Z and Z* mirrored across the real axis."""
    Z = 5 + 12j
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    axes_cross(ax)
    arrow(ax, (0, 0), (Z.real, Z.imag), BLUE)
    arrow(ax, (0, 0), (Z.real, -Z.imag), RED)
    ax.plot(Z.real, Z.imag, "o", color=BLUE, markersize=8, zorder=5)
    ax.plot(Z.real, -Z.imag, "o", color=RED, markersize=8, zorder=5)
    ax.plot([Z.real, Z.real], [-Z.imag, Z.imag], color=GRAY, linestyle="--", linewidth=1.2)
    ax.plot([0, Z.real], [0, 0], color=GRAY, linewidth=0)  # keep axis
    ang = math.degrees(cmath_angle(Z))
    arc(ax, 0, ang, 3.0, BLUE)
    arc(ax, -ang, 0, 3.0, RED)
    label(ax, "Z = " + rect(5, 12) + "\n= " + pol("13", ang), (5.6, 12.3), BLUE, fontsize=12)
    label(ax, "Z* = " + rect(5, -12) + "\n= " + pol("13", -ang), (5.6, -13.6), RED, fontsize=12)
    label(ax, "θ = " + f"{fmt(ang)}{DEG}", (5.6, 3.0), BLUE, fontsize=11)
    label(ax, "θ = " + f"{fmt(-ang)}{DEG}", (5.6, -3.8), RED, fontsize=11)
    label(ax, "mirror line:\nreal axis", (-8.5, 0.6), GRAY, fontsize=10)
    label(ax, "Z × Z* = |Z|² = 169", (-8.5, -14.5), "black", fontsize=11)
    ax.set_xlim(-9, 14)
    ax.set_ylim(-16, 16)
    ax.set_xlabel("Real")
    ax.set_ylabel("Imaginary")
    ax.set_title("Complex Conjugate: Z = 5 + j12 and Z* = 5 " + MINUS + " j12")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- A.3.1
def fig_a_3_1():
    """Figure A.3.1 Complex Plane: Polar Form (Example A.3.1)."""
    Z_p = -3 + 4j
    ang = math.degrees(cmath_angle(Z_p))
    fig, ax = plt.subplots(figsize=(7, 7))
    axes_cross(ax)
    arrow(ax, (0, 0), (Z_p.real, Z_p.imag), BLUE)
    ax.plot(Z_p.real, Z_p.imag, "bo", markersize=10, zorder=5)
    label(ax, f"Z = {fmt(Z_p.real, 0)} + j{Z_p.imag:.0f}\n|Z| = {abs(Z_p):.0f}, "
          f"$\\theta$ = {fmt(ang)}{DEG}", (Z_p.real - 2.5, Z_p.imag + 0.5), BLUE)
    ax.plot([Z_p.real, Z_p.real], [0, Z_p.imag], "r--", linewidth=1, alpha=0.6)
    ax.plot([0, Z_p.real], [Z_p.imag, Z_p.imag], "r--", linewidth=1, alpha=0.6)
    arc(ax, 0, ang, 1.5, GREEN)
    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    ax.set_xlabel("Real")
    ax.set_ylabel("Imaginary")
    ax.set_title("Complex Plane: Z = " + MINUS + "3 + j4")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- A.4.1
def fig_a_4_1():
    """Rotating phasor and its real-part projection (Example A.4.1)."""
    Vm = 170.0
    phi = 30.0
    f = 60.0
    w = 2 * math.pi * f
    T = 1 / f
    fig, (axp, axt) = plt.subplots(1, 2, figsize=(13.5, 6.2),
                                  gridspec_kw={"width_ratios": [1, 1.45]})
    # (a) phasor at t = 0 and at a later instant
    ax = axp
    axes_cross(ax)
    th0 = math.radians(phi)
    arrow(ax, (0, 0), (Vm * math.cos(th0), Vm * math.sin(th0)), BLUE, lw=2.8)
    # circle traced by the tip
    t = np.linspace(0, 2 * math.pi, 200)
    ax.plot(Vm * np.cos(t), Vm * np.sin(t), color=GRAY, linestyle=":", linewidth=1.2)
    # projection onto real axis
    x0 = Vm * math.cos(th0)
    y0 = Vm * math.sin(th0)
    ax.plot([x0, x0], [0, y0], "r--", linewidth=1.2)
    ax.plot(x0, 0, "o", color=RED, markersize=7, zorder=5)
    ax.plot([0, x0], [0, 0], color=RED, linewidth=3.5, solid_capstyle="butt", zorder=4)
    arc(ax, 0, phi, 55, GREEN)
    label(ax, f"$\\varphi$ = {phi:.0f}{DEG}", (65, 12), GREEN, fontsize=11)
    # rotation arrow
    t = np.linspace(math.radians(phi + 18), math.radians(phi + 62), 40)
    rr = 205
    ax.plot(rr * np.cos(t), rr * np.sin(t), color=PURPLE, linewidth=1.5)
    ae = math.radians(phi + 62)
    ax.annotate("", xy=(rr * math.cos(ae), rr * math.sin(ae)),
                xytext=(rr * math.cos(ae - 0.03), rr * math.sin(ae - 0.03)),
                arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=1.5))
    label(ax, "$\\omega$", (rr * math.cos(math.radians(phi + 40)) - 8,
                           rr * math.sin(math.radians(phi + 40)) + 14), PURPLE, fontsize=12)
    # a later position, faded
    tl = 0.3 * T  # 0.3 period later: angle 30 + 108 = 138 deg
    thl = th0 + w * tl
    arrow(ax, (0, 0), (Vm * math.cos(thl), Vm * math.sin(thl)), BLUE, lw=1.8, ls="--")
    xl = Vm * math.cos(thl)
    ax.plot([xl, Vm * math.cos(thl)], [0, Vm * math.sin(thl)], "r--", linewidth=1, alpha=0.6)
    ax.plot(xl, 0, "o", color=RED, markersize=6, zorder=5, alpha=0.7)
    label(ax, "$V_m\\angle\\varphi$ at t = 0", (40, 115), BLUE, fontsize=11, ha="left", box=True)
    label(ax, "at t = 0.3T", (Vm * math.cos(thl) - 10, Vm * math.sin(thl) + 14), BLUE,
          fontsize=10, ha="right")
    label(ax, f"Re = $V_m$ cos $\\varphi$\n= {fmt(x0, 1)} V", (150, -55), RED, fontsize=10, ha="center", box=True)
    label(ax, f"$V_m$ = {Vm:.0f} V\n(radius)", (-232, -185), BLUE, fontsize=11, box=True)
    ax.set_xlim(-240, 250)
    ax.set_ylim(-215, 235)
    ax.set_xlabel("Real (V)")
    ax.set_ylabel("Imaginary (V)")
    ax.set_title("(a) Phasor rotating at $\\omega$ = 377 rad/s")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    # (b) time waveform
    ax = axt
    tt = np.linspace(-0.25 * T, 2.0 * T, 800)
    v = Vm * np.cos(w * tt + th0)
    ax.plot(tt * 1000, v, color=BLUE, linewidth=2)
    ax.axhline(0, color="k", linewidth=0.5)
    ax.axvline(0, color="k", linewidth=0.5)
    ax.plot(0, x0, "o", color=RED, markersize=7, zorder=5)
    ax.plot([0, 0], [0, x0], "r--", linewidth=1.2)
    ax.plot(tl * 1000, xl, "o", color=RED, markersize=6, zorder=5, alpha=0.7)
    ax.axhline(Vm, color=GRAY, linestyle=":", linewidth=1)
    ax.axhline(-Vm, color=GRAY, linestyle=":", linewidth=1)
    label(ax, f"v(0) = $V_m$ cos $\\varphi$ = {fmt(x0, 1)} V", (1.8, 112), RED, fontsize=10, box=True)
    label(ax, f"$V_m$ = {Vm:.0f} V", (2.0 * T * 1000 - .3, Vm + 8), GRAY, fontsize=10, ha="right")
    label(ax, f"{MINUS}$V_m$ = {MINUS}{Vm:.0f} V", (2.0 * T * 1000 - .3, -Vm - 22), GRAY,
          fontsize=10, ha="right")
    # mark the peak, which occurs when omega t + phi = 0
    tp = -th0 / w
    ax.plot(tp * 1000, Vm, "o", color=GREEN, markersize=6, zorder=5)
    ax.annotate("", xy=(tp * 1000, Vm + 28), xytext=(0, Vm + 28),
                arrowprops=dict(arrowstyle="<|-|>", color=GREEN, lw=1.2))
    label(ax, f"$\\varphi$ = {phi:.0f}{DEG} (peak leads t = 0)", (1.0, Vm + 25), GREEN, fontsize=10, ha="left")
    # period marker
    ax.annotate("", xy=(T * 1000, -215), xytext=(0, -215),
                arrowprops=dict(arrowstyle="<|-|>", color="black", lw=1))
    label(ax, "T = 16.67 ms", (T * 500, -238), "black", fontsize=10, ha="center")
    ax.set_xlim(-0.25 * T * 1000, 2.0 * T * 1000)
    ax.set_ylim(-255, 235)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("v(t) (V)")
    ax.set_title("(b) Real part traced against time: v(t) = 170 cos(377t + 30°) V")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- A.4.2
def fig_a_4_2():
    """Peak vs RMS (Example A.4.2): v(t) = 311 cos(314.16t − 45°) V."""
    Vm = 311.0
    Vrms = Vm / math.sqrt(2)
    phi = -45.0
    w = 314.16
    T = 2 * math.pi / w
    fig, (axt, axp) = plt.subplots(1, 2, figsize=(13.5, 6.0),
                                  gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axt
    tt = np.linspace(-0.25 * T, 2.0 * T, 800)
    v = Vm * np.cos(w * tt + math.radians(phi))
    ax.plot(tt * 1000, v, color=BLUE, linewidth=2)
    ax.axhline(0, color="k", linewidth=0.5)
    ax.axhline(Vm, color=BLUE, linestyle=":", linewidth=1)
    ax.axhline(-Vm, color=BLUE, linestyle=":", linewidth=1)
    ax.axhline(Vrms, color=RED, linestyle="--", linewidth=1.3)
    ax.axhline(-Vrms, color=RED, linestyle="--", linewidth=1.3)
    xr = 2.0 * T * 1000
    label(ax, f"Peak $V_m$ = {Vm:.0f} V", (xr - .3, Vm + 10), BLUE, fontsize=10, ha="right")
    label(ax, f"{MINUS}$V_m$ = {MINUS}{Vm:.0f} V", (xr - .3, -Vm - 30), BLUE, fontsize=10, ha="right")
    label(ax, f"RMS $V_m$/√2 = {Vrms:.1f} V", (12.5, 175), RED, fontsize=10, ha="center", box=True)
    label(ax, f"{MINUS}$V_m$/√2 = {MINUS}{Vrms:.1f} V", (23.8, -185), RED,
          fontsize=10, ha="center", box=True)
    ax.set_xlim(-0.25 * T * 1000, xr)
    ax.set_ylim(-400, 400)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("v(t) (V)")
    ax.set_title("(a) v(t) = 311 cos(314.16t " + MINUS + " 45°) V")
    ax.grid(True, alpha=0.3)

    ax = axp
    axes_cross(ax)
    a = math.radians(phi)
    arrow(ax, (0, 0), (Vm * math.cos(a), Vm * math.sin(a)), BLUE, lw=2.8)
        # Draw the RMS phasor parallel to the peak phasor so both remain visible.
    ox, oy = 30 / math.sqrt(2), 30 / math.sqrt(2)
    end = (Vrms * math.cos(a) + ox, Vrms * math.sin(a) + oy)
    arrow(ax, (ox, oy), end, RED, lw=2.8, zorder=4)
    label(ax, "RMS phasor (offset)\n" + pol(f"{Vrms:.1f}", phi, "$V_{rms}$", nd=0),
          (335, 55), RED, fontsize=10, ha="right", va="top")
    label(ax, "Peak phasor\n" + pol(f"{Vm:.0f}", phi, "V", nd=0),
          (10, -245), BLUE, fontsize=10, ha="left", va="top")
    arc(ax, phi, 0, 75, GREEN)
    label(ax, f"$\\varphi$ = {fmt(phi, 0)}{DEG}", (82, -23), GREEN, fontsize=10)
    ax.set_xlim(-80, 350)
    ax.set_ylim(-330, 80)
    ax.set_xlabel("Real (V)")
    ax.set_ylabel("Imaginary (V)")
    ax.set_title("(b) Peak and RMS phasors")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- A.4.3
def fig_a_4_3():
    """Figure A.4.3 Phasor Addition (Example A.4.3)."""
    V1 = 100 + 0j
    V2 = 0 + 60j
    Vt = V1 + V2
    ang = math.degrees(cmath_angle(Vt))
    fig, ax = plt.subplots(figsize=(8, 7))
    axes_cross(ax)
    arrow(ax, (0, 0), (V1.real, V1.imag), BLUE)
    label(ax, "$V_1$ = 100" + ANG + "0" + DEG + " V", (50, -8), BLUE, ha="center")
    arrow(ax, (V1.real, V1.imag), (Vt.real, Vt.imag), RED)
    label(ax, "$V_2$ = 60" + ANG + "90" + DEG + " V", (V1.real + 2, 64), RED, ha="center")
    arrow(ax, (0, 0), (Vt.real, Vt.imag), GREEN)
    label(ax, "$V_{total}$ = " + pol(f"{abs(Vt):.1f}", ang, "V"),
          (8, 48), GREEN, bold=True)
    ax.plot([Vt.real, Vt.real], [0, Vt.imag], "gray", linestyle=":", alpha=0.5)
    ax.plot([0, Vt.real], [Vt.imag, Vt.imag], "gray", linestyle=":", alpha=0.5)
    ax.set_xlim(-20, 130)
    ax.set_ylim(-20, 80)
    ax.set_xlabel("Real (V)")
    ax.set_ylabel("Imaginary (V)")
    ax.set_title("Phasor Addition: $V_1$ + $V_2$ = $V_{total}$")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- A.4.4
def fig_a_4_4():
    """Figure A.4.4 Series RL Phasor Diagram (Example A.4.4).

    The current phasor is drawn below the real axis so that it is not hidden
    under V_R. It is plotted at 20 V per ampere; the caption states the scale.
    """
    I_ph = 5 + 0j
    R_pd = 30
    XL_pd = 40
    VR = I_ph * R_pd
    VL = I_ph * 1j * XL_pd
    Vtot = VR + VL
    ang = math.degrees(cmath_angle(Vtot))
    fig, ax = plt.subplots(figsize=(8, 7))
    axes_cross(ax)
    scale = 20  # volts per ampere
    yI = -14
    arrow(ax, (0, yI), (I_ph.real * scale, yI), ORANGE, lw=2.2)
    label(ax, f"I = 5{ANG}0{DEG} A (drawn at {scale} V/A)", (I_ph.real * scale / 2, yI - 9),
          "darkorange", fontsize=10, ha="center")
    arrow(ax, (0, 0), (VR.real, VR.imag), BLUE)
    label(ax, "$V_R$ = 150" + ANG + "0" + DEG + " V", (119, 7), BLUE,
          fontsize=10, ha="center")
    arrow(ax, (VR.real, VR.imag), (Vtot.real, Vtot.imag), RED)
    label(ax, "$V_L$ = 200" + ANG + "90" + DEG + " V", (VR.real - 5, VR.imag + VL.imag / 2),
          RED, fontsize=10, ha="right")
    arrow(ax, (0, 0), (Vtot.real, Vtot.imag), GREEN)
    label(ax, "$V_{total}$ = " + pol(f"{abs(Vtot):.0f}", ang, "V"),
          (65, 145), GREEN, bold=True, ha="center", box=True)
    arc(ax, 0, ang, 40, GREEN)
    label(ax, f"$\\theta$ = {fmt(ang)}{DEG}", (45, 15), GREEN, fontsize=10)
    ax.set_xlim(-30, 200)
    ax.set_ylim(-40, 230)
    ax.set_xlabel("Real (V)")
    ax.set_ylabel("Imaginary (V)")
    ax.set_title("Phasor Diagram: Series RL Circuit")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- A.5.1
def fig_a_5_1():
    """Impedance triangle for Example A.5.1."""
    w = 2 * math.pi * 1000
    XL = w * 0.010
    XC = 1 / (w * 50e-6)
    R = 100.0
    X = XL - XC
    Z = complex(R, X)
    ang = math.degrees(cmath_angle(Z))
    fig, ax = plt.subplots(figsize=(8.5, 6.6))
    axes_cross(ax)
    arrow(ax, (0, 0), (R, 0), BLUE)
    arrow(ax, (R, 0), (R, X), RED)
    arrow(ax, (0, 0), (R, X), GREEN)
    right_angle(ax, (R, 0), (-1, 0), (0, 1), 4)
    # element reactances on the imaginary axis, to the left
    xa = -14
    arrow(ax, (xa, 0), (xa, XL), PURPLE, lw=1.8)
    # X_C is too small for a readable arrow; mark the subtracted segment with brackets.
    ax.plot([xa - 4, xa - 6, xa - 6, xa - 4], [XL, XL, X, X],
            color="darkorange", lw=1.2, zorder=4)
    ax.plot([xa, R], [X, X], color=GRAY, linestyle=":", linewidth=1)
    label(ax, f"$X_L$ = {XL:.2f} $\\Omega$", (xa - 2, XL / 2 + 4), PURPLE, fontsize=10, ha="right")
    label(ax, f"$X_C$ = {XC:.2f} $\\Omega$", (xa - 8, (XL + X) / 2), "darkorange",
          fontsize=10, ha="right", va="center")
    label(ax, f"R = {R:.0f} $\\Omega$", (R / 2, -7), BLUE, fontsize=12, ha="center")
    label(ax, f"X = $X_L$ {MINUS} $X_C$\n= {X:.2f} $\\Omega$", (R + 3, X / 2 - 4), RED,
          fontsize=11)
    label(ax, "Z = " + pol(f"{abs(Z):.1f}", ang, "$\\Omega$"), (8, 48),
          GREEN, fontsize=11, bold=True, box=True)
    arc(ax, 0, ang, 28, GREEN)
    label(ax, f"$\\theta$ = {fmt(ang)}{DEG}", (30, 6), GREEN, fontsize=10)
    label(ax, "Z = 100 + j59.65 $\\Omega$", (45, 80), "black", fontsize=11)
    ax.set_xlim(-48, 150)
    ax.set_ylim(-16, 92)
    ax.set_xlabel("Resistance ($\\Omega$)")
    ax.set_ylabel("Reactance ($\\Omega$)")
    ax.set_title("Impedance Triangle: Series RLC (Example A.5.1)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- A.5.2
def fig_a_5_2():
    """Series RC phasor diagram for Example A.5.2, source voltage as reference."""
    w = 2 * math.pi * 60
    XC = 1 / (w * 100e-6)
    Z = complex(20, -XC)
    Vs = 120 + 0j
    I = Vs / Z
    VR = I * 20
    VC = I * complex(0, -XC)
    aI = math.degrees(cmath_angle(I))
    aC = math.degrees(cmath_angle(VC))
    fig, ax = plt.subplots(figsize=(8.5, 7.6))
    axes_cross(ax)
    # current, drawn from the origin parallel to V_R but offset to its left
    # (counterclockwise side) so it is not hidden under V_R; scaled 20 V/A
    scale = 20
    d = cmath_unit(I)
    n = (-d.imag, d.real)  # unit normal, 90 deg counterclockwise from I
    off = 9
    o = (off * n[0], off * n[1])
    tip = (abs(I) * scale * d.real + o[0], abs(I) * scale * d.imag + o[1])
    arrow(ax, o, tip, ORANGE, lw=2.2)
    label(ax, f"I = {pol(f'{abs(I):.2f}', aI, 'A')}\n(offset, drawn at {scale} V/A)",
          (45, 88), "darkorange", fontsize=10, ha="left")
    # Vs along real axis
    arrow(ax, (0, 0), (Vs.real, 0), "black", lw=2.5)
    label(ax, "$V_s$ = 120" + ANG + "0" + DEG + " $V_{rms}$", (62, 4), "black", fontsize=10,
          ha="center")
    # VR from origin, in phase with I
    arrow(ax, (0, 0), (VR.real, VR.imag), BLUE)
    label(ax, "$V_R$ = " + pol(f"{abs(VR):.2f}", aI, "V"), (VR.real + 3, VR.imag + 3), BLUE,
          fontsize=10)
    # VC from tip of VR to tip of Vs
    arrow(ax, (VR.real, VR.imag), (Vs.real, 0), RED)
    label(ax, "$V_C$ = " + pol(f"{abs(VC):.2f}", aC, "V"), (90, 45), RED,
          fontsize=10)
    right_angle(ax, (VR.real, VR.imag), tuple(-np.array([VR.real, VR.imag]) / abs(VR)),
                tuple((np.array([Vs.real, 0]) - np.array([VR.real, VR.imag])) / abs(VC)), 5)
    arc(ax, 0, aI, 30, GREEN)
    label(ax, f"{fmt(aI)}{DEG}", (31, 12), GREEN, fontsize=10)
    label(ax, "I leads $V_s$\nby " + fmt(aI) + DEG, (-62, 100), GREEN, fontsize=10)
    ax.set_xlim(-70, 145)
    ax.set_ylim(-20, 115)
    ax.set_xlabel("Real (V)")
    ax.set_ylabel("Imaginary (V)")
    ax.set_title("Phasor Diagram: Series RC Circuit (Example A.5.2)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def cmath_unit(z):
    return z / abs(z)


# ---------------------------------------------------------------- A.5.3
def fig_a_5_3():
    """Figure A.5.3 Power Triangle (Example A.5.3)."""
    S_m = 2400
    S_a = 25
    P = S_m * math.cos(math.radians(S_a))
    Q = S_m * math.sin(math.radians(S_a))
    fig, ax = plt.subplots(figsize=(8, 6))
    arrow(ax, (0, 0), (P, 0), BLUE)
    label(ax, f"P = {P:.0f} W", (P / 2, -80), BLUE, fontsize=12, ha="center")
    arrow(ax, (P, 0), (P, Q), RED)
    label(ax, f"Q = {Q:.0f} VAR", (P + 50, Q / 2), RED, fontsize=12)
    arrow(ax, (0, 0), (P, Q), GREEN)
    label(ax, f"S = {S_m:.0f} VA", (1050, 800), GREEN, fontsize=12, bold=True, ha="center",
          box=True)
    arc(ax, 0, S_a, 400, GREEN)
    label(ax, f"$\\theta$ = {S_a}{DEG}, pf = {math.cos(math.radians(S_a)):.3f} lagging",
          (100, 1120), GREEN, fontsize=11)
    right_angle(ax, (P, 0), (-1, 0), (0, 1), 60)
    ax.set_xlim(-200, 2850)
    ax.set_ylim(-200, 1400)
    ax.set_xlabel("Real Power (W)")
    ax.set_ylabel("Reactive Power (VAR)")
    ax.set_title("Power Triangle: S = P + jQ")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def fig_a_5_3a():
    """Leading power triangle, illustrative mirror of Example A.5.3 (theta = -25 deg)."""
    S_m = 2400
    S_a = -25
    P = S_m * math.cos(math.radians(S_a))
    Q = S_m * math.sin(math.radians(S_a))
    fig, ax = plt.subplots(figsize=(8, 6))
    arrow(ax, (0, 0), (P, 0), BLUE)
    label(ax, f"P = {P:.0f} W", (P / 2, 60), BLUE, fontsize=12, ha="center")
    arrow(ax, (P, 0), (P, Q), RED)
    label(ax, f"Q = {fmt(Q, 0)} VAR", (P + 50, Q / 2), RED, fontsize=12, va="center")
    arrow(ax, (0, 0), (P, Q), GREEN)
    label(ax, f"|S| = {S_m:.0f} VA\nS = {S_m:.0f}" + ANG + fmt(S_a, 0) + DEG + " VA",
          (250, -950), GREEN, fontsize=12, bold=True)
    arc(ax, S_a, 0, 400, GREEN)
    label(ax, f"$\\theta$ = {fmt(S_a, 0)}{DEG}\npf = {math.cos(math.radians(S_a)):.3f}\nleading",
          (1250, -420), GREEN, fontsize=11)
    right_angle(ax, (P, 0), (-1, 0), (0, -1), 60)
    ax.set_xlim(-200, 2900)
    ax.set_ylim(-1400, 200)
    ax.set_xlabel("Real Power (W)")
    ax.set_ylabel("Reactive Power (VAR)")
    ax.set_title("Leading Power Triangle: Q < 0 (Illustrative)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def fig_a_5_3b():
    """Power-factor correction, Problem A.5.7."""
    S = 10000.0
    a_old = 25.0
    P = S * math.cos(math.radians(a_old))
    Q_old = S * math.sin(math.radians(a_old))
    a_new = math.degrees(math.acos(0.95))
    Q_new = P * math.tan(math.radians(a_new))
    QC = Q_old - Q_new
    S_new = P / 0.95
    fig, ax = plt.subplots(figsize=(9, 6.4))
    arrow(ax, (0, 0), (P, 0), BLUE)
    label(ax, f"P = {P:.0f} W (unchanged)", (P / 2, -330), BLUE, fontsize=11, ha="center")
    # before
    arrow(ax, (0, 0), (P, Q_old), GREEN)
    arrow(ax, (P, 0), (P, Q_old), RED)
    label(ax, f"Before: S = {S:.0f}" + ANG + f"{a_old:.0f}" + DEG + " VA\npf = 0.906 lagging",
          (600, 3700), GREEN, fontsize=10, ha="left")
    label(ax, f"$Q_{{old}}$ = {Q_old:.0f} VAR", (P, Q_old + 200), RED, fontsize=11, ha="center")
    # after
    arrow(ax, (0, 0), (P, Q_new), PURPLE)
    ax.plot([P, P], [0, Q_new], color=PURPLE, linewidth=2.5)
    label(ax, f"After: |S| = {S_new:.0f} VA\npf = 0.95 lagging", (6800, 650), PURPLE,
          fontsize=10, ha="center", box=True)
    label(ax, f"$Q_{{new}}$ = {Q_new:.0f} VAR", (P + 120, Q_new / 2 - 40), PURPLE, fontsize=11)
    # capacitor
    arrow(ax, (P + 60, Q_old), (P + 60, Q_new), ORANGE, lw=2.2)
    label(ax, f"$Q_C$ = {QC:.0f} VAR\n(capacitor)", (P + 220, (Q_old + Q_new) / 2 - 150),
          "darkorange", fontsize=11)
    arc(ax, 0, a_old, 2600, GREEN)
    arc(ax, 0, a_new, 3400, PURPLE)
    label(ax, f"{fmt(a_new)}{DEG}", (3500, 500), PURPLE, fontsize=10)
    ax.set_xlim(-300, 12200)
    ax.set_ylim(-700, 5000)
    ax.set_xlabel("Real Power (W)")
    ax.set_ylabel("Reactive Power (VAR)")
    ax.set_title("Power-Factor Correction: Before and After (Problem A.5.7)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


FIGURES = [
    ("A.1.2", "app_a_powers_of_j.png", fig_a_1_2),
    ("A.2.2", "app_a_arithmetic.png", fig_a_2_2),
    ("A.2.3", "app_a_conjugate.png", fig_a_2_3),
    ("A.3.1", "app_a_polar_form.png", fig_a_3_1),
    ("A.4.1", "app_a_rotating_phasor.png", fig_a_4_1),
    ("A.4.2", "app_a_peak_rms.png", fig_a_4_2),
    ("A.4.3", "app_a_phasor_addition.png", fig_a_4_3),
    ("A.4.4", "app_a_phasor_diagram.png", fig_a_4_4),
    ("A.5.1", "app_a_impedance_triangle.png", fig_a_5_1),
    ("A.5.2", "app_a_rc_phasor_diagram.png", fig_a_5_2),
    ("A.5.3", "app_a_power_triangle.png", fig_a_5_3),
    ("A.5.3a", "app_a_leading_power_triangle.png", fig_a_5_3a),
    ("A.5.3b", "app_a_pf_correction.png", fig_a_5_3b),
]
