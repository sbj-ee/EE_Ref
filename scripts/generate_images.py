"""Generate all PNG images for the EE-Book chapter and appendix examples."""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

IMG_DIR = os.path.join(os.path.dirname(__file__), "..", "images")
os.makedirs(IMG_DIR, exist_ok=True)

def save(fig, name):
    path = os.path.join(IMG_DIR, name)
    # 300 dpi: the press edition places figures at the 4.25 in text width of a
    # 6 x 9 trim, so 300 dpi there needs >= 1275 px of width. 150 dpi left 93 of
    # the 98 figures below the 300 dpi floor commercial printing expects.
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved {name}")


# ============================================================
# Chapter 1: Power Engineering
# ============================================================
print("Chapter 1: Power Engineering")

import matplotlib.patches as _c1p

# --- Drawing helpers for the Chapter 1 circuit and block diagrams ---
_C1_LW = 1.6


def _c1_wire(ax, pts, color="black", lw=_C1_LW, ls="-"):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls,
            solid_capstyle="round")


def _c1_resistor(ax, x0, x1, y, color="black", n=6, h=0.12):
    """Horizontal zigzag resistor from x0 to x1 at height y."""
    lead = (x1 - x0) * 0.15
    xs = [x0, x0 + lead]
    ys = [y, y]
    step = (x1 - x0 - 2 * lead) / (2 * n)
    for k in range(2 * n):
        xs.append(x0 + lead + step * (k + 1))
        ys.append(y + (h if k % 2 == 0 else -h) if k < 2 * n - 1 else y)
    xs.append(x1)
    ys.append(y)
    ax.plot(xs, ys, color=color, linewidth=_C1_LW)


def _c1_inductor(ax, x0, x1, y, color="black", n=4, r=None):
    """Horizontal inductor (semicircular loops) from x0 to x1."""
    lead = (x1 - x0) * 0.12
    w = (x1 - x0 - 2 * lead) / n
    r = w / 2 if r is None else r
    _c1_wire(ax, [(x0, y), (x0 + lead, y)], color)
    for k in range(n):
        cx = x0 + lead + w * (k + 0.5)
        th = np.linspace(np.pi, 0, 30)
        ax.plot(cx + (w / 2) * np.cos(th), y + r * np.sin(th),
                color=color, linewidth=_C1_LW)
    _c1_wire(ax, [(x1 - lead, y), (x1, y)], color)


def _c1_vcoil(ax, x, y0, y1, color="black", n=4, side=1):
    """Vertical winding (loops) from y0 to y1 at x."""
    h = (y1 - y0) / n
    for k in range(n):
        cy = y0 + h * (k + 0.5)
        th = np.linspace(-np.pi / 2, np.pi / 2, 30)
        ax.plot(x + side * (abs(h) / 2) * np.cos(th),
                cy + (h / 2) * np.sin(th), color=color, linewidth=_C1_LW)


def _c1_vcap(ax, x, y_top, y_bot, color="black", gap=0.07, w=0.18):
    """Vertical capacitor between y_top and y_bot centred at x."""
    ym = (y_top + y_bot) / 2
    _c1_wire(ax, [(x, y_top), (x, ym + gap / 2)], color)
    _c1_wire(ax, [(x, y_bot), (x, ym - gap / 2)], color)
    _c1_wire(ax, [(x - w, ym + gap / 2), (x + w, ym + gap / 2)], color,
             lw=2.2)
    _c1_wire(ax, [(x - w, ym - gap / 2), (x + w, ym - gap / 2)], color,
             lw=2.2)


def _c1_ground(ax, x, y, s=0.15, color="black"):
    for k, f in enumerate([1.0, 0.65, 0.3]):
        _c1_wire(ax, [(x - s * f, y - k * 0.06), (x + s * f, y - k * 0.06)],
                 color)


def _c1_terminal(ax, x, y, color="black"):
    ax.plot(x, y, "o", markersize=6, markerfacecolor="white",
            markeredgecolor=color, zorder=5)


def _c1_dot(ax, x, y, color="black"):
    ax.plot(x, y, "o", markersize=5, color=color, zorder=5)


def _c1_breaker(ax, x, y, s=0.16, color="black", fc="white", lw=_C1_LW):
    ax.add_patch(_c1p.Rectangle((x - s / 2, y - s / 2), s, s,
                                facecolor=fc, edgecolor=color,
                                linewidth=lw, zorder=4))


def _c1_box(ax, x, y, w, h, text, fc="#DDEEFF", ec="#2266CC", fs=10,
            weight="normal", tc="black"):
    ax.add_patch(_c1p.FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                     boxstyle="round,pad=0.02",
                                     facecolor=fc, edgecolor=ec,
                                     linewidth=1.5, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs,
            fontweight=weight, color=tc, zorder=4)


def _c1_arrow(ax, p0, p1, color="black", lw=1.8, style="-|>", ms=12):
    ax.annotate("", xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle=style, color=color, linewidth=lw,
                                mutation_scale=ms, shrinkA=0, shrinkB=0))


def _c1_phasor(ax, z0, z1, color, label=None, lw=2.2, off=(0, 0),
               fs=10, ha="center", va="center"):
    _c1_arrow(ax, (z0.real, z0.imag), (z1.real, z1.imag), color=color,
              lw=lw, ms=14)
    if label:
        zm = (z0 + z1) / 2
        ax.text(zm.real + off[0], zm.imag + off[1], label, color=color,
                fontsize=fs, ha=ha, va=va, fontweight="bold")


def _c1_blank(ax):
    ax.set_aspect("equal")
    ax.axis("off")


# --- 1.1 U.S. Electricity Generation by Source ---
# EIA Electric Power Annual 2025 (released Oct 21, 2026), Tables 3.1.A and
# 3.1.B, 2025 annual totals, utility-scale facilities, million kWh. These are
# exactly the values in the Chapter 1 table. Petroleum = liquids + coke;
# Biomass - Waste = landfill gas + biogenic MSW + other waste biomass;
# Solar = utility-scale PV + solar thermal (small-scale PV excluded).
sources = [
    "Natural Gas",
    "Coal",
    "Nuclear",
    "Wind",
    "Conv. Hydro",
    "Solar (utility-scale)",
    "Biomass — Wood",
    "Petroleum",
    "Biomass — Waste",
    "Geothermal",
    "Other Gases",
    "Pumped Storage",
]
values = np.array([
    1_811_004,
    734_928,
    785_304,
    461_577,
    241_303,
    300_303,
    31_179,
    19_245,
    14_113,
    15_628,
    9_528,
    -5_362,
])

colors = [
    "#CC3333",   # Natural Gas — fossil
    "#992222",   # Coal — fossil
    "#E68A00",   # Nuclear — orange
    "#33AA33",   # Wind — renewable
    "#2288CC",   # Conv. Hydro — renewable (blue-green)
    "#FFB833",   # Solar — renewable (golden)
    "#558833",   # Biomass Wood — renewable
    "#DD5555",   # Petroleum — fossil
    "#668844",   # Biomass Waste — renewable
    "#44AA88",   # Geothermal — renewable
    "#EE7777",   # Other Gases — fossil
    "#5599BB",   # Pumped Storage — hydro
]

order = np.argsort(values)
sorted_sources = [sources[i] for i in order]
sorted_values = values[order]
sorted_colors = [colors[i] for i in order]

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(range(len(sorted_sources)), sorted_values / 1000,
                color=sorted_colors, edgecolor="white", linewidth=0.5)

ax.set_yticks(range(len(sorted_sources)))
ax.set_yticklabels(sorted_sources, fontsize=9)
ax.set_xlabel("Net Generation (TWh)")
ax.set_title("2025 U.S. Electricity Net Generation by Source "
             "(utility-scale; EIA Electric Power Annual)")
ax.grid(True, axis="x", alpha=0.3)

for i, (val, bar) in enumerate(zip(sorted_values, bars)):
    if val >= 0:
        ax.text(val / 1000 + 15, i, f"{val/1000:,.0f}", va="center", fontsize=8)
    else:
        ax.text(val / 1000 - 15, i, f"{val/1000:,.0f}", va="center", fontsize=8,
                 ha="right")

legend_elements = [
    Patch(facecolor="#CC3333", label="Fossil fuels (reds)"),
    Patch(facecolor="#E68A00", label="Nuclear (orange)"),
    Patch(facecolor="#33AA33", label="Wind and biomass (greens)"),
    Patch(facecolor="#2288CC", label="Hydro and pumped storage (blues)"),
    Patch(facecolor="#FFB833", label="Solar (gold)"),
    Patch(facecolor="#44AA88", label="Geothermal (teal)"),
]
ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

ax.set_xlim(-100, 2000)
fig.tight_layout()
save(fig, "ch01_energy_mix.png")

# --- 1.2.1.1 Short-line model and Example 1.2.1.1 phasor diagram ---
# Z = 60 km x (0.15 + j0.40) = 9.0 + j24.0 ohm; V_R = 69,000 V at 0 deg;
# I_R = 144.93 A at -31.79 deg (0.85 lagging).
Z_sl = complex(9.0, 24.0)
V_R = 69_000.0
I_R = 10e6 / V_R * np.exp(-1j * np.arccos(0.85))
V_S = V_R + I_R * Z_sl

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 5.4),
                                 gridspec_kw={"width_ratios": [1, 1]})
_c1_blank(ax_a)
_c1_terminal(ax_a, 0, 1)
_c1_terminal(ax_a, 0, 0)
_c1_terminal(ax_a, 6, 1)
_c1_terminal(ax_a, 6, 0)
_c1_wire(ax_a, [(0, 1), (1, 1)])
_c1_resistor(ax_a, 1, 2.8, 1)
_c1_inductor(ax_a, 2.8, 4.8, 1)
_c1_wire(ax_a, [(4.8, 1), (6, 1)])
_c1_wire(ax_a, [(0, 0), (6, 0)])
_c1_arrow(ax_a, (0.25, 1.25), (0.85, 1.25), color="#CC4444")
ax_a.text(0.55, 1.38, "I = I$_R$", color="#CC4444", ha="center", fontsize=10)
ax_a.text(1.9, 1.33, "R = 9.0 Ω", ha="center", fontsize=10)
ax_a.text(3.8, 1.43, "jX$_L$ = j24.0 Ω", ha="center", fontsize=10)
ax_a.text(-0.25, 0.5, "V$_S$", ha="right", va="center", fontsize=12,
          color="#2266CC", fontweight="bold")
ax_a.text(6.25, 0.5, "V$_R$", ha="left", va="center", fontsize=12,
          color="#33AA33", fontweight="bold")
ax_a.text(0, 0.62, "+\n\n−", ha="center", va="center", fontsize=11)
ax_a.text(6, 0.62, "+\n\n−", ha="center", va="center", fontsize=11)
ax_a.text(3, -0.45, "Sending end            Short line (< 80 km): series Z only"
          "            Receiving end", ha="center", fontsize=9, color="dimgray")
ax_a.text(3, -0.85, "Z = 60 km × (0.15 + j0.40) Ω/km = 9.0 + j24.0 Ω;   "
          "V$_S$ = V$_R$ + I$_R$Z", ha="center", fontsize=10)
ax_a.set_xlim(-0.9, 6.9)
ax_a.set_ylim(-1.1, 1.8)
ax_a.set_title("(a) Short-line series model")

# Phasor diagram: the I_R Z drop is magnified 10x so it is visible next to
# V_R; every label carries the true (unscaled) value.
k = 10.0
o = 0j
vr = complex(V_R, 0) / 1000
ir_drop = I_R * Z_sl.real / 1000 * k
ix_drop = I_R * 1j * Z_sl.imag / 1000 * k
vs_draw = vr + ir_drop + ix_drop
_c1_phasor(ax_b, o, vr, "#33AA33")
ax_b.text(vr.real * 0.55, 1.2, f"V$_R$ = {V_R:,.0f}∠0° V", color="#33AA33",
          ha="center", fontsize=10, fontweight="bold")
_c1_phasor(ax_b, vr, vr + ir_drop, "#E68A00")
ax_b.text((vr + ir_drop).real + 1.0, (vr + ir_drop).imag - 1.0,
          f"I$_R$R = {abs(I_R) * Z_sl.real:,.0f} V", color="#E68A00",
          fontsize=9, fontweight="bold", va="top")
_c1_phasor(ax_b, vr + ir_drop, vs_draw, "#992299")
ax_b.text((vr + ir_drop + ix_drop / 2).real + 1.5,
          (vr + ir_drop + ix_drop / 2).imag,
          f"jI$_R$X$_L$ = {abs(I_R) * Z_sl.imag:,.0f} V\n"
          f"(|I$_R$Z| = {abs(I_R * Z_sl):,.1f} V)", color="#992299",
          fontsize=9, fontweight="bold", va="center")
_c1_phasor(ax_b, o, vs_draw, "#2266CC")
ax_b.text(vs_draw.real * 0.42, vs_draw.imag * 0.42 + 3.5,
          f"V$_S$ = {abs(V_S):,.1f}∠{np.degrees(np.angle(V_S)):.2f}° V",
          color="#2266CC", fontsize=10, fontweight="bold", ha="center",
          rotation=np.degrees(np.arctan2(vs_draw.imag, vs_draw.real)))
ir_draw = I_R / abs(I_R) * 30
_c1_phasor(ax_b, o, ir_draw, "#CC4444")
ax_b.text(ir_draw.real + 1.5, ir_draw.imag,
          f"I$_R$ = {abs(I_R):.2f}∠{np.degrees(np.angle(I_R)):.2f}° A",
          color="#CC4444", fontsize=10, fontweight="bold", va="center")
th = np.linspace(np.angle(I_R), 0, 30)
ax_b.plot(12 * np.cos(th), 12 * np.sin(th), "k-", linewidth=0.8)
ax_b.text(13.5, -4.5, "θ = 31.79°", fontsize=9)
ax_b.set_xlim(-3, 125)
ax_b.set_ylim(-26, 30)
ax_b.set_aspect("equal")
ax_b.axis("off")
ax_b.set_title("(b) Example 1.2.1.1 phasors (I$_R$Z drop drawn at 10× scale)")
ax_b.text(60, -24, f"VR% = ({abs(V_S):,.1f} − 69,000) / 69,000 × 100 = "
          f"{(abs(V_S) - V_R) / V_R * 100:.2f}%", ha="center", fontsize=10)
fig.tight_layout()
save(fig, "ch01_short_line_phasor.png")

# --- 1.2.1.2 Nominal pi and T equivalent circuits (Example 1.2.1.2) ---
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 4.4))
for ax, kind in ((ax_a, "pi"), (ax_b, "T")):
    _c1_blank(ax)
    for x in (0, 7):
        _c1_terminal(ax, x, 2)
        _c1_terminal(ax, x, 0)
    _c1_wire(ax, [(0, 0), (7, 0)])
    if kind == "pi":
        _c1_wire(ax, [(0, 2), (2.2, 2)])
        _c1_resistor(ax, 2.2, 3.5, 2)
        _c1_inductor(ax, 3.5, 4.8, 2)
        _c1_wire(ax, [(4.8, 2), (7, 2)])
        ax.text(3.5, 2.45, "Z = 10 + j90 Ω", ha="center", fontsize=10)
        for x, dx, ha in ((1.2, 0.3, "left"), (5.8, -0.3, "right")):
            _c1_dot(ax, x, 2)
            _c1_dot(ax, x, 0)
            _c1_vcap(ax, x, 2, 0)
            ax.text(x + dx, 1.0, "Y/2 =\nj3.4 × 10⁻⁴ S", ha=ha,
                    va="center", fontsize=9)
        ax.set_title("(a) Nominal π: half the shunt admittance at each end")
        ax.text(3.5, -0.75, "A = D = 1 + YZ/2 = 0.9694∠0.20°    B = Z = "
                "90.55∠83.66° Ω\nC = Y(1 + YZ/4) ≈ 6.696 × 10⁻⁴∠90.1° S",
                ha="center", va="top", fontsize=10)
    else:
        _c1_wire(ax, [(0, 2), (0.5, 2)])
        _c1_resistor(ax, 0.5, 1.6, 2)
        _c1_inductor(ax, 1.6, 2.9, 2)
        _c1_wire(ax, [(2.9, 2), (4.1, 2)])
        _c1_resistor(ax, 4.1, 5.2, 2)
        _c1_inductor(ax, 5.2, 6.5, 2)
        _c1_wire(ax, [(6.5, 2), (7, 2)])
        ax.text(1.7, 2.45, "Z/2 = 5 + j45 Ω", ha="center", fontsize=10)
        ax.text(5.3, 2.45, "Z/2 = 5 + j45 Ω", ha="center", fontsize=10)
        _c1_dot(ax, 3.5, 2)
        _c1_dot(ax, 3.5, 0)
        _c1_vcap(ax, 3.5, 2, 0)
        ax.text(3.8, 1.0, "Y = j6.8 × 10⁻⁴ S", ha="left", va="center",
                fontsize=9)
        ax.set_title("(b) Nominal T: all shunt admittance at the midpoint")
        ax.text(3.5, -0.75, "Same line: z = 0.05 + j0.45 Ω/km, "
                "y = j3.4 × 10⁻⁶ S/km, 200 km\n(Example 1.2.1.2 uses the π model)",
                ha="center", va="top", fontsize=10)
    ax.text(-0.3, 1.0, "V$_S$", ha="right", va="center", fontsize=12,
            color="#2266CC", fontweight="bold")
    ax.text(7.3, 1.0, "V$_R$", ha="left", va="center", fontsize=12,
            color="#33AA33", fontweight="bold")
    ax.set_xlim(-1, 8)
    ax.set_ylim(-1.9, 2.9)
fig.tight_layout()
save(fig, "ch01_pi_t_models.png")

# --- 1.2.2 Cable charging current vs length (Example 1.2.2) ---
f_c, C_km, V_ll, I_rate = 60, 0.23e-6, 230_000, 800
V_ln = V_ll / np.sqrt(3)
I_per_km = 2 * np.pi * f_c * C_km * V_ln            # 11.52 A/km
L_crit = I_rate / I_per_km                          # 69.4 km
L = np.linspace(0, L_crit, 400)
I_ch = I_per_km * L
I_ld = np.sqrt(np.maximum(I_rate**2 - I_ch**2, 0))
cap_red = (1 - I_ld / I_rate) * 100

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 5))
ax_a.plot(L, I_ch, color="#CC4444", linewidth=2,
          label="Charging current I$_{ch}$ = 2πfCV$_{LN}$")
ax_a.plot(L, I_ld, color="#2266CC", linewidth=2,
          label="Remaining load ampacity √(800² − I$_{ch}$²)")
ax_a.axhline(I_rate, color="gray", linestyle="--", linewidth=1)
ax_a.text(2, I_rate + 15, "Cable ampacity 800 A", fontsize=9, color="gray")
for Lm in (25, 50):
    ic = I_per_km * Lm
    il = np.sqrt(I_rate**2 - ic**2)
    ax_a.plot([Lm, Lm], [ic, il], "ko", markersize=6, zorder=5)
    ax_a.axvline(Lm, color="black", linestyle=":", linewidth=0.8)
    ax_a.annotate(f"{Lm} km: I$_{{ch}}$ = {ic:.0f} A", xy=(Lm, ic),
                  xytext=(Lm - 1.5, ic + 45), fontsize=9, color="#CC4444",
                  ha="right")
    ax_a.annotate(f"I$_{{load}}$ = {il:.0f} A", xy=(Lm, il),
                  xytext=(Lm + 1.5, il - 55), fontsize=9, color="#2266CC")
ax_a.axvline(L_crit, color="#CC4444", linestyle="--", linewidth=1)
ax_a.text(L_crit + 0.8, 250, f"{L_crit:.1f} km:\ncharging\nuses all\n800 A",
          ha="left", fontsize=9, color="#CC4444")
ax_a.set_xlabel("Cable length (km)")
ax_a.set_ylabel("Current per phase (A)")
ax_a.set_title("230 kV XLPE cable, C = 0.23 μF/km: currents vs length")
ax_a.legend(fontsize=9, loc="lower left")
ax_a.grid(True, alpha=0.3)
ax_a.set_xlim(0, 80)
ax_a.set_ylim(0, 900)

ax_b.plot(L, cap_red, color="#E68A00", linewidth=2)
for Lm in (25, 50):
    ic = I_per_km * Lm
    red = (1 - np.sqrt(I_rate**2 - ic**2) / I_rate) * 100
    ax_b.plot(Lm, red, "ko", markersize=6, zorder=5)
    ax_b.annotate(f"{Lm} km: {red:.0f}% reduction", xy=(Lm, red),
                  xytext=(Lm - 22, red + 12), fontsize=10,
                  arrowprops=dict(arrowstyle="->", color="black"))
ax_b.set_xlabel("Cable length (km)")
ax_b.set_ylabel("Transfer capacity lost to charging (%)")
ax_b.set_title("Capacity reduction vs length (319 MVA at 800 A)")
ax_b.grid(True, alpha=0.3)
ax_b.set_xlim(0, 75)
ax_b.set_ylim(0, 105)
fig.tight_layout()
save(fig, "ch01_cable_charging.png")

# --- 1.3.1.2 Autotransformer winding currents (Example 1.3.1.2) ---
S_auto, V1_at, V2_at = 100e6, 230e3, 115e3
I_src = S_auto / V1_at          # 434.8 A (series winding)
I_lod = S_auto / V2_at          # 869.6 A
I_com = I_lod - I_src           # 434.8 A (common winding)

fig, ax = plt.subplots(figsize=(9, 6.2))
_c1_blank(ax)
xw = 3.0
_c1_terminal(ax, 0, 6)
_c1_terminal(ax, 0, 0)
_c1_terminal(ax, 7, 3)
_c1_terminal(ax, 7, 0)
_c1_wire(ax, [(0, 6), (xw, 6), (xw, 5.6)])
_c1_vcoil(ax, xw, 5.6, 3.4, color="#CC4444", n=4)
_c1_wire(ax, [(xw, 3.4), (xw, 3.0)])
_c1_dot(ax, xw, 3.0)
_c1_wire(ax, [(xw, 3.0), (7, 3.0)])
_c1_wire(ax, [(xw, 3.0), (xw, 2.6)])
_c1_vcoil(ax, xw, 2.6, 0.4, color="#2266CC", n=4)
_c1_wire(ax, [(xw, 0.4), (xw, 0)])
_c1_dot(ax, xw, 0)
_c1_wire(ax, [(0, 0), (7, 0)])
_c1_ground(ax, xw, -0.25)
_c1_wire(ax, [(xw, 0), (xw, -0.25)])
# winding labels
ax.text(xw + 0.75, 4.5, f"Series winding\n(HV terminal → tap)\n"
        f"I$_{{series}}$ = I$_{{source}}$ = {I_src:.1f} A",
        color="#CC4444", fontsize=10, va="center")
ax.text(xw + 0.75, 1.5, f"Common winding\n(tap → neutral)\n"
        f"I$_{{common}}$ = I$_{{load}}$ − I$_{{source}}$ = {I_com:.1f} A",
        color="#2266CC", fontsize=10, va="center")
# current arrows
_c1_arrow(ax, (0.6, 6.25), (2.2, 6.25), color="#CC4444")
ax.text(1.4, 6.45, f"I$_{{source}}$ = {I_src:.1f} A", color="#CC4444",
        ha="center", fontsize=10)
_c1_arrow(ax, (4.8, 3.25), (6.4, 3.25), color="#33AA33")
ax.text(5.6, 3.45, f"I$_{{load}}$ = {I_lod:.1f} A", color="#33AA33",
        ha="center", fontsize=10)
_c1_arrow(ax, (xw - 0.45, 2.5), (xw - 0.45, 0.6), color="#2266CC")
ax.text(-0.3, 3.0, "V₁ = 230 kV", ha="right", va="center", fontsize=11,
        fontweight="bold")
ax.text(7.3, 1.5, "V₂ = 115 kV\nload", ha="left", va="center", fontsize=11,
        fontweight="bold")
ax.text(xw - 0.2, 3.2, "tap", ha="right", fontsize=9, color="dimgray")
ax.text(3.5, -1.0, "S$_{auto}$ = 100 MVA, a = 2:1;   S$_{transformed}$ = "
        "100 × (1 − 1/2) = 50 MVA;   power advantage = 2.0",
        ha="center", fontsize=10)
ax.set_xlim(-2.2, 9.2)
ax.set_ylim(-1.4, 7.0)
ax.set_title("Single-phase autotransformer winding currents (Example 1.3.1.2)")
fig.tight_layout()
save(fig, "ch01_autotransformer.png")

# --- 1.3.1.4 Line-drop-compensator phasor diagram (Example 1.3.1.4) ---
I_sec = 3.75 * np.exp(-1j * np.arccos(0.90))      # 3.375 - j1.635 A
R_ldc, X_ldc = 3.0, 9.0
V_ir = I_sec * R_ldc
V_ix = I_sec * 1j * X_ldc
V_drop = V_ir + V_ix                              # 24.84 + j25.47 V
V_lc = 120.0

fig, ax = plt.subplots(figsize=(11, 5.6))
o = 0j
_c1_phasor(ax, o, V_lc + 0j, "#33AA33")
ax.text(60, -4, "V$_{load\\ center}$ = 120∠0° V (120 V base)",
        color="#33AA33", ha="center", fontsize=10, fontweight="bold")
_c1_phasor(ax, V_lc + 0j, V_lc + V_ir, "#E68A00")
ax.text((V_lc + V_ir / 2).real + 0.5, (V_lc + V_ir / 2).imag - 3.5,
        f"I·R = {abs(V_ir):.2f} V", color="#E68A00", fontsize=9,
        fontweight="bold")
_c1_phasor(ax, V_lc + V_ir, V_lc + V_drop, "#992299")
ax.text((V_lc + V_ir + V_ix / 2).real - 15, (V_lc + V_ir + V_ix / 2).imag,
        f"jI·X = {abs(V_ix):.2f} V", color="#992299", fontsize=9,
        fontweight="bold")
v_reg = V_lc + V_drop
_c1_phasor(ax, o, v_reg, "#2266CC")
ax.text(v_reg.real * 0.5 - 6, v_reg.imag * 0.5 + 4,
        f"|V$_{{lc}}$ + V$_{{drop}}$| = {abs(v_reg):.1f} V", color="#2266CC",
        fontsize=10, fontweight="bold", ha="center")
# projections of V_drop
_c1_wire(ax, [(v_reg.real, v_reg.imag), (v_reg.real, 0)], color="gray",
         lw=1, ls="--")
_c1_arrow(ax, (V_lc, -9), (v_reg.real, -9), color="#CC4444", style="<|-|>")
ax.text((V_lc + v_reg.real) / 2, -13.5,
        f"Re(V$_{{drop}}$) = {V_drop.real:.2f} V = boost", color="#CC4444",
        ha="center", fontsize=10, fontweight="bold")
_c1_arrow(ax, (v_reg.real + 4, 0), (v_reg.real + 4, v_reg.imag),
          color="dimgray", style="<|-|>")
ax.text(v_reg.real + 5.5, v_reg.imag / 2,
        f"Im(V$_{{drop}}$) = {V_drop.imag:.2f} V\n(quadrature: rotates,\n"
        "changes magnitude\nonly to 2nd order)", color="dimgray", fontsize=9,
        va="center")
i_draw = I_sec / abs(I_sec) * 40
_c1_phasor(ax, o, i_draw, "#CC4444", lw=1.8)
ax.text(i_draw.real + 1, i_draw.imag - 3,
        "I$_{sec}$ = 3.75∠−25.84° A", color="#CC4444", fontsize=9)
ax.text(2, 30, f"V$_{{drop}}$ = I$_{{sec}}$(R + jX) = (3.375 − j1.635)(3.0 + j9.0)"
        f"\n          = {V_drop.real:.2f} + j{V_drop.imag:.2f} V   "
        f"(|V$_{{drop}}$| = {abs(V_drop):.1f} V)\n"
        f"V$_{{reg}}$ = 120 + {V_drop.real:.2f} = {V_lc + V_drop.real:.2f} V → "
        f"{(V_lc + V_drop.real) / 120 * 7200:,.0f} V primary",
        fontsize=10, va="top")
ax.set_xlim(-5, 185)
ax.set_ylim(-26, 34)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("Line-drop compensator phasors at 150 A, 0.90 PF lagging "
             "(Example 1.3.1.4)")
fig.tight_layout()
save(fig, "ch01_ldc_phasor.png")

# --- 1.3.1.7 Substation bus arrangements ---
fig, axs = plt.subplots(2, 2, figsize=(13, 9.5))
BUS = dict(color="#2266CC", lw=4)


def _c1_line_out(ax, x, y, label=None, down=True):
    y2 = y - 0.5 if down else y + 0.5
    _c1_wire(ax, [(x, y), (x, y2)])
    _c1_arrow(ax, (x, y2), (x, y2 - 0.25 if down else y2 + 0.25))
    if label:
        ax.text(x, y2 - 0.4 if down else y2 + 0.4, label, ha="center",
                va="top" if down else "bottom", fontsize=9)


# (a) single bus
ax = axs[0, 0]
_c1_blank(ax)
_c1_wire(ax, [(0, 3), (6, 3)], color=BUS["color"], lw=BUS["lw"])
ax.text(6.1, 3, "Bus", va="center", fontsize=9, color="#2266CC")
_c1_wire(ax, [(3, 3), (3, 4.2)])
_c1_breaker(ax, 3, 3.7)
ax.text(3.25, 4.2, "Source / transformer", fontsize=9, va="bottom")
for i, x in enumerate([1, 2.33, 3.67, 5]):
    _c1_wire(ax, [(x, 3), (x, 1.8)])
    _c1_breaker(ax, x, 2.4)
    _c1_line_out(ax, x, 1.8, f"Line {i + 1}")
ax.text(3, 0.2, "One breaker per circuit; a bus fault or bus\nmaintenance "
        "takes every circuit out", ha="center", fontsize=9, va="top")
ax.set_xlim(-0.5, 7)
ax.set_ylim(-0.8, 4.8)
ax.set_title("(a) Single bus")

# (b) main and transfer
ax = axs[0, 1]
_c1_blank(ax)
_c1_wire(ax, [(0, 3.5), (6, 3.5)], color=BUS["color"], lw=BUS["lw"])
_c1_wire(ax, [(0, 1.2), (6, 1.2)], color="#E68A00", lw=BUS["lw"])
ax.text(6.1, 3.5, "Main bus", va="center", fontsize=9, color="#2266CC")
ax.text(6.1, 1.2, "Transfer bus", va="center", fontsize=9, color="#E68A00")
for i, x in enumerate([1.3, 2.8, 4.3]):
    _c1_wire(ax, [(x, 3.5), (x, 2.1)])
    _c1_breaker(ax, x, 2.8)
    _c1_dot(ax, x, 2.1)
    _c1_wire(ax, [(x, 2.1), (x + 0.6, 2.1)])
    _c1_arrow(ax, (x + 0.6, 2.1), (x + 0.85, 2.1))
    ax.text(x + 0.9, 2.1, f"Line {i + 1}", va="center", fontsize=9)
    _c1_wire(ax, [(x, 2.1), (x, 1.2)], ls="--")
_c1_wire(ax, [(0.4, 3.5), (0.4, 1.2)])
_c1_breaker(ax, 0.4, 2.35, fc="#FFE4B5")
ax.text(0.55, 2.35, "tie", fontsize=8, va="center")
ax.text(3, 0.6, "Dashed = normally open bypass switch: any line breaker can\n"
        "be maintained while the tie breaker protects that line",
        ha="center", fontsize=9, va="top")
ax.set_xlim(-0.5, 7.4)
ax.set_ylim(-0.6, 4.3)
ax.set_title("(b) Main and transfer bus")

# (c) ring bus
ax = axs[1, 0]
_c1_blank(ax)
cx, cy, rr = 3, 2.2, 1.5
th = np.linspace(0, 2 * np.pi, 200)
ax.plot(cx + rr * np.cos(th), cy + rr * np.sin(th), color="#2266CC",
        linewidth=3)
for k in range(4):
    a = np.pi / 4 + k * np.pi / 2
    _c1_breaker(ax, cx + rr * np.cos(a), cy + rr * np.sin(a), s=0.24)
    b = k * np.pi / 2
    x0, y0 = cx + rr * np.cos(b), cy + rr * np.sin(b)
    x1, y1 = cx + (rr + 0.7) * np.cos(b), cy + (rr + 0.7) * np.sin(b)
    _c1_dot(ax, x0, y0)
    _c1_wire(ax, [(x0, y0), (x1, y1)])
    ax.text(cx + (rr + 1.05) * np.cos(b), cy + (rr + 1.05) * np.sin(b),
            f"Line {k + 1}", ha="center", va="center", fontsize=9)
ax.text(3, -0.75, "Each circuit sits between two breakers; one breaker can\n"
        "be opened for maintenance without losing any circuit",
        ha="center", fontsize=9, va="top")
ax.set_xlim(0, 6)
ax.set_ylim(-1.6, 5.2)
ax.set_title("(c) Ring bus (four breakers, four circuits)")

# (d) breaker-and-a-half, three bays (Example 1.3.1.7)
ax = axs[1, 1]
_c1_blank(ax)
_c1_wire(ax, [(0.3, 4.4), (6.0, 4.4)], color="#2266CC", lw=BUS["lw"])
_c1_wire(ax, [(0.3, 0.4), (6.0, 0.4)], color="#2266CC", lw=BUS["lw"])
ax.text(6.1, 4.4, "Bus 1", va="center", fontsize=9, color="#2266CC")
ax.text(6.1, 0.4, "Bus 2", va="center", fontsize=9, color="#2266CC")
circ = 1
for bay, x in enumerate([1.2, 3.1, 5.0]):
    _c1_wire(ax, [(x, 4.4), (x, 0.4)])
    for j, yb in enumerate([3.7, 2.4, 1.1]):
        failed = (bay == 1 and j == 0)
        _c1_breaker(ax, x, yb, s=0.26,
                    fc="#FFCCCC" if failed else "white",
                    color="#CC4444" if failed else "black",
                    lw=2.2 if failed else _C1_LW)
        if failed:
            ax.plot([x - 0.2, x + 0.2], [yb - 0.2, yb + 0.2], color="#CC4444",
                    linewidth=2)
            ax.text(x - 0.25, yb, "out", color="#CC4444", ha="right",
                    va="center", fontsize=8, fontweight="bold")
    for yn in (3.05, 1.75):
        _c1_dot(ax, x, yn)
        _c1_wire(ax, [(x, yn), (x + 0.55, yn)])
        _c1_arrow(ax, (x + 0.55, yn), (x + 0.8, yn))
        ax.text(x + 0.85, yn, f"C{circ}", va="center", fontsize=9)
        circ += 1
    ax.text(x, -0.05, f"Bay {bay + 1}", ha="center", va="top", fontsize=9)
ax.text(3.1, -0.55, "9 breakers, 6 circuits: 1.5 breakers per circuit. With "
        "the red breaker out, C3 is fed\nfrom Bus 2 through the middle "
        "breaker and C4 directly from Bus 2: no circuit is lost,\nbut C3 and "
        "C4 each run on a single path", ha="center", va="top", fontsize=9)
ax.set_xlim(0, 7)
ax.set_ylim(-1.5, 4.9)
ax.set_title("(d) Breaker-and-a-half (Example 1.3.1.7: three bays)")
fig.tight_layout()
save(fig, "ch01_bus_arrangements.png")

# --- 1.3.4 Wye and delta connections and phasors ---
fig, axs = plt.subplots(2, 2, figsize=(12, 10.5))
abc_col = {"A": "#CC4444", "B": "#33AA33", "C": "#2266CC"}
ang = {"A": 90, "B": -30, "C": 210}

# (a) wye connection
ax = axs[0, 0]
_c1_blank(ax)
n0 = np.array([0.0, 0.0])
for ph in "ABC":
    u = np.array([np.cos(np.radians(ang[ph])), np.sin(np.radians(ang[ph]))])
    p0, p1 = n0 + 0.25 * u, n0 + 1.45 * u
    _c1_wire(ax, [tuple(n0), tuple(p0)])
    seg = np.linspace(0, 1, 120)
    perp = np.array([-u[1], u[0]])
    pts = p0[None, :] + (p1 - p0)[None, :] * seg[:, None] + \
        0.09 * np.sin(seg * 8 * np.pi)[:, None] * perp[None, :]
    ax.plot(pts[:, 0], pts[:, 1], color=abc_col[ph], linewidth=_C1_LW)
    p2 = n0 + 2.1 * u
    _c1_wire(ax, [tuple(p1), tuple(p2)])
    _c1_terminal(ax, *p2)
    ax.text(*(n0 + 2.4 * u), ph, ha="center", va="center", fontsize=12,
            fontweight="bold", color=abc_col[ph])
_c1_dot(ax, 0, 0)
_c1_wire(ax, [(0, 0), (0, -0.9)], ls="--")
_c1_ground(ax, 0, -0.9)
ax.text(0.15, -0.55, "N", fontsize=11, fontweight="bold")
ax.text(0, -1.75, "V$_{LL}$ = √3 V$_{LN}$,  I$_L$ = I$_{phase}$\n"
        "Ex 1.3.4.1: 480Y/277 V, I$_L$ = 200.5 A, I$_N$ = 0 (balanced)",
        ha="center", va="top", fontsize=10)
ax.set_xlim(-2.8, 2.8)
ax.set_ylim(-2.8, 2.7)
ax.set_title("(a) Wye (star) connection")

# (b) wye phasors: V_AN, V_BN, V_CN = 277 V; V_AB = 480 V leading V_AN by 30
ax = axs[0, 1]
_c1_blank(ax)
s = 1 / 277
V = {ph: 277 * np.exp(1j * np.radians(ang[ph])) for ph in "ABC"}
for ph in "ABC":
    _c1_phasor(ax, 0j, V[ph] * s, abc_col[ph])
    ax.text((V[ph] * s * 1.12).real, (V[ph] * s * 1.12).imag,
            f"V$_{{{ph}N}}$", ha="center", va="center", fontsize=11,
            color=abc_col[ph], fontweight="bold")
V_AB = V["A"] - V["B"]
_c1_phasor(ax, V["B"] * s, V["A"] * s, "black", lw=1.8)
_c1_phasor(ax, 0j, V_AB * s, "#992299", lw=2.4)
ax.text((V_AB * s).real * 1.08 + 0.15, (V_AB * s).imag * 1.08,
        f"V$_{{AB}}$ = V$_{{AN}}$ − V$_{{BN}}$\n= {abs(V_AB):.0f}∠"
        f"{np.degrees(np.angle(V_AB)) - 90:+.0f}° rel. V$_{{AN}}$",
        color="#992299", fontsize=10, ha="left", va="bottom")
th = np.linspace(np.radians(90), np.radians(120), 20)
ax.plot(0.45 * np.cos(th), 0.45 * np.sin(th), "k-", linewidth=0.8)
ax.text(-0.22, 0.58, "30°", fontsize=9, ha="center")
ax.text(0, -1.55, "|V$_{AB}$| = √3 × 277 = 480 V; V$_{LL}$ leads V$_{LN}$ "
        "by 30°", ha="center", va="top", fontsize=10)
ax.set_xlim(-2.0, 2.4)
ax.set_ylim(-2.0, 2.1)
ax.set_title("(b) Wye voltage phasors")

# (c) delta connection
ax = axs[1, 0]
_c1_blank(ax)
P = {ph: 1.4 * np.array([np.cos(np.radians(ang[ph])),
                          np.sin(np.radians(ang[ph]))]) for ph in "ABC"}
pairs = [("A", "B"), ("B", "C"), ("C", "A")]
wcol = ["#E68A00", "#558833", "#992299"]
for (p, q), c in zip(pairs, wcol):
    a_, b_ = P[p], P[q]
    d = b_ - a_
    perp = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    seg = np.linspace(0.2, 0.8, 120)
    pts = a_[None, :] + d[None, :] * seg[:, None] + \
        0.08 * np.sin((seg - 0.2) / 0.6 * 8 * np.pi)[:, None] * perp[None, :]
    _c1_wire(ax, [tuple(a_), tuple(a_ + 0.2 * d)])
    _c1_wire(ax, [tuple(a_ + 0.8 * d), tuple(b_)])
    ax.plot(pts[:, 0], pts[:, 1], color=c, linewidth=_C1_LW)
for ph in "ABC":
    _c1_dot(ax, *P[ph])
    u = P[ph] / np.linalg.norm(P[ph])
    _c1_wire(ax, [tuple(P[ph]), tuple(P[ph] + 0.8 * u)])
    _c1_terminal(ax, *(P[ph] + 0.8 * u))
    ax.text(*(P[ph] + 1.1 * u), ph, ha="center", va="center", fontsize=12,
            fontweight="bold", color=abc_col[ph])
ax.text(0, -1.75, "V$_{LL}$ = V$_{phase}$,  I$_L$ = √3 I$_{phase}$; no neutral\n"
        "Ex 1.3.4.2: 480 V motor, I$_L$ = 80 A, I$_{phase}$ = 46.2 A",
        ha="center", va="top", fontsize=10)
ax.set_xlim(-2.8, 2.8)
ax.set_ylim(-2.8, 2.7)
ax.set_title("(c) Delta (Δ) connection")

# (d) delta current phasors: I_A = I_AB - I_CA, lags I_AB by 30 deg
ax = axs[1, 1]
_c1_blank(ax)
Iph = 80 / np.sqrt(3)
s = 1 / 46.2
Iab = Iph * np.exp(1j * np.radians(90))
Ibc = Iph * np.exp(1j * np.radians(-30))
Ica = Iph * np.exp(1j * np.radians(210))
for z, lab, c in ((Iab, "I$_{AB}$", "#E68A00"), (Ibc, "I$_{BC}$", "#558833"),
                  (Ica, "I$_{CA}$", "#992299")):
    _c1_phasor(ax, 0j, z * s, c)
    ax.text((z * s * 1.15).real, (z * s * 1.15).imag, lab, color=c,
            ha="center", va="center", fontsize=11, fontweight="bold")
Ia = Iab - Ica
_c1_phasor(ax, 0j, -Ica * s, "#992299", lw=1.2)
_c1_phasor(ax, -Ica * s, (Iab - Ica) * s, "#E68A00", lw=1.2)
_c1_phasor(ax, 0j, Ia * s, "#CC4444", lw=2.6)
ax.text((Ia * s).real + 0.1, (Ia * s).imag + 0.12,
        f"I$_A$ = I$_{{AB}}$ − I$_{{CA}}$\n= {abs(Ia):.1f} A, lags I$_{{AB}}$ "
        "by 30°", color="#CC4444", fontsize=10, ha="left")
ax.text(0, -1.55, f"|I$_{{AB}}$| = 80/√3 = {Iph:.1f} A;  |I$_A$| = √3 × "
        f"{Iph:.1f} = {abs(Ia):.0f} A", ha="center", va="top", fontsize=10)
ax.set_xlim(-2.0, 2.6)
ax.set_ylim(-2.0, 2.4)
ax.set_title("(d) Delta current phasors")
fig.tight_layout()
save(fig, "ch01_wye_delta.png")

# --- 1.3.6 Power Factor Correction (Example 1.3.6) ---
P_load = 500  # kW
pf1, pf2 = 0.72, 0.95
th1, th2 = np.arccos(pf1), np.arccos(pf2)
Q1 = P_load * np.tan(th1)   # 481.9 kVAR
Q2 = P_load * np.tan(th2)   # 164.3 kVAR
Qc = Q1 - Q2                # 317.6 kVAR
S1, S2 = P_load / pf1, P_load / pf2

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12, 5.4))

# Lagging Q drawn upward (positive), matching the sign used in the text.
ax_a.annotate("", xy=(P_load, 0), xytext=(0, 0),
              arrowprops=dict(arrowstyle="->", color="blue", linewidth=2))
ax_a.annotate("", xy=(P_load, Q1), xytext=(0, 0),
              arrowprops=dict(arrowstyle="->", color="green", linewidth=2))
ax_a.annotate("", xy=(P_load, Q2), xytext=(0, 0),
              arrowprops=dict(arrowstyle="->", color="#2E8B57", linewidth=2,
                              linestyle="--"))
ax_a.annotate("", xy=(P_load, Q2), xytext=(P_load, Q1),
              arrowprops=dict(arrowstyle="->", color="red", linewidth=2))
ax_a.plot([P_load, P_load], [0, Q2], color="gray", linewidth=1.2)

ax_a.text(P_load / 2, -28, f"P = {P_load} kW", ha="center", fontsize=11,
          color="blue", fontweight="bold")
ax_a.text(P_load + 12, (Q1 + Q2) / 2, f"Q$_C$ = {Qc:.1f}\nkVAR\n(capacitor)",
          ha="left", va="center", fontsize=10, color="red", fontweight="bold")
ax_a.text(P_load + 12, Q1, f"Q₁ = {Q1:.1f} kVAR", ha="left", va="center",
          fontsize=9, color="green")
ax_a.text(P_load + 12, Q2 / 2, f"Q₂ = {Q2:.1f} kVAR", ha="left",
          va="center", fontsize=9, color="#2E8B57")
ax_a.text(P_load * 0.42 - 40, Q1 * 0.42 + 30,
          f"S₁ = {S1:.1f} kVA\n(PF {pf1})", ha="center", fontsize=10,
          color="green", fontweight="bold")
ax_a.text(330, 150, f"S₂ = {S2:.1f} kVA\n(PF {pf2})", ha="center",
          fontsize=10, color="#2E8B57", fontweight="bold")
for thx, r, xy, lab in ((th1, 80, (62, 82), f"θ₁ = {np.degrees(th1):.2f}°"),
                        (th2, 160, (168, 18), f"θ₂ = {np.degrees(th2):.2f}°")):
    arc = np.linspace(0, thx, 30)
    ax_a.plot(r * np.cos(arc), r * np.sin(arc), "k-", linewidth=1)
    ax_a.text(xy[0], xy[1], lab, fontsize=9)

ax_a.set_xlim(-50, P_load + 210)
ax_a.set_ylim(-60, Q1 + 60)
ax_a.set_aspect("equal")
ax_a.set_title(f"Power Triangle, PF {pf1} → {pf2} (Example 1.3.6)")
ax_a.set_xlabel("Real Power (kW)")
ax_a.set_ylabel("Reactive Power (kVAR, lagging positive)")
ax_a.grid(True, alpha=0.3)
ax_a.axhline(y=0, color="black", linewidth=0.5)
ax_a.axvline(x=0, color="black", linewidth=0.5)

pf_range = np.linspace(0.70, 0.999, 200)
theta_range = np.arccos(pf_range)
Q_original = P_load * np.tan(theta_range)
Q_correction = Q_original

ax_b.plot(pf_range, Q_correction, "b-", linewidth=2)
ax_b.fill_between(pf_range, Q_correction, alpha=0.1, color="blue")

for pf_mark in [0.70, 0.80, 0.85, 0.90, 0.95]:
    q_mark = P_load * np.tan(np.arccos(pf_mark))
    ax_b.plot(pf_mark, q_mark, "ro", markersize=7, zorder=5)
    ax_b.annotate(f"{q_mark:.0f} kVAR",
                  xy=(pf_mark, q_mark),
                  xytext=(pf_mark - 0.03, q_mark + 20),
                  fontsize=8, ha="center")

ax_b.set_xlabel("Original Power Factor")
ax_b.set_ylabel("Capacitive kVAR for Unity PF Correction")
ax_b.set_title(f"Correction kVAR vs Power Factor ({P_load} kW Load)")
ax_b.grid(True, alpha=0.3)
ax_b.set_xlim(0.68, 1.02)

fig.tight_layout()
save(fig, "ch01_power_factor.png")

# --- 1.4.3 Relay A/B time-current coordination (Example 1.4.3) ---


def _c1_mi(I, pickup, tds):
    M = I / pickup
    return (0.0515 / (M**0.02 - 1) + 0.114) * tds


I_f = 4000
tB = _c1_mi(I_f, 400, 1.5)                       # 1.81 s
tds_req = (tB + 0.3) / _c1_mi(I_f, 600, 1.0)     # 1.46
fig, ax = plt.subplots(figsize=(10, 6.5))
Ib = np.logspace(np.log10(400 * 1.15), np.log10(20000), 400)
Ia_ = np.logspace(np.log10(600 * 1.15), np.log10(20000), 400)
ax.loglog(Ib, _c1_mi(Ib, 400, 1.5), color="#2266CC", linewidth=2,
          label="Relay B (downstream): pickup 400 A, TDS 1.5")
ax.loglog(Ia_, _c1_mi(Ia_, 600, tds_req), color="#CC4444", linewidth=2,
          label=f"Relay A (upstream): pickup 600 A, TDS {tds_req:.2f} (required)")
ax.loglog(Ia_, _c1_mi(Ia_, 600, 1.5), color="#CC4444", linewidth=1.3,
          linestyle="--", label="Relay A at the selected standard TDS 1.5")
ax.axvline(I_f, color="black", linestyle=":", linewidth=1)
ax.plot(I_f, tB, "o", color="#2266CC", markersize=8, zorder=5)
ax.plot(I_f, tB + 0.3, "o", color="#CC4444", markersize=8, zorder=5)
ax.annotate("", xy=(I_f * 1.07, tB + 0.3), xytext=(I_f * 1.07, tB),
            arrowprops=dict(arrowstyle="<|-|>", color="black", linewidth=1.3))
ax.annotate("CTI = 0.3 s", xy=(I_f * 1.08, (tB * (tB + 0.3)) ** 0.5),
            xytext=(I_f * 1.6, 3.6), fontsize=11, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="black"))
ax.annotate(f"t$_B$ = {tB:.2f} s", xy=(I_f, tB), xytext=(I_f * 0.45, 1.2),
            color="#2266CC", fontsize=10,
            arrowprops=dict(arrowstyle="->", color="#2266CC"))
ax.annotate(f"t$_A$ = {tB + 0.3:.2f} s", xy=(I_f, tB + 0.3),
            xytext=(I_f * 0.6, 4.5), color="#CC4444", fontsize=10,
            arrowprops=dict(arrowstyle="->", color="#CC4444"))
ax.text(I_f * 1.03, 0.32, "Maximum fault\n4,000 A", fontsize=9)
ax.set_xlabel("Current (A)")
ax.set_ylabel("Operating time (s)")
ax.set_title("IEEE Moderately Inverse coordination of Relays A and B "
             "(Example 1.4.3)")
ax.set_xlim(400, 20000)
ax.set_ylim(0.3, 100)
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=9, loc="upper right")
fig.tight_layout()
save(fig, "ch01_tcc_coordination.png")

# --- 1.4.4 Sequence-network connections for SLG and LL faults ---
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 6.2),
                                 gridspec_kw={"width_ratios": [1, 1.15]})


def _c1_seqnet(ax, x, y, name, zlab, src=True, w=2.6, h=1.0):
    """A sequence network drawn as a box with a source (positive only)."""
    ax.add_patch(_c1p.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                     facecolor="#F4F8FF", edgecolor="#2266CC",
                                     linewidth=1.4))
    txt = f"{name}\n{zlab}" + ("\nsource 1.0∠0° pu" if src else "")
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=9)
    return (x, y + h / 2), (x + w, y + h / 2)


# (a) SLG: Z1, Z2, Z0 + 3Zg in series
_c1_blank(ax_a)
nets = [("Positive (1)", "Z₁ = j0.15 pu", True),
        ("Negative (2)", "Z₂ = j0.15 pu", False),
        ("Zero (0)", "Z₀ + 3Z$_g$ = j0.05 + j0.30 pu", False)]
ys = [4.4, 2.6, 0.8]
for (n, z, s_), yy in zip(nets, ys):
    _c1_seqnet(ax_a, 1.0, yy, n, z, src=s_, w=3.2, h=1.1)
# series loop: right side of each box chained, left sides chained (F to N)
for yy, lab in zip(ys, ("F₁", "F₂", "F₀")):
    ax_a.text(4.3, yy + 0.85, lab, fontsize=9)
    ax_a.text(0.65, yy + 0.85, lab.replace("F", "N"), fontsize=9)
_c1_wire(ax_a, [(4.2, 5.2), (4.8, 5.2), (4.8, 2.9), (4.2, 2.9)])
_c1_wire(ax_a, [(1.0, 3.2), (0.4, 3.2), (0.4, 1.6), (1.0, 1.6)])
_c1_wire(ax_a, [(4.2, 1.1), (4.8, 1.1), (4.8, 0.3), (0.0, 0.3), (0.0, 5.2),
                (1.0, 5.2)])
_c1_arrow(ax_a, (4.8, 4.6), (4.8, 3.9), color="#CC4444")
ax_a.text(5.0, 4.25, "I₁ = I₂ = I₀", color="#CC4444", fontsize=10,
          va="center")
ax_a.text(2.6, -0.1, "I₀ = I₁ = I₂ = 1.0 / j(0.15 + 0.15 + 0.05 + 0.30)\n"
          "= 1.0 / j0.65 = −j1.538 pu;   I$_a$ = 3I₁ = −j4.615 pu\n"
          "= 4.615 × 4,184 A = 19,309 A (Example 1.4.4)",
          ha="center", va="top", fontsize=10)
ax_a.set_xlim(-0.5, 7.0)
ax_a.set_ylim(-1.5, 6.0)
ax_a.set_title("(a) Single line-to-ground fault: networks in series")

# (b) LL: positive and negative in parallel (opposed), zero open
_c1_blank(ax_b)
_c1_seqnet(ax_b, 0.6, 3.6, "Positive (1)", "Z₁ = j0.15 pu", True, w=2.8,
           h=1.1)
_c1_seqnet(ax_b, 4.4, 3.6, "Negative (2)", "Z₂ = j0.15 pu", False, w=2.8,
           h=1.1)
_c1_seqnet(ax_b, 2.5, 0.8, "Zero (0)", "not connected", False, w=2.8, h=1.0)
_c1_wire(ax_b, [(2.0, 4.7), (2.0, 5.4), (5.8, 5.4), (5.8, 4.7)])
ax_b.text(2.1, 4.85, "F₁", fontsize=9)
ax_b.text(5.9, 4.85, "F₂", fontsize=9)
_c1_wire(ax_b, [(2.0, 3.6), (2.0, 3.0), (5.8, 3.0), (5.8, 3.6)])
ax_b.text(2.1, 3.3, "N₁", fontsize=9)
ax_b.text(5.9, 3.3, "N₂", fontsize=9)
_c1_arrow(ax_b, (3.2, 5.4), (4.6, 5.4), color="#CC4444")
ax_b.text(3.9, 5.6, "I₁ = −I₂", color="#CC4444", ha="center", fontsize=10)
ax_b.text(3.9, 0.35, "Same generator, phase b–c fault:\n"
          "I₁ = −I₂ = 1.0 / (Z₁ + Z₂) = 1.0 / j0.30 = −j3.333 pu\n"
          "|I$_b$| = |I$_c$| = √3 × 3.333 = 5.774 pu",
          ha="center", va="top", fontsize=10)
ax_b.set_xlim(0, 8)
ax_b.set_ylim(-1.5, 6.0)
ax_b.set_title("(b) Line-to-line fault: positive and negative in parallel")
fig.tight_layout()
save(fig, "ch01_sequence_networks.png")

# --- 1.5.1 Harmonics and THD: 6-pulse VFD spectrum of Example 1.5.1 ---
f0 = 60  # fundamental frequency (Hz)
t = np.linspace(0, 2 / f0, 2000)  # two full cycles

harmonics = [1, 5, 7, 11, 13, 17, 19]
magnitudes = [100.0, 20.0, 14.0, 9.0, 7.7, 5.9, 5.3]   # % of fundamental
# Typical 6-pulse sign pattern (-, -, +, +, -, -) for 5, 7, 11, 13, 17, 19.
signs = [1, -1, -1, 1, 1, -1, -1]
distorted = sum(sg * m / 100 * np.sin(2 * np.pi * h * f0 * t)
                for h, m, sg in zip(harmonics, magnitudes, signs))
fundamental = np.sin(2 * np.pi * f0 * t)

thd = np.sqrt(sum(m**2 for m in magnitudes[1:]))   # 28.27 -> 28.3%

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 5))

ax_a.plot(t * 1000, fundamental, "b-", linewidth=1.5, alpha=0.6,
          label="Fundamental (60 Hz)")
ax_a.plot(t * 1000, distorted, "r-", linewidth=2,
          label="6-pulse VFD current")
ax_a.set_xlabel("Time (ms)")
ax_a.set_ylabel("Amplitude (per-unit)")
ax_a.set_title("Fundamental vs Distorted Current (Example 1.5.1)")
ax_a.legend(fontsize=9, loc="upper right")
ax_a.grid(True, alpha=0.3)
ax_a.set_xlim(0, 2 / f0 * 1000)
ax_a.set_ylim(-1.6, 1.8)

bar_colors = ["#2266CC"] + ["#CC4444"] * 6
labels = [f"{h}{'st' if h == 1 else 'th'}\n({h * f0} Hz)" for h in harmonics]

bars = ax_b.bar(labels, magnitudes, color=bar_colors, edgecolor="white",
                width=0.6)

for bar, mag in zip(bars, magnitudes):
    ax_b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
              f"{mag:g}%", ha="center", fontsize=10, fontweight="bold")

ax_b.text(0.95, 0.92, f"THD = {thd:.1f}%\n(6k ± 1 only; no triplens)",
          transform=ax_b.transAxes, fontsize=12, fontweight="bold",
          ha="right", va="top",
          bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow",
                    edgecolor="gray", alpha=0.9))

ax_b.set_ylabel("Magnitude (% of Fundamental)")
ax_b.set_title("Harmonic Spectrum: 6-Pulse VFD")
ax_b.grid(True, axis="y", alpha=0.3)
ax_b.tick_params(axis="x", labelsize=8)
ax_b.set_ylim(0, 115)

fig.tight_layout()
save(fig, "ch01_harmonics_thd.png")

# --- 1.5.2 ITIC curve with the Example 1.5.2 sag ---
fig, ax = plt.subplots(figsize=(10.5, 6.5))
# Lower (undervoltage) boundary, per the text: 0% to 20 ms, 70% to 0.5 s,
# 80% to 10 s, 90% steady state.
low_t = [1e-4, 0.02, 0.02, 0.5, 0.5, 10, 10, 1000]
low_v = [0, 0, 70, 70, 80, 80, 90, 90]
# Upper (overvoltage) boundary of the ITI (CBEMA) curve.
up_t = [1e-4, 1e-3, 3e-3, 3e-3, 0.02, 0.02, 0.5, 0.5, 1000]
up_v = [500, 200, 140, 140, 140, 120, 120, 110, 110]
ax.semilogx(low_t, low_v, color="#2266CC", linewidth=2.2,
            label="Lower boundary (ride-through)")
ax.semilogx(up_t, up_v, color="#CC4444", linewidth=2.2,
            label="Upper boundary")
ax.fill_between(low_t, low_v, 0, color="#2266CC", alpha=0.08, step=None)
ax.text(60, 40, "No-damage region\n(equipment may drop out)", ha="center",
        fontsize=10, color="#2266CC")
ax.text(5e-3, 300, "Prohibited region", ha="center", fontsize=10,
        color="#CC4444")
ax.text(1.0, 100, "No-interruption region", ha="center", fontsize=11,
        color="#33AA33", fontweight="bold")
ax.plot(0.2, 65, "kD", markersize=9, zorder=5)
ax.annotate("Example 1.5.2:\n65% for 200 ms\n(below the lower curve)",
            xy=(0.2, 65), xytext=(0.6, 12), fontsize=10,
            arrowprops=dict(arrowstyle="->", color="black"))
for tt, vv, lab in ((0.02, 0, "20 ms (≈ 1.2 cycles)"),
                    (0.5, 70, "70% to 0.5 s"), (10, 80, "80% to 10 s")):
    ax.text(tt * 1.15, vv + 5, lab, fontsize=8, color="#2266CC")
ax.axhline(100, color="gray", linewidth=0.8, linestyle=":")
ax.set_xlabel("Duration of event (s)")
ax.set_ylabel("Voltage (% of nominal)")
ax.set_title("ITI (CBEMA) curve with the Example 1.5.2 sag")
ax.set_xlim(1e-4, 1000)
ax.set_ylim(0, 520)
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=9, loc="upper right")
fig.tight_layout()
save(fig, "ch01_itic_curve.png")

# --- 1.6.1 Monopolar and bipolar HVDC links (Example 1.6.1) ---
fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(12, 8.6))


def _c1_station(ax, x, y, label, fc):
    _c1_box(ax, x, y, 1.9, 0.9, label, fc=fc, ec="#333333", fs=9)


for ax in (ax_a, ax_b):
    _c1_blank(ax)

# (a) monopolar with ground/sea return
_c1_box(ax_a, 0.6, 1.5, 1.0, 0.7, "AC\nsystem 1", fc="#EEEEEE", ec="gray",
        fs=9)
_c1_box(ax_a, 11.4, 1.5, 1.0, 0.7, "AC\nsystem 2", fc="#EEEEEE", ec="gray",
        fs=9)
_c1_station(ax_a, 2.6, 1.5, "Rectifier\n(AC → DC)", "#FFE4CC")
_c1_station(ax_a, 9.4, 1.5, "Inverter\n(DC → AC)", "#DDEEFF")
_c1_wire(ax_a, [(1.1, 1.5), (1.65, 1.5)])
_c1_wire(ax_a, [(10.35, 1.5), (10.9, 1.5)])
_c1_wire(ax_a, [(2.6, 1.95), (2.6, 2.6), (9.4, 2.6), (9.4, 1.95)],
         color="#CC4444", lw=2.5)
ax_a.text(6, 2.75, "Single HV conductor (+V$_{dc}$)", ha="center",
          color="#CC4444", fontsize=10)
_c1_arrow(ax_a, (5.2, 2.6), (6.8, 2.6), color="#CC4444")
_c1_wire(ax_a, [(2.6, 1.05), (2.6, 0.5)])
_c1_wire(ax_a, [(9.4, 1.05), (9.4, 0.5)])
_c1_ground(ax_a, 2.6, 0.5)
_c1_ground(ax_a, 9.4, 0.5)
_c1_wire(ax_a, [(2.9, 0.3), (9.1, 0.3)], color="#8B5A2B", lw=1.5, ls="--")
ax_a.text(6, 0.0, "Return through earth or sea (electrodes)", ha="center",
          color="#8B5A2B", fontsize=10)
ax_a.set_xlim(0, 12)
ax_a.set_ylim(-0.4, 3.2)
ax_a.set_title("(a) Monopolar link: one conductor, ground or sea return")

# (b) bipolar, Example 1.6.1 numbers
_c1_box(ax_b, 0.6, 2.0, 1.0, 0.8, "AC\nsystem 1", fc="#EEEEEE", ec="gray",
        fs=9)
_c1_box(ax_b, 11.4, 2.0, 1.0, 0.8, "AC\nsystem 2", fc="#EEEEEE", ec="gray",
        fs=9)
for yy, pol, col in ((3.1, "+", "#CC4444"), (0.9, "−", "#2266CC")):
    _c1_station(ax_b, 2.6, yy, f"Rectifier\npole {pol}", "#FFE4CC")
    _c1_station(ax_b, 9.4, yy, f"Inverter\npole {pol}", "#DDEEFF")
    _c1_wire(ax_b, [(1.1, 2.0), (1.4, 2.0), (1.4, yy), (1.65, yy)])
    _c1_wire(ax_b, [(10.9, 2.0), (10.6, 2.0), (10.6, yy), (10.35, yy)])
_c1_wire(ax_b, [(2.6, 3.55), (2.6, 4.2), (9.4, 4.2), (9.4, 3.55)],
         color="#CC4444", lw=2.5)
ax_b.text(6, 4.35, "+500 kV pole conductor, 1,500 km, R = 18 Ω",
          ha="center", color="#CC4444", fontsize=10)
_c1_arrow(ax_b, (5.2, 4.2), (6.8, 4.2), color="#CC4444")
ax_b.text(6, 3.85, "I$_{dc}$ = 1,500 MW / 500 kV = 3,000 A", ha="center",
          fontsize=9, color="#CC4444")
_c1_wire(ax_b, [(2.6, 0.45), (2.6, -0.2), (9.4, -0.2), (9.4, 0.45)],
         color="#2266CC", lw=2.5)
ax_b.text(6, -0.55, "−500 kV pole conductor, 1,500 km, R = 18 Ω",
          ha="center", color="#2266CC", fontsize=10)
_c1_arrow(ax_b, (6.8, -0.2), (5.2, -0.2), color="#2266CC")
_c1_wire(ax_b, [(2.6, 2.65), (2.6, 1.35)])
_c1_wire(ax_b, [(9.4, 2.65), (9.4, 1.35)])
_c1_dot(ax_b, 2.6, 2.0)
_c1_dot(ax_b, 9.4, 2.0)
_c1_wire(ax_b, [(2.6, 2.0), (9.4, 2.0)], color="#8B5A2B", lw=1.3, ls="--")
ax_b.text(6, 2.15, "Neutral / metallic or ground return (carries only the "
          "pole imbalance)", ha="center", fontsize=9, color="#8B5A2B")
ax_b.text(6, 1.2, "Example 1.6.1: 3,000 MW at ±500 kV\nlosses = 2 × 3,000² "
          "× 18 Ω = 324 MW (10.8%)", ha="center", va="center", fontsize=9)
ax_b.set_xlim(0, 12)
ax_b.set_ylim(-1.0, 4.8)
ax_b.set_title("(b) Bipolar link: two poles at ±V$_{dc}$; either pole can run "
               "alone")
fig.tight_layout()
save(fig, "ch01_hvdc_configs.png")

# --- 1.6.2 12-pulse LCC bridge (Example 1.6.2) ---
fig, ax = plt.subplots(figsize=(12, 7))
_c1_blank(ax)
_c1_box(ax, 0.8, 3.0, 1.2, 1.0, "AC bus\n(3-phase)", fc="#EEEEEE",
        ec="gray", fs=9)
for yy, conn, ph in ((4.6, "Y–Y", "0°"), (1.4, "Y–Δ", "30°")):
    _c1_wire(ax, [(1.4, 3.0), (2.0, 3.0), (2.0, yy), (2.6, yy)])
    ax.add_patch(_c1p.Circle((2.95, yy), 0.35, facecolor="white",
                             edgecolor="black", linewidth=1.5))
    ax.add_patch(_c1p.Circle((3.45, yy), 0.35, facecolor="white",
                             edgecolor="black", linewidth=1.5))
    ax.text(3.2, yy + 0.55, f"{conn} transformer\n(phase shift {ph})",
            ha="center", va="bottom", fontsize=9)
    _c1_wire(ax, [(3.8, yy), (4.6, yy)])
    # 6-pulse bridge: draw six thyristor symbols as a block with valves
    bx, by, bw, bh = 4.6, yy - 0.9, 2.6, 1.8
    ax.add_patch(_c1p.FancyBboxPatch((bx, by), bw, bh,
                                     boxstyle="round,pad=0.02",
                                     facecolor="#FFF6E5", edgecolor="#E68A00",
                                     linewidth=1.5))
    for i in range(3):
        xv = bx + 0.45 + i * 0.85
        for yv, d in ((by + bh * 0.72, 1), (by + bh * 0.28, 1)):
            tri = _c1p.Polygon([[xv - 0.15, yv - 0.12 * d],
                                [xv + 0.15, yv - 0.12 * d],
                                [xv, yv + 0.12 * d]],
                               closed=True, facecolor="#E68A00",
                               edgecolor="black", linewidth=0.8)
            ax.add_patch(tri)
            ax.plot([xv - 0.15, xv + 0.15], [yv + 0.12 * d] * 2, "k-",
                    linewidth=1)
    ax.text(bx + bw / 2, by + bh / 2, "6-pulse bridge", ha="center",
            va="center", fontsize=9, fontweight="bold")
# DC side: bridges in series
_c1_wire(ax, [(7.2, 5.2), (8.6, 5.2), (8.6, 5.9), (10.2, 5.9)],
         color="#CC4444", lw=2.2)
_c1_wire(ax, [(7.2, 4.0), (8.0, 4.0), (8.0, 2.0), (7.2, 2.0)], lw=2.0)
_c1_dot(ax, 8.0, 3.0)
_c1_wire(ax, [(7.2, 0.8), (8.6, 0.8), (8.6, 0.1), (10.2, 0.1)],
         color="#2266CC", lw=2.2)
ax.text(10.3, 5.9, "+ DC line", va="center", fontsize=10, color="#CC4444")
ax.text(10.3, 0.1, "− (or neutral)", va="center", fontsize=10,
        color="#2266CC")
ax.text(8.15, 3.0, "series\nconnection", va="center", fontsize=8)
ax.annotate("", xy=(9.6, 5.75), xytext=(9.6, 3.1),
            arrowprops=dict(arrowstyle="<|-|>", color="black"))
ax.text(9.75, 4.4, "V$_d$ = 312.4 kV", fontsize=10, va="center")
ax.annotate("", xy=(9.6, 2.9), xytext=(9.6, 0.25),
            arrowprops=dict(arrowstyle="<|-|>", color="black"))
ax.text(9.75, 1.6, "V$_d$ = 312.4 kV", fontsize=10, va="center")
ax.annotate("", xy=(11.9, 5.75), xytext=(11.9, 0.25),
            arrowprops=dict(arrowstyle="<|-|>", color="#992299", linewidth=1.6))
ax.text(11.75, 3.0, "V$_{dc}$ =\n624.8 kV", fontsize=10, va="center",
        ha="right", color="#992299", fontweight="bold")
ax.text(6.0, -0.75, "V$_d$ = V$_{d0}$(cos α + cos(α + μ))/2 = 350 × (cos 15° + "
        "cos 35°)/2 = 312.4 kV per bridge;\nthe 30° shift between bridges "
        "cancels the 5th and 7th harmonics (12-pulse: h = 12k ± 1 on the AC "
        "side)", ha="center", va="top", fontsize=10)
ax.set_xlim(0, 12.4)
ax.set_ylim(-1.7, 6.6)
ax.set_title("12-pulse LCC rectifier: two 6-pulse bridges in series "
             "(Example 1.6.2, α = 15°, μ = 20°)")
fig.tight_layout()
save(fig, "ch01_twelve_pulse.png")

# --- 1.8.1 SCADA four-layer architecture ---
fig, ax = plt.subplots(figsize=(12, 8))
_c1_blank(ax)
layers = [
    (6.6, "4  Master station (control center)",
     "SCADA servers (dual, hot standby) · historian database · HMI "
     "displays · EMS: state estimation, AGC, economic dispatch",
     "#DDEEFF", "#2266CC"),
    (4.7, "3  Communications network",
     "Fiber · microwave · cellular backup;  DNP3 (North America), "
     "IEC 60870-5-101/104 (international);  scan 2–10 s",
     "#E8F5E8", "#33AA33"),
    (2.8, "2  RTUs / IEDs / substation automation controllers",
     "Digitize and aggregate field data;  IEC 61850 GOOSE peer-to-peer "
     "between IEDs inside the substation (< 4 ms)",
     "#FFF0DD", "#E68A00"),
    (0.9, "1  Field instrumentation",
     "CTs · VTs · transducers · breaker status contacts · temperature "
     "sensors · tap-position indicators",
     "#F5E6F5", "#992299"),
]
for yy, title, body, fc, ec in layers:
    ax.add_patch(_c1p.FancyBboxPatch((0.4, yy - 0.65), 9.2, 1.3,
                                     boxstyle="round,pad=0.03",
                                     facecolor=fc, edgecolor=ec,
                                     linewidth=1.8))
    ax.text(0.7, yy + 0.3, title, fontsize=11, fontweight="bold",
            va="center", color=ec)
    ax.text(0.7, yy - 0.22, body, fontsize=9, va="center")
for y0, y1 in ((1.55, 2.15), (3.45, 4.05), (5.35, 5.95)):
    _c1_arrow(ax, (10.1, y0), (10.1, y1), color="#333333")
    _c1_arrow(ax, (10.6, y1), (10.6, y0), color="#CC4444")
ax.text(10.1, 7.55, "Measurements\n(up)", ha="center", fontsize=8,
        color="#333333")
ax.text(10.95, 7.55, "Commands\n(down)", ha="center", fontsize=8,
        color="#CC4444")
ax.text(5.0, -0.2, "Example 1.8.1: 120 RTUs × (80 analog + 60 digital) = "
        "16,800 points; 4 s scan → 94.3 kbps, 30 RTUs/s",
        ha="center", va="top", fontsize=10)
ax.set_xlim(0, 11.6)
ax.set_ylim(-0.7, 8.1)
ax.set_title("Four-layer SCADA architecture (§1.8.1)")
fig.tight_layout()
save(fig, "ch01_scada_layers.png")


# ============================================================
# Chapter 2: Communications Engineering
# ============================================================
print("Chapter 2: Communications Engineering")

import math as _c2m

_c2_erfc = np.vectorize(_c2m.erfc)
_c2_trapz = getattr(np, "trapezoid", None) or np.trapz


def _c2_Q(x):
    """Gaussian tail probability Q(x) (numpy has no erfc)."""
    return 0.5 * _c2_erfc(np.asarray(x, dtype=float) / np.sqrt(2))


def _c2_besselj(n, x, npts=4001):
    """J_n(x) from Bessel's integral (1/pi) * int_0^pi cos(n t - x sin t) dt."""
    tau = np.linspace(0, np.pi, npts)
    return _c2_trapz(np.cos(n * tau - x * np.sin(tau)), tau) / np.pi


# --- 2.1.1 AM Modulation ---
# Parameters match Example 2.1.1 (m = 0.75); 1 V carrier, 1 kHz tone.
fc = 1e6       # carrier frequency: 1 MHz
fm = 1e3       # message frequency: 1 kHz
m_idx = 0.75   # modulation index (Example 2.1.1)
Ac = 1.0       # carrier amplitude

t_duration = 2e-3
t = np.linspace(0, t_duration, 4000, endpoint=False)
message = m_idx * Ac * np.cos(2 * np.pi * fm * t)

t_zoom = np.linspace(0, 10e-6, 2000, endpoint=False)
carrier_zoom = Ac * np.cos(2 * np.pi * fc * t_zoom)

# AM waveform panel: a 1 MHz carrier would put 2,000 cycles in the 2 ms view
# and fill the panel solid, so this panel alone uses an illustrative 25 kHz
# carrier, sampled at 2 MHz (80 samples per carrier cycle).
fc_show = 25e3
t_am = np.arange(0, t_duration, 1 / 2e6)
env_am = Ac * (1 + m_idx * np.cos(2 * np.pi * fm * t_am))
am_show = env_am * np.cos(2 * np.pi * fc_show * t_am)

# Spectrum: fs = 10 MHz and N = 10^6 give 10 Hz bins, so f_c and f_c +/- f_m
# fall exactly on bin centres (no scalloping, no leakage, no window needed).
N_fft = 1_000_000
fs_fft = 10e6
t_fft = np.arange(N_fft) / fs_fft
am_fft_signal = (Ac + m_idx * Ac * np.cos(2 * np.pi * fm * t_fft)) * np.cos(2 * np.pi * fc * t_fft)
spectrum = np.abs(np.fft.rfft(am_fft_signal)) / N_fft * 2
freqs = np.fft.rfftfreq(N_fft, 1 / fs_fft)

fig, axes = plt.subplots(4, 1, figsize=(12, 10))

axes[0].plot(t_zoom * 1e6, carrier_zoom, "b-", linewidth=0.8)
axes[0].set_ylabel("Amplitude (V)")
axes[0].set_title("Carrier Signal (f_c = 1 MHz)")
axes[0].set_xlabel("Time (µs)")
axes[0].set_xlim(0, 10)
axes[0].grid(True, alpha=0.3)

axes[1].plot(t * 1e3, message, "g-", linewidth=2)
axes[1].set_ylabel("Amplitude (V)")
axes[1].set_title(f"Message Signal (f_m = 1 kHz, m = {m_idx})")
axes[1].set_xlabel("Time (ms)")
axes[1].set_xlim(0, t_duration * 1e3)
axes[1].grid(True, alpha=0.3)

axes[2].plot(t_am * 1e3, am_show, "b-", linewidth=0.7, label="AM signal")
axes[2].plot(t_am * 1e3, env_am, "r--", linewidth=2, label="Envelope")
axes[2].plot(t_am * 1e3, -env_am, "r--", linewidth=2)
axes[2].set_ylabel("Amplitude (V)")
axes[2].set_title("AM Waveform with Envelope (carrier drawn at an illustrative "
                  "25 kHz so its cycles are visible; m = 0.75)")
axes[2].set_xlabel("Time (ms)")
axes[2].set_xlim(0, t_duration * 1e3)
axes[2].set_ylim(-2.0, 2.0)
axes[2].legend(fontsize=9, loc="upper right")
axes[2].grid(True, alpha=0.3)

mask = (freqs >= 0.995e6) & (freqs <= 1.005e6)
axes[3].plot(freqs[mask] / 1e6, spectrum[mask], "b-", linewidth=1.5)
axes[3].set_ylabel("Magnitude (V)")
axes[3].set_xlabel("Frequency (MHz)")
axes[3].set_title("AM Frequency Spectrum (carrier A_c = 1.0, each sideband "
                  "m·A_c/2 = 0.375, symmetric about f_c)")
axes[3].set_ylim(0, 1.25)
axes[3].grid(True, alpha=0.3)

carrier_idx = np.argmin(np.abs(freqs - fc))
lsb_idx = np.argmin(np.abs(freqs - (fc - fm)))
usb_idx = np.argmin(np.abs(freqs - (fc + fm)))
axes[3].annotate(f"Carrier {fc/1e6:.3f} MHz\n{spectrum[carrier_idx]:.3f} V",
                 xy=(fc / 1e6, spectrum[carrier_idx]),
                 xytext=(fc / 1e6 + 0.0008, 1.02),
                 fontsize=9, color="blue",
                 arrowprops=dict(arrowstyle="->", color="blue"))
axes[3].annotate(f"LSB {(fc-fm)/1e6:.3f} MHz\n{spectrum[lsb_idx]:.3f} V",
                 xy=((fc - fm) / 1e6, spectrum[lsb_idx]),
                 xytext=((fc - fm) / 1e6 - 0.0032, 0.62),
                 fontsize=9, color="red",
                 arrowprops=dict(arrowstyle="->", color="red"))
axes[3].annotate(f"USB {(fc+fm)/1e6:.3f} MHz\n{spectrum[usb_idx]:.3f} V",
                 xy=((fc + fm) / 1e6, spectrum[usb_idx]),
                 xytext=((fc + fm) / 1e6 + 0.0008, 0.62),
                 fontsize=9, color="red",
                 arrowprops=dict(arrowstyle="->", color="red"))

fig.tight_layout()
save(fig, "ch02_am_modulation.png")

# --- 2.3 Digital Modulation Constellation Diagrams ---
fig, axes = plt.subplots(2, 2, figsize=(10, 10))

marker_kwargs = dict(marker="o", markersize=10, linestyle="none", color="blue", zorder=5)
circle_kwargs = dict(fill=False, edgecolor="gray", linestyle="--", linewidth=1, alpha=0.5)

# BPSK
ax = axes[0, 0]
bpsk_i = np.array([-1, 1])
bpsk_q = np.array([0, 0])
ax.plot(bpsk_i, bpsk_q, **marker_kwargs)
ax.add_patch(plt.Circle((0, 0), 1, **circle_kwargs))
for i, label in enumerate(["0", "1"]):
    ax.annotate(label, (bpsk_i[i], bpsk_q[i]), textcoords="offset points",
                xytext=(0, 12), ha="center", fontsize=11, fontweight="bold")
ax.set_title("BPSK (1 bit/symbol)", fontsize=12)
ax.set_xlabel("In-Phase (I)")
ax.set_ylabel("Quadrature (Q)")
ax.set_xlim(-1.8, 1.8)
ax.set_ylim(-1.8, 1.8)
ax.set_aspect("equal")
ax.axhline(0, color="black", linewidth=0.5)
ax.axvline(0, color="black", linewidth=0.5)
ax.grid(True, alpha=0.3)

# QPSK
ax = axes[0, 1]
qpsk_angles = np.array([np.pi / 4, 3 * np.pi / 4, 5 * np.pi / 4, 7 * np.pi / 4])
qpsk_i = np.cos(qpsk_angles)
qpsk_q = np.sin(qpsk_angles)
ax.plot(qpsk_i, qpsk_q, **marker_kwargs)
ax.add_patch(plt.Circle((0, 0), 1, **circle_kwargs))
qpsk_labels = ["00", "01", "11", "10"]
for i, label in enumerate(qpsk_labels):
    offset_x = 15 if qpsk_i[i] > 0 else -15
    offset_y = 15 if qpsk_q[i] > 0 else -15
    ax.annotate(label, (qpsk_i[i], qpsk_q[i]), textcoords="offset points",
                xytext=(offset_x, offset_y), ha="center", fontsize=11, fontweight="bold")
ax.set_title("QPSK (2 bits/symbol)", fontsize=12)
ax.set_xlabel("In-Phase (I)")
ax.set_ylabel("Quadrature (Q)")
ax.set_xlim(-1.8, 1.8)
ax.set_ylim(-1.8, 1.8)
ax.set_aspect("equal")
ax.axhline(0, color="black", linewidth=0.5)
ax.axvline(0, color="black", linewidth=0.5)
ax.grid(True, alpha=0.3)

# 8-PSK
ax = axes[1, 0]
psk8_angles = np.arange(8) * 2 * np.pi / 8
psk8_i = np.cos(psk8_angles)
psk8_q = np.sin(psk8_angles)
ax.plot(psk8_i, psk8_q, **marker_kwargs)
ax.add_patch(plt.Circle((0, 0), 1, **circle_kwargs))
psk8_labels = ["000", "001", "011", "010", "110", "111", "101", "100"]
for i, label in enumerate(psk8_labels):
    offset_x = 20 * np.cos(psk8_angles[i])
    offset_y = 20 * np.sin(psk8_angles[i])
    ax.annotate(label, (psk8_i[i], psk8_q[i]), textcoords="offset points",
                xytext=(offset_x, offset_y), ha="center", fontsize=9, fontweight="bold")
ax.set_title("8-PSK (3 bits/symbol)", fontsize=12)
ax.set_xlabel("In-Phase (I)")
ax.set_ylabel("Quadrature (Q)")
ax.set_xlim(-1.8, 1.8)
ax.set_ylim(-1.8, 1.8)
ax.set_aspect("equal")
ax.axhline(0, color="black", linewidth=0.5)
ax.axvline(0, color="black", linewidth=0.5)
ax.grid(True, alpha=0.3)

# 16-QAM, Gray coded: the first two bits follow I and the last two follow Q,
# each axis using the 2-bit Gray sequence 00, 01, 11, 10 for -3, -1, +1, +3,
# so horizontally or vertically adjacent points differ in exactly one bit.
ax = axes[1, 1]
qam_vals = np.array([-3, -1, 1, 3])
qam_gray = {-3: "00", -1: "01", 1: "11", 3: "10"}
qam_i_pts = []
qam_q_pts = []
for qi in qam_vals:
    for qq in qam_vals:
        qam_i_pts.append(qi)
        qam_q_pts.append(qq)
qam_i_pts = np.array(qam_i_pts)
qam_q_pts = np.array(qam_q_pts)
ax.plot(qam_i_pts, qam_q_pts, **marker_kwargs)
for qi, qq in zip(qam_i_pts, qam_q_pts):
    ax.annotate(qam_gray[qi] + qam_gray[qq], (qi, qq), textcoords="offset points",
                xytext=(0, 11), ha="center", fontsize=8, fontweight="bold")
# The 16 points lie on three amplitude rings: sqrt(2), sqrt(10), sqrt(18).
for r in [np.sqrt(2), np.sqrt(10), np.sqrt(18)]:
    ax.add_patch(plt.Circle((0, 0), r, fill=False, edgecolor="gray",
                            linestyle="--", linewidth=1, alpha=0.5))
ax.set_title("16-QAM (4 bits/symbol, Gray coded)", fontsize=12)
ax.set_xlabel("In-Phase (I)")
ax.set_ylabel("Quadrature (Q)")
ax.set_xlim(-4.6, 4.6)
ax.set_ylim(-4.6, 4.6)
ax.set_aspect("equal")
ax.axhline(0, color="black", linewidth=0.5)
ax.axvline(0, color="black", linewidth=0.5)
ax.grid(True, alpha=0.3)

fig.suptitle("Digital Modulation Constellation Diagrams", fontsize=14, y=1.01)
fig.tight_layout()
save(fig, "ch02_constellation.png")

# --- 2.6 Shannon Channel Capacity ---
snr_db = np.linspace(-10, 40, 500)
snr_linear = 10 ** (snr_db / 10)

bandwidths = [1e6, 10e6, 100e6]
bw_labels = ["1 MHz", "10 MHz", "100 MHz"]
bw_colors = ["blue", "green", "red"]

fig, (ax_cap, ax_eff) = plt.subplots(2, 1, figsize=(12, 9))

for bw, label, color in zip(bandwidths, bw_labels, bw_colors):
    capacity = bw * np.log2(1 + snr_linear)
    ax_cap.semilogy(snr_db, capacity / 1e6, linewidth=2, color=color, label=f"B = {label}")

ax_cap.set_xlabel("SNR (dB)")
ax_cap.set_ylabel("Channel Capacity (Mbps, log scale)")
ax_cap.set_title("Shannon Channel Capacity: C = B * log2(1 + SNR)")
ax_cap.legend(fontsize=10, loc="lower right")
ax_cap.grid(True, which="both", alpha=0.3)
ax_cap.set_xlim(-10, 40)
ax_cap.set_ylim(0.1, 2000)

snr_example = 20
snr_lin_ex = 10 ** (snr_example / 10)
cap_10mhz = 10e6 * np.log2(1 + snr_lin_ex)
ax_cap.plot(snr_example, cap_10mhz / 1e6, "ko", markersize=8, zorder=5)
ax_cap.annotate(f"SNR = 20 dB, B = 10 MHz\nC = {cap_10mhz/1e6:.1f} Mbps",
                xy=(snr_example, cap_10mhz / 1e6),
                xytext=(snr_example + 3, 8),
                fontsize=9,
                arrowprops=dict(arrowstyle="->", color="black"),
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

spectral_eff = np.log2(1 + snr_linear)

ax_eff.plot(snr_db, spectral_eff, "b-", linewidth=2, label="C/B = log2(1 + SNR)")

# The -1.59 dB Shannon limit bounds Eb/N0, not SNR, so it must not be drawn as a
# vertical line on this SNR axis: SNR = (Eb/N0) x (C/B), and as C/B approaches
# zero the required Eb/N0 approaches ln(2) = -1.59 dB while the required SNR
# approaches -infinity dB. Stated as a note instead.
ax_eff.text(0.02, 0.97,
            "Shannon bound on energy per bit: Eb/N0 $\\to$ ln 2 = $-$1.59 dB\n"
            "as C/B $\\to$ 0. On this SNR axis that limit is at $-\\infty$ dB,\n"
            "since SNR = (Eb/N0) $\\times$ (C/B).",
            transform=ax_eff.transAxes, fontsize=9, color="darkred",
            va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="lightyellow", alpha=0.85))

# Squares: the Shannon-minimum SNR = 2^eta - 1 for eta = 1...8 bits/s/Hz (on
# the bound). Triangles: where uncoded BPSK...256-QAM actually need to operate
# for BER = 1e-5 (SNR = Eb/N0 + 10 log10(eta), Eb/N0 from the Section 2.3.5
# table), showing the gap that coding has to close.
mod_schemes = [
    ("BPSK", 1.0, 9.6),
    ("QPSK", 2.0, 9.6),
    ("16-QAM", 4.0, 13.4),
    ("64-QAM", 6.0, 17.8),
    ("256-QAM", 8.0, 22.5),
]
for k, (name, eff, ebn0_db) in enumerate(mod_schemes):
    snr_required = 10 * np.log10(2 ** eff - 1)
    snr_uncoded = ebn0_db + 10 * np.log10(eff)
    ax_eff.plot(snr_required, eff, "s", markersize=8, color="darkgreen", zorder=5,
                label="Shannon-minimum SNR for η = 1…8" if k == 0 else None)
    ax_eff.plot(snr_uncoded, eff, "^", markersize=9, color="#CC4444", zorder=5,
                label="Uncoded, BER = 10⁻⁵ (§2.3.5 table)" if k == 0 else None)
    ax_eff.plot([snr_required, snr_uncoded], [eff, eff], ":", color="gray",
                linewidth=1, zorder=4)
    ax_eff.annotate(name, (snr_required, eff), textcoords="offset points",
                    xytext=(-8, 3), ha="right", fontsize=9, color="darkgreen")
    ax_eff.annotate(f"{snr_uncoded - snr_required:.1f} dB gap",
                    (snr_uncoded, eff), textcoords="offset points",
                    xytext=(8, -3), fontsize=8, color="#CC4444")

ax_eff.set_xlabel("SNR (dB)")
ax_eff.set_ylabel("Spectral Efficiency (bits/s/Hz)")
ax_eff.set_title("Spectral Efficiency vs SNR with Shannon Bound")
ax_eff.legend(fontsize=9, loc="lower right")
ax_eff.grid(True, alpha=0.3)
ax_eff.set_xlim(-10, 40)
ax_eff.set_ylim(0, 14)

fig.tight_layout()
save(fig, "ch02_shannon_capacity.png")

# --- 2.1.1a Envelope detector (diode + RC) and recovered envelope ---
# Illustrative 20 kHz carrier, 1 kHz tone, m = 0.75. RC = 0.1 ms satisfies
# 1/f_c (0.05 ms) << RC <= sqrt(1 - m^2)/(2 pi f_m m) = 0.14 ms (no diagonal
# clipping) for this tone.
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 4.8),
                                 gridspec_kw=dict(width_ratios=[1, 1.35]))
_c1_blank(ax_a)
# AM source
ax_a.add_patch(plt.Circle((0.6, 1.0), 0.42, fill=False, edgecolor="black",
                          linewidth=_C1_LW))
ax_a.text(0.6, 1.0, "AM\nin", ha="center", va="center", fontsize=9)
_c1_wire(ax_a, [(0.6, 1.42), (0.6, 2.2), (1.6, 2.2)])
_c1_wire(ax_a, [(0.6, 0.58), (0.6, 0.0), (6.6, 0.0)])
# diode (triangle pointing right + bar)
ax_a.add_patch(_c1p.Polygon([[1.6, 1.95], [1.6, 2.45], [2.1, 2.2]],
                            closed=True, facecolor="white", edgecolor="black",
                            linewidth=_C1_LW))
_c1_wire(ax_a, [(2.1, 1.95), (2.1, 2.45)], lw=2.2)
ax_a.text(1.85, 2.65, "D", ha="center", fontsize=11, fontweight="bold")
_c1_wire(ax_a, [(2.1, 2.2), (6.6, 2.2)])
# shunt C and R
_c1_dot(ax_a, 3.2, 2.2)
_c1_dot(ax_a, 3.2, 0.0)
_c1_vcap(ax_a, 3.2, 2.2, 0.0)
ax_a.text(3.5, 1.1, "C\n10 nF", ha="left", va="center", fontsize=10)
_c1_dot(ax_a, 4.8, 2.2)
_c1_dot(ax_a, 4.8, 0.0)
_c1_wire(ax_a, [(4.8, 2.2), (4.8, 1.75)])
_c1_wire(ax_a, [(4.8, 0.0), (4.8, 0.45)])
ax_a.add_patch(_c1p.Rectangle((4.62, 0.45), 0.36, 1.3, facecolor="white",
                              edgecolor="black", linewidth=_C1_LW))
ax_a.text(5.1, 1.1, "R\n10 kΩ", ha="left", va="center", fontsize=10)
_c1_terminal(ax_a, 6.6, 2.2)
_c1_terminal(ax_a, 6.6, 0.0)
ax_a.text(6.8, 1.1, "v$_{out}$ ≈\nenvelope", ha="left", va="center",
          fontsize=10, color="#CC4444", fontweight="bold")
_c1_ground(ax_a, 3.2, -0.05)
ax_a.text(3.6, -0.75, "RC = 0.1 ms:  1/f$_c$ ≪ RC ≤ √(1 − m²)/(2πf$_m$m)",
          ha="center", fontsize=10)
ax_a.set_xlim(-0.1, 8.2)
ax_a.set_ylim(-1.1, 3.0)
ax_a.set_title("(a) Diode envelope detector")

fc_ed, fm_ed, m_ed, RC_ed = 20e3, 1e3, 0.75, 1e-4
dt_ed = 1 / 4e6
t_ed = np.arange(0, 2e-3, dt_ed)
env_ed = 1 + m_ed * np.cos(2 * np.pi * fm_ed * t_ed)
v_in = env_ed * np.cos(2 * np.pi * fc_ed * t_ed)
v_out = np.empty_like(v_in)
v = 0.0
decay = np.exp(-dt_ed / RC_ed)
for k, vi in enumerate(v_in):
    v = max(vi, v * decay)   # ideal diode charges C; R discharges it
    v_out[k] = v
ax_b.plot(t_ed * 1e3, v_in, color="#2266CC", linewidth=0.6, alpha=0.8,
          label="AM input (illustrative f$_c$ = 20 kHz)")
ax_b.plot(t_ed * 1e3, env_ed, "--", color="gray", linewidth=1.5,
          label="Ideal envelope 1 + m cos(2πf$_m$t)")
ax_b.plot(t_ed * 1e3, v_out, color="#CC4444", linewidth=1.8,
          label="Detector output (ripple exaggerated by the low\nillustrative f$_c$; tiny at a real 1 MHz carrier)")
ax_b.set_xlabel("Time (ms)")
ax_b.set_ylabel("Voltage (V)")
ax_b.set_xlim(0, 2)
ax_b.set_ylim(-2.0, 2.2)
ax_b.legend(fontsize=9, loc="lower right")
ax_b.grid(True, alpha=0.3)
ax_b.set_title("(b) Input and recovered envelope, m = 0.75")
fig.tight_layout()
save(fig, "ch02_envelope_detector.png")

# --- 2.1.1b DSB-FC / DSB-SC / SSB spectra (message band W) ---
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
W = 1.0  # message bandwidth (normalised)


def _c2_band(ax, f0, f1, h0, h1, color, label=None):
    ax.fill([f0, f0, f1, f1], [0, h0, h1, 0], color=color, alpha=0.45,
            edgecolor=color, linewidth=1.5, label=label)


for ax, kind in zip(axs, ("DSB-FC", "DSB-SC", "SSB (USB)")):
    if kind != "SSB (USB)":
        _c2_band(ax, -W, 0, 0.5, 0.15, "#CC4444", "LSB")
    _c2_band(ax, 0, W, 0.15, 0.5, "#2266CC", "USB")
    if kind == "DSB-FC":
        ax.annotate("", xy=(0, 1.0), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=2.2))
        ax.text(0.06, 1.0, "carrier", fontsize=9, va="top")
    lo = 0 if kind == "SSB (USB)" else -W
    ax.annotate("", xy=(lo, -0.12), xytext=(W, -0.12),
                arrowprops=dict(arrowstyle="<->", color="black", lw=1.2))
    ax.text((lo + W) / 2, -0.2,
            "B = W" if kind == "SSB (USB)" else "B = 2W",
            ha="center", va="top", fontsize=10)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-0.35, 1.15)
    ax.set_xticks([-W, 0, W])
    ax.set_xticklabels(["f$_c$ − W", "f$_c$", "f$_c$ + W"])
    ax.set_yticks([])
    ax.grid(True, axis="x", alpha=0.3)
axs[0].set_title("DSB-FC (standard AM)\nenvelope detection; at m = 1 the "
                 "sidebands hold 1/3 of the power", fontsize=10)
axs[1].set_title("DSB-SC\ncarrier removed: all power in the sidebands;\n"
                 "coherent detection required", fontsize=10)
axs[2].set_title("SSB (upper sideband shown)\nhalf the bandwidth; "
                 "coherent (product) detection", fontsize=10)
axs[0].legend(fontsize=9, loc="upper left")
fig.tight_layout()
save(fig, "ch02_am_variants.png")

# --- 2.1.2 FM line spectrum for beta = 5 (Example 2.1.2) ---
beta_fm, fm_fm = 5.0, 15.0   # kHz
n_fm = np.arange(-10, 11)
Jn = np.array([_c2_besselj(abs(n), beta_fm) * ((-1.0) ** abs(int(n)) if n < 0 else 1.0)
               for n in n_fm])
fig, ax = plt.subplots(figsize=(12, 5))
sig = np.abs(Jn) >= 0.01
ax.vlines(n_fm[sig] * fm_fm, 0, np.abs(Jn[sig]), color="#2266CC", linewidth=3,
          label="|J$_n$(5)| ≥ 0.01 (significant, |n| ≤ 8)")
ax.vlines(n_fm[~sig] * fm_fm, 0, np.abs(Jn[~sig]), color="gray", linewidth=3,
          label="|J$_n$(5)| < 0.01")
ax.plot(n_fm * fm_fm, np.abs(Jn), "o", color="black", markersize=3)
# power share inside each band: J0^2 + 2*sum(Jn^2), n = 1..N (sum over all n is 1)
_p_carson = 100 * np.sum(Jn[np.abs(n_fm) <= 6] ** 2)   # |n| fm <= 90 kHz
_p_one = 100 * np.sum(Jn[np.abs(n_fm) <= 8] ** 2)      # |n| fm <= 120 kHz
for half, color, txt in ((90, "#E68A00", f"Carson: 2(Δf + f$_m$) = 180 kHz, "
                                          f"{_p_carson:.1f}% of power (|n| ≤ 6)"),
                         (120, "#CC4444", f"1% rule: 2 × 8 × 15 = 240 kHz, "
                                          f"{_p_one:.2f}% of power (|n| ≤ 8)")):
    ax.axvline(-half, color=color, linestyle="--", linewidth=1.5)
    ax.axvline(half, color=color, linestyle="--", linewidth=1.5)
    yy = 0.47 if half == 90 else 0.40
    ax.annotate("", xy=(-half, yy), xytext=(half, yy),
                arrowprops=dict(arrowstyle="<->", color=color, lw=1.4))
    ax.text(0, yy + 0.01, txt, ha="center", va="bottom", fontsize=9,
            color=color, bbox=dict(facecolor="white", edgecolor="none",
                                   alpha=0.85, pad=1))
ax.set_xlabel("Offset from carrier, f − f$_c$ (kHz)   [lines every f$_m$ = 15 kHz]")
ax.set_ylabel("|J$_n$(β)|  (relative amplitude)")
ax.set_title("FM line spectrum, β = Δf/f$_m$ = 75/15 = 5 (Example 2.1.2); "
             "|J₀(5)| = 0.18: most power sits in the sidebands")
ax.set_xlim(-165, 165)
ax.set_ylim(0, 0.6)
ax.set_xticks(np.arange(-150, 151, 30))
ax.legend(fontsize=9, loc="upper right")
ax.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch02_fm_bessel.png")

# --- 2.1.2a 75 us pre-emphasis and de-emphasis (P2.1.4) ---
tau_pe = 75e-6
f_corner = 1 / (2 * np.pi * tau_pe)          # 2,122 Hz
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 4.8),
                                 gridspec_kw=dict(width_ratios=[1, 1.2]))
_c1_blank(ax_a)
# pre-emphasis: R1 || C in series, R2 shunt (upper row)
y = 3.0
_c1_terminal(ax_a, 0, y)
_c1_terminal(ax_a, 0, y - 1.4)
_c1_wire(ax_a, [(0, y), (0.8, y)])
_c1_wire(ax_a, [(0.8, y + 0.35), (0.8, y - 0.35)])
_c1_wire(ax_a, [(0.8, y + 0.35), (1.1, y + 0.35)])
_c1_resistor(ax_a, 1.1, 2.3, y + 0.35)
_c1_wire(ax_a, [(2.3, y + 0.35), (2.6, y + 0.35)])
_c1_wire(ax_a, [(0.8, y - 0.35), (1.55, y - 0.35)])
_c1_wire(ax_a, [(1.55, y - 0.15), (1.55, y - 0.55)], lw=2.2)
_c1_wire(ax_a, [(1.85, y - 0.15), (1.85, y - 0.55)], lw=2.2)
_c1_wire(ax_a, [(1.85, y - 0.35), (2.6, y - 0.35)])
_c1_wire(ax_a, [(2.6, y + 0.35), (2.6, y - 0.35)])
_c1_wire(ax_a, [(2.6, y), (4.0, y)])
ax_a.text(1.7, y + 0.62, "R₁ = 75 kΩ", ha="center", fontsize=9)
ax_a.text(1.7, y - 0.95, "C = 1 nF", ha="center", fontsize=9)
_c1_dot(ax_a, 3.3, y)
_c1_wire(ax_a, [(3.3, y), (3.3, y - 0.2)])
ax_a.add_patch(_c1p.Rectangle((3.17, y - 1.15), 0.26, 0.95, facecolor="white",
                              edgecolor="black", linewidth=_C1_LW))
_c1_wire(ax_a, [(3.3, y - 1.15), (3.3, y - 1.4)])
ax_a.text(3.55, y - 0.68, "R₂ = 3.3 kΩ", ha="left", fontsize=9)
_c1_wire(ax_a, [(0, y - 1.4), (4.0, y - 1.4)])
_c1_terminal(ax_a, 4.0, y)
_c1_terminal(ax_a, 4.0, y - 1.4)
ax_a.text(4.3, y - 0.7, "Pre-emphasis (transmitter)\nτ = R₁C = 75 µs\nzero at 2.12 kHz",
          ha="left", va="center", fontsize=10, color="#CC4444")
# de-emphasis: series R, shunt C (lower row)
y = 0.6
_c1_terminal(ax_a, 0, y)
_c1_terminal(ax_a, 0, y - 1.4)
_c1_wire(ax_a, [(0, y), (0.6, y)])
_c1_resistor(ax_a, 0.6, 2.0, y)
_c1_wire(ax_a, [(2.0, y), (4.0, y)])
ax_a.text(1.3, y + 0.3, "R = 7.5 kΩ", ha="center", fontsize=9)
_c1_dot(ax_a, 2.9, y)
_c1_dot(ax_a, 2.9, y - 1.4)
_c1_vcap(ax_a, 2.9, y, y - 1.4)
ax_a.text(3.15, y - 0.7, "C = 10 nF", ha="left", va="center", fontsize=9)
_c1_wire(ax_a, [(0, y - 1.4), (4.0, y - 1.4)])
_c1_terminal(ax_a, 4.0, y)
_c1_terminal(ax_a, 4.0, y - 1.4)
ax_a.text(4.3, y - 0.7, "De-emphasis (receiver)\nτ = RC = 75 µs\npole at 2.12 kHz",
          ha="left", va="center", fontsize=10, color="#2266CC")
ax_a.set_xlim(-0.3, 7.3)
ax_a.set_ylim(-1.1, 4.0)
ax_a.set_title("(a) 75 µs RC networks (North American FM)")

f_pe = np.logspace(1, np.log10(30e3), 400)
H_pre = 10 * np.log10(1 + (f_pe / f_corner) ** 2)
ax_b.semilogx(f_pe, H_pre, color="#CC4444", linewidth=2,
              label="Pre-emphasis |1 + jf/f$_c$|")
ax_b.semilogx(f_pe, -H_pre, color="#2266CC", linewidth=2,
              label="De-emphasis |1/(1 + jf/f$_c$)|")
ax_b.semilogx(f_pe, 0 * f_pe, color="#33AA33", linewidth=2, linestyle="--",
              label="Cascade: flat overall response")
ax_b.axvline(f_corner, color="gray", linestyle=":", linewidth=1)
ax_b.text(f_corner * 1.08, -19, "f$_c$ = 1/(2πτ)\n= 2.12 kHz", fontsize=9,
          color="gray")
b15 = 10 * np.log10(1 + (15e3 / f_corner) ** 2)
ax_b.plot(15e3, b15, "o", color="#CC4444")
ax_b.annotate(f"+{b15:.1f} dB at 15 kHz", xy=(15e3, b15),
              xytext=(1.6e3, 15), fontsize=9, color="#CC4444",
              arrowprops=dict(arrowstyle="->", color="#CC4444"))
ax_b.plot(15e3, -b15, "o", color="#2266CC")
ax_b.set_xlabel("Frequency (Hz)")
ax_b.set_ylabel("Gain (dB)")
ax_b.set_xlim(10, 30e3)
ax_b.set_ylim(-22, 22)
ax_b.legend(fontsize=9, loc="upper left")
ax_b.grid(True, which="both", alpha=0.3)
ax_b.set_title("(b) Bode magnitude (P2.1.4)")
fig.tight_layout()
save(fig, "ch02_preemphasis.png")

# --- 2.2.2 Sampling, folding and aliasing (Example 2.2.2) ---
fs_a = 44.1   # kHz
fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(12, 8),
                                 gridspec_kw=dict(height_ratios=[1.15, 1]))
ax_a.fill_between([0.02, 18], 0, 1, color="#2266CC", alpha=0.35,
                  label="Audio band 20 Hz – 18 kHz")
ax_a.fill_between([fs_a - 18, fs_a - 0.02], 0, 1, facecolor="#2266CC", alpha=0.12,
                  hatch="//", edgecolor="#2266CC",
                  label="Image of the band about f$_s$ (f$_s$ − f)")
ax_a.fill_between([18, fs_a / 2], 0, 1, color="#33AA33", alpha=0.25,
                  label="Guard band 4.05 kHz (anti-alias filter roll-off)")
ax_a.axvline(fs_a / 2, color="black", linestyle="--", linewidth=1.5)
ax_a.text(fs_a / 2 - 0.4, 1.62, "f$_s$/2 = 22.05 kHz\n(folding frequency)",
          ha="right", va="center", fontsize=9)
ax_a.axvline(fs_a, color="gray", linestyle=":", linewidth=1.5)
ax_a.text(fs_a + 0.4, 1.1, "f$_s$ = 44.1 kHz", ha="left", va="center", fontsize=9,
          color="gray")
ax_a.vlines(25, 0, 1.15, color="#CC4444", linewidth=3)
ax_a.text(25.4, 1.1, "25 kHz tone\n(unfiltered)", fontsize=9, color="#CC4444",
          va="top")
ax_a.vlines(fs_a - 25, 0, 1.15, color="#CC4444", linewidth=3, linestyle=":")
ax_a.annotate("", xy=(fs_a - 25 + 0.2, 1.2), xytext=(25 - 0.2, 1.2),
              arrowprops=dict(arrowstyle="-|>", color="#CC4444", lw=1.6,
                              connectionstyle="arc3,rad=0.5"))
ax_a.text(fs_a - 25 - 0.4, 0.55, "alias at\n44.1 − 25 =\n19.1 kHz", ha="right",
          fontsize=9, color="#CC4444")
ax_a.vlines(20, 0, 0.7, color="#E68A00", linewidth=3)
ax_a.annotate("20 kHz: below f$_s$/2, no alias", xy=(20, 0.35),
              xytext=(27, 0.3), fontsize=8, color="#E68A00",
              arrowprops=dict(arrowstyle="->", color="#E68A00"),
              bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1))
ax_a.set_xlim(0, 50)
ax_a.set_ylim(0, 2.05)
ax_a.set_yticks([])
ax_a.set_xlabel("Frequency (kHz)")
ax_a.set_title("(a) Spectrum after sampling at 44.1 kHz: components above "
               "f$_s$/2 fold back into 0 – f$_s$/2")
ax_a.legend(fontsize=8, loc="upper right")
ax_a.grid(True, axis="x", alpha=0.3)

t_c = np.linspace(0, 0.3, 3000)   # ms
n_s = np.arange(0, 0.3 * fs_a + 1)
t_s = n_s / fs_a
ax_b.plot(t_c, np.cos(2 * np.pi * 25 * t_c), color="#CC4444", linewidth=1,
          alpha=0.8, label="25 kHz input")
ax_b.plot(t_c, np.cos(2 * np.pi * (fs_a - 25) * t_c), color="#2266CC",
          linewidth=1.8, linestyle="--", label="19.1 kHz alias (same samples)")
ax_b.plot(t_s, np.cos(2 * np.pi * 25 * t_s), "ko", markersize=5,
          label="Samples every 1/44.1 kHz = 22.7 µs")
ax_b.set_xlim(0, 0.3)
ax_b.set_xlabel("Time (ms)")
ax_b.set_ylabel("Amplitude")
ax_b.set_title("(b) Time domain: the 25 kHz and 19.1 kHz cosines pass "
               "through identical sample values")
ax_b.legend(fontsize=8, loc="lower right", ncol=3)
ax_b.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch02_aliasing.png")

# --- 2.2.3 Uniform quantizer staircase, error, and mu-law curve ---
fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
Nq = 3
Dq = 2 / 2 ** Nq
x_q = np.linspace(-1, 1, 2001)
q_q = np.clip(Dq * (np.floor(x_q / Dq) + 0.5), -1 + Dq / 2, 1 - Dq / 2)
axs[0].plot(x_q, x_q, color="gray", linestyle="--", linewidth=1,
            label="Ideal (no quantization)")
axs[0].plot(x_q, q_q, color="#2266CC", linewidth=2,
            label=f"{Nq}-bit mid-rise quantizer ({2 ** Nq} levels)")
axs[0].set_xlabel("Input x (V)")
axs[0].set_ylabel("Output level (V)")
axs[0].set_title(f"(a) Uniform staircase, ±1 V, Δ = 2/2³ = {Dq} V")
axs[0].legend(fontsize=8, loc="upper left")
axs[0].grid(True, alpha=0.3)
axs[0].set_aspect("equal")

axs[1].plot(x_q, q_q - x_q, color="#CC4444", linewidth=1.5)
axs[1].axhline(Dq / 2, color="gray", linestyle=":", linewidth=1)
axs[1].axhline(-Dq / 2, color="gray", linestyle=":", linewidth=1)
axs[1].text(-0.98, Dq / 2 + 0.01, "+Δ/2", fontsize=9, color="gray")
axs[1].text(-0.98, -Dq / 2 - 0.035, "−Δ/2", fontsize=9, color="gray")
axs[1].set_ylim(-0.2, 0.2)
axs[1].set_xlabel("Input x (V)")
axs[1].set_ylabel("Error q(x) − x (V)")
axs[1].set_title("(b) Error sawtooth: uniform in ±Δ/2,\n"
                 "noise power Δ²/12 → SQNR ≈ 6.02N + 1.76 dB")
axs[1].grid(True, alpha=0.3)

mu = 255
xm = np.linspace(-1, 1, 1001)
F_mu = np.sign(xm) * np.log1p(mu * np.abs(xm)) / np.log1p(mu)
axs[2].plot(xm, xm, color="gray", linestyle="--", linewidth=1,
            label="Uniform (no companding)")
axs[2].plot(xm, F_mu, color="#992299", linewidth=2,
            label="μ-law, μ = 255 (North America, Japan)")
for lev in np.linspace(-1, 1, 17):
    xin = np.sign(lev) * np.expm1(abs(lev) * np.log1p(mu)) / mu
    axs[2].plot([xin, xin], [-1.05, lev], color="#992299", alpha=0.25,
                linewidth=0.7)
axs[2].set_xlabel("Normalized input x")
axs[2].set_ylabel("Compressed output F(x)")
axs[2].set_title("(c) μ-law compressor F(x) = sgn(x)·ln(1 + μ|x|)/ln(1 + μ)\n"
                 "(faint lines: 16 equal output steps → fine input steps near 0)")
axs[2].legend(fontsize=8, loc="lower right")
axs[2].set_ylim(-1.05, 1.05)
axs[2].grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch02_quantization.png")

# --- 2.3.1 OOK / BFSK / BPSK timing diagram ---
bits = [1, 0, 1, 1, 0, 1, 0, 0]
Tb = 1.0
spb = 400
t_b = np.arange(len(bits) * spb) / spb * Tb
b_t = np.repeat(bits, spb)
fc_t = 3.0                      # carrier cycles per bit (illustrative)
f1_t, f2_t = 4.0, 2.0           # BFSK mark/space cycles per bit
fig, axs = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
axs[0].step(np.append(t_b[::spb], len(bits) * Tb),
            np.append(bits, bits[-1]), where="post", color="black", linewidth=2)
for k, b in enumerate(bits):
    axs[0].text(k * Tb + Tb / 2, 1.15, str(b), ha="center", fontsize=12,
                fontweight="bold")
axs[0].set_ylim(-0.2, 1.5)
axs[0].set_ylabel("Data")
axs[0].set_yticks([0, 1])
axs[0].set_title("One bit sequence (1 0 1 1 0 1 0 0) on three binary carriers")
ook = b_t * np.cos(2 * np.pi * fc_t * t_b)
axs[1].plot(t_b, ook, color="#2266CC", linewidth=1.2)
axs[1].set_ylabel("OOK\n(ASK)")
phase = 2 * np.pi * np.cumsum(np.where(b_t == 1, f1_t, f2_t)) / spb
axs[2].plot(t_b, np.cos(phase), color="#33AA33", linewidth=1.2)
axs[2].set_ylabel("BFSK")
axs[2].text(len(bits) * Tb + 0.05, 0, "1 → f₁ (4 cycles/bit)\n0 → f₂ (2 cycles/bit)\n"
            "continuous phase", fontsize=8, va="center")
bpsk = np.where(b_t == 1, 1, -1) * np.cos(2 * np.pi * fc_t * t_b)
axs[3].plot(t_b, bpsk, color="#CC4444", linewidth=1.2)
axs[3].set_ylabel("BPSK")
axs[3].text(len(bits) * Tb + 0.05, 0, "1 → 0°\n0 → 180°", fontsize=8,
            va="center")
axs[1].text(len(bits) * Tb + 0.05, 0, "1 → carrier on\n0 → carrier off",
            fontsize=8, va="center")
for ax in axs:
    for k in range(len(bits) + 1):
        ax.axvline(k * Tb, color="gray", linestyle=":", linewidth=0.8)
    ax.grid(True, axis="y", alpha=0.3)
for ax in axs[1:]:
    ax.set_ylim(-1.3, 1.3)
axs[3].set_xlabel("Time (bit periods T$_b$)")
axs[3].set_xlim(0, len(bits) * Tb)
fig.tight_layout()
save(fig, "ch02_ook_fsk_psk.png")

# --- 2.3.5 BER vs Eb/N0 (Example 2.3.5) ---
ebn0_db = np.linspace(0, 26, 521)
g = 10 ** (ebn0_db / 10)
fig, ax = plt.subplots(figsize=(11, 7))
ax.semilogy(ebn0_db, _c2_Q(np.sqrt(2 * g)), color="#2266CC", linewidth=2.2,
            label="BPSK and QPSK: Q(√(2E$_b$/N₀))")
qam_cols = {16: "#E68A00", 64: "#33AA33", 256: "#992299"}
for M, col in qam_cols.items():
    kb = np.log2(M)
    ber = (4 / kb) * (1 - 1 / np.sqrt(M)) * _c2_Q(np.sqrt(3 * kb * g / (M - 1)))
    ax.semilogy(ebn0_db, ber, color=col, linewidth=2.2,
                label=f"{M}-QAM (Gray, nearest-neighbour approx.)")
ax.axhline(1e-5, color="black", linestyle="--", linewidth=1.2)
ax.text(0.3, 1.4e-5, "Target BER = 10⁻⁵", fontsize=9)
for x_req, col in ((9.6, "#2266CC"), (13.4, "#E68A00"), (17.8, "#33AA33"),
                   (22.5, "#992299")):
    ax.plot(x_req, 1e-5, "o", color=col, markersize=7, zorder=5)
    ax.text(x_req, 4e-6, f"{x_req} dB", ha="center", va="top", fontsize=8,
            color=col)
ax.axvline(12, color="#CC4444", linestyle=":", linewidth=1.5)
ax.text(12.15, 3e-1, "Example 2.3.5:\nE$_b$/N₀ = 12 dB", fontsize=9,
        color="#CC4444", va="top")
ax.plot(12, 9.0e-9, "s", color="#2266CC", markersize=8, zorder=6)
ax.annotate("BPSK/QPSK 9.0 × 10⁻⁹ (meets)", xy=(12, 9.0e-9),
            xytext=(13.5, 2e-9), fontsize=9, color="#2266CC",
            arrowprops=dict(arrowstyle="->", color="#2266CC"))
ax.plot(12, 1.39e-4, "s", color="#E68A00", markersize=8, zorder=6)
ax.annotate("16-QAM 1.39 × 10⁻⁴ (fails)", xy=(12, 1.39e-4),
            xytext=(3.2, 3e-5), fontsize=9, color="#E68A00",
            arrowprops=dict(arrowstyle="->", color="#E68A00"))
ax.set_xlim(0, 26)
ax.set_ylim(1e-10, 1)
ax.set_xlabel("E$_b$/N₀ (dB)")
ax.set_ylabel("Bit error rate")
ax.set_title("BER vs E$_b$/N₀ for coherent detection in AWGN (§2.3.5 table and Example 2.3.5)")
ax.legend(fontsize=9, loc="lower left")
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
save(fig, "ch02_ber_curves.png")

# --- 2.3.6 MIMO channel and SVD eigen-channels (Example 2.3.6) ---
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15, 5.6))
_c1_blank(ax_a)
tx_y = [3.0, 2.0, 1.0, 0.0]
for k, yy in enumerate(tx_y):
    ax_a.plot([1.0, 1.0, 0.8, 1.2, 1.0], [yy, yy + 0.25, yy + 0.5, yy + 0.5, yy + 0.25],
              color="#2266CC", linewidth=_C1_LW)
    ax_a.plot([5.0, 5.0, 4.8, 5.2, 5.0], [yy, yy + 0.25, yy + 0.5, yy + 0.5, yy + 0.25],
              color="#33AA33", linewidth=_C1_LW)
    _c1_wire(ax_a, [(0.3, yy), (1.0, yy)], color="#2266CC")
    _c1_wire(ax_a, [(5.0, yy), (5.7, yy)], color="#33AA33")
    ax_a.text(0.2, yy, f"x{chr(0x2081 + k)}", ha="right", va="center", fontsize=11,
              color="#2266CC")
    ax_a.text(5.8, yy, f"y{chr(0x2081 + k)}", ha="left", va="center", fontsize=11,
              color="#33AA33")
for yt in tx_y:
    for yr in tx_y:
        ax_a.plot([1.0, 5.0], [yt + 0.5, yr + 0.5], color="gray",
                  linewidth=0.8, alpha=0.6)
ax_a.text(3.0, 3.85, "h$_{ij}$: 16 paths in a rich-scattering channel",
          ha="center", fontsize=10, color="gray")
ax_a.text(3.0, -0.8, "y = Hx + n,   H = UΣV$^H$  (4 × 4, full rank)",
          ha="center", fontsize=12, fontweight="bold")
ax_a.text(1.0, 4.2, "N$_t$ = 4", ha="center", fontsize=10, color="#2266CC")
ax_a.text(5.0, 4.2, "N$_r$ = 4", ha="center", fontsize=10, color="#33AA33")
ax_a.set_xlim(-0.6, 6.6)
ax_a.set_ylim(-1.3, 4.6)
ax_a.set_title("(a) Physical 4 × 4 MIMO channel")

_c1_blank(ax_b)
_c1_box(ax_b, 1.0, 1.75, 1.3, 3.9, "Precode\nx = Vs", fc="#DDEEFF", ec="#2266CC")
_c1_box(ax_b, 3.0, 1.75, 1.5, 3.9, "Channel\nH = UΣV$^H$", fc="#F2F2F2",
        ec="#666666")
_c1_box(ax_b, 5.0, 1.75, 1.3, 3.9, "Combine\nr = U$^H$y", fc="#E8F5E8", ec="#33AA33")
_c1_arrow(ax_b, (1.65, 1.75), (2.25, 1.75))
_c1_arrow(ax_b, (3.75, 1.75), (4.35, 1.75))
for k, yy in enumerate([3.2, 2.2, 1.2, 0.2]):
    _c1_arrow(ax_b, (-0.4, yy), (0.35, yy), color="#2266CC", lw=1.4, ms=10)
    ax_b.text(-0.5, yy, f"s{chr(0x2081 + k)}", ha="right", va="center",
              fontsize=10, color="#2266CC")
y_eq = [3.2, 2.2, 1.2, 0.2]
sig_lab = ["σ₁", "σ₂", "σ₃", "σ₄"]
for k, yy in enumerate(y_eq):
    _c1_arrow(ax_b, (5.65, yy), (6.4, yy), color="#33AA33", lw=1.4, ms=10)
    ax_b.text(7.6, yy, f"r{chr(0x2081 + k)} = {sig_lab[k]}·s{chr(0x2081 + k)} + n{chr(0x2081 + k)}",
              ha="left", va="center", fontsize=10)
    ax_b.add_patch(plt.Circle((7.0, yy), 0.28, facecolor="white",
                              edgecolor="black", linewidth=1.2, zorder=4))
    ax_b.text(7.0, yy, "×" + sig_lab[k], ha="center", va="center", fontsize=8,
              zorder=5)
    _c1_wire(ax_b, [(6.4, yy), (6.72, yy)])
    _c1_wire(ax_b, [(7.28, yy), (7.55, yy)])
ax_b.text(4.6, -0.75, "SVD turns H into min(N$_t$, N$_r$) = 4 parallel, "
          "non-interfering eigen-channels\nC = Σ log₂(1 + σ$_i$² P$_i$/N₀); "
          "Example 2.3.6: 4 streams × 433.3 Mbps = 1,733 Mbps",
          ha="center", va="top", fontsize=10)
ax_b.set_xlim(-1.2, 10.6)
ax_b.set_ylim(-1.7, 4.2)
ax_b.set_title("(b) Equivalent parallel eigen-channels")
fig.tight_layout()
save(fig, "ch02_mimo_svd.png")

# --- 2.5.1 OFDM subcarriers and cyclic prefix (Example 2.5.1) ---
fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(12, 8.2))
df_o = 312.5                       # kHz
f_o = np.linspace(-4.5 * df_o, 4.5 * df_o, 3000)
cols_o = ["#2266CC", "#CC4444", "#33AA33", "#E68A00", "#992299", "#1B9E9E",
          "#8C564B"]
for k, c in zip(range(-3, 4), cols_o):
    ax_a.plot(f_o / 1e3, np.sinc((f_o - k * df_o) / df_o), color=c, linewidth=1.8)
    ax_a.plot(k * df_o / 1e3, 1, "o", color=c, markersize=5)
ax_a.axhline(0, color="black", linewidth=0.8)
for k in range(-3, 4):
    ax_a.axvline(k * df_o / 1e3, color="gray", linestyle=":", linewidth=0.8)
ax_a.annotate("", xy=(0, 1.12), xytext=(df_o / 1e3, 1.12),
              arrowprops=dict(arrowstyle="<->", color="black", lw=1.2))
ax_a.text(df_o / 2e3, 1.15, "Δf = 312.5 kHz", ha="center", va="bottom",
          fontsize=10)
ax_a.text(-1.4, 0.75, "Each subcarrier peaks where\nevery other one is zero:\n"
          "orthogonal, no guard bands", fontsize=9,
          bbox=dict(facecolor="white", edgecolor="gray", alpha=0.9))
ax_a.set_xlim(-1.45, 1.45)
ax_a.set_ylim(-0.3, 1.32)
ax_a.set_xlabel("Frequency offset (MHz)")
ax_a.set_ylabel("Amplitude")
ax_a.set_title("(a) Overlapping sinc spectra of 7 of the 64 subcarriers "
               "(802.11a, Example 2.5.1)")
ax_a.grid(True, alpha=0.3)

rng = np.random.default_rng(7)
Tu, Tg = 3.2, 0.8                  # us
t_u = np.linspace(0, Tu, 641)
ks = np.arange(1, 9)
amps = rng.normal(size=ks.size) + 1j * rng.normal(size=ks.size)
sym = np.real(sum(a * np.exp(2j * np.pi * k * t_u / Tu) for a, k in zip(amps, ks)))
sym /= np.max(np.abs(sym))
n_g = int(round(Tg / Tu * (t_u.size - 1)))
cp = sym[-n_g - 1:]
t_cp = np.linspace(0, Tg, cp.size)
ax_b.axvspan(0, Tg, color="#E68A00", alpha=0.2)
ax_b.axvspan(Tu, Tu + Tg, facecolor="#E68A00", alpha=0.12, hatch="//",
             edgecolor="#E68A00")
ax_b.plot(t_cp, cp, color="#E68A00", linewidth=2, label="Cyclic prefix (copy)")
ax_b.plot(Tg + t_u, sym, color="#2266CC", linewidth=1.6,
          label="Useful symbol T = 1/Δf = 3.2 µs")
ax_b.annotate("", xy=(Tg / 2, 1.15), xytext=(Tu + Tg / 2, 1.15),
              arrowprops=dict(arrowstyle="-|>", color="#E68A00", lw=1.6,
                              connectionstyle="arc3,rad=0.1"))
ax_b.text((Tu + Tg) / 2, 1.98, "last 0.8 µs copied to the front", ha="center",
          fontsize=9, color="#E68A00")
for x0, x1, lab in ((0, Tg, "T$_g$ = 0.8 µs"), (Tg, Tg + Tu, "T = 3.2 µs"),
                    (0, Tg + Tu, "T$_{total}$ = 4.0 µs")):
    yy = -1.35 if lab != "T$_{total}$ = 4.0 µs" else -1.75
    ax_b.annotate("", xy=(x0, yy), xytext=(x1, yy),
                  arrowprops=dict(arrowstyle="<->", color="black", lw=1.1))
    ax_b.text((x0 + x1) / 2, yy - 0.06, lab, ha="center", va="top", fontsize=9)
ax_b.set_xlim(-0.1, 4.1)
ax_b.set_ylim(-2.15, 2.6)
ax_b.set_yticks([])
ax_b.set_xlabel("Time (µs)")
ax_b.set_title("(b) One OFDM symbol: a multipath echo shorter than T$_g$ "
               "falls inside the prefix and causes no ISI")
ax_b.legend(fontsize=9, loc="upper right")
ax_b.grid(True, axis="x", alpha=0.3)
fig.tight_layout()
save(fig, "ch02_ofdm.png")

# --- 2.5.2 T1 and STS-1 frame structures (Example 2.5.2) ---
fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(13, 8.5),
                                 gridspec_kw=dict(height_ratios=[0.8, 1.6]))
_c1_blank(ax_a)
ax_a.set_aspect("auto")
ax_a.add_patch(_c1p.Rectangle((0, 0), 1, 1, facecolor="#FFF0DD",
                              edgecolor="#E68A00", linewidth=1.5))
ax_a.text(0.5, 0.5, "F", ha="center", va="center", fontsize=10,
          fontweight="bold")
for s in range(24):
    x0 = 1 + s * 8
    ax_a.add_patch(_c1p.Rectangle((x0, 0), 8, 1,
                                  facecolor="#DDEEFF" if s % 2 == 0 else "#C7DDF5",
                                  edgecolor="#2266CC", linewidth=1))
    ax_a.text(x0 + 4, 0.5, f"{s + 1}", ha="center", va="center", fontsize=8)
ax_a.annotate("", xy=(0, 1.35), xytext=(193, 1.35),
              arrowprops=dict(arrowstyle="<->", color="black", lw=1.1))
ax_a.text(96.5, 1.45, "193 bits = 1 framing bit + 24 time slots × 8 bits;  "
          "125 µs (8,000 frames/s)  →  193 × 8,000 = 1.544 Mbps",
          ha="center", va="bottom", fontsize=10)
ax_a.text(5, -0.35, "each slot = one DS-0 sample (8 bits × 8,000/s = 64 kbps)",
          ha="left", va="top", fontsize=9)
ax_a.set_xlim(-2, 195)
ax_a.set_ylim(-0.9, 2.1)
ax_a.set_title("(a) DS-1 (T1) frame")

_c1_blank(ax_b)
ax_b.set_aspect("auto")
for r in range(9):
    yy = 8 - r
    fc_toh = "#FFF0DD" if r < 3 else "#FBE3C4"
    ax_b.add_patch(_c1p.Rectangle((0, yy), 3, 1, facecolor=fc_toh,
                                  edgecolor="#E68A00", linewidth=0.8))
    ax_b.add_patch(_c1p.Rectangle((3, yy), 1, 1, facecolor="#F5E6F5",
                                  edgecolor="#992299", linewidth=0.8))
    ax_b.add_patch(_c1p.Rectangle((4, yy), 86, 1, facecolor="#E8F5E8",
                                  edgecolor="#33AA33", linewidth=0.8))
for c in range(5, 90, 1):
    ax_b.plot([c, c], [0, 9], color="#33AA33", linewidth=0.2, alpha=0.5)
ax_b.text(1.5, 7.5, "Section\nOH\n(rows\n1–3)", ha="center", va="center",
          fontsize=7)
ax_b.text(1.5, 3.0, "Line OH\n(rows 4–9)", ha="center", va="center", fontsize=7)
ax_b.text(3.5, 4.5, "Path OH", ha="center", va="center", fontsize=7,
          rotation=90)
ax_b.text(47, 4.5, "Synchronous payload envelope (SPE): 87 columns × 9 rows "
          "= 783 bytes\n(1 path-overhead column + 86 payload columns; carries "
          "28 VT1.5s = 28 DS-1s)",
          ha="center", va="center", fontsize=10,
          bbox=dict(facecolor="white", edgecolor="#33AA33", alpha=0.9))
ax_b.annotate("", xy=(0, 9.4), xytext=(3, 9.4),
              arrowprops=dict(arrowstyle="<->", color="#E68A00", lw=1.1))
ax_b.text(1.5, 9.55, "TOH: 3 columns\n= 27 bytes/frame", ha="left", va="bottom",
          fontsize=8, color="#E68A00")
ax_b.annotate("", xy=(0, 11.0), xytext=(90, 11.0),
              arrowprops=dict(arrowstyle="<->", color="black", lw=1.1))
ax_b.text(45, 11.1, "90 columns × 9 rows = 810 bytes, sent row by row every "
          "125 µs  →  810 × 8 × 8,000 = 51.84 Mbps", ha="center",
          va="bottom", fontsize=10)
ax_b.annotate("", xy=(-1.2, 0), xytext=(-1.2, 9),
              arrowprops=dict(arrowstyle="<->", color="black", lw=1.1))
ax_b.text(-1.6, 4.5, "9 rows", ha="right", va="center", fontsize=9,
          rotation=90)
ax_b.text(45, -0.4, "Payload capacity (810 − 27) × 8 × 8,000 = 50.112 Mbps;  "
          "OC-48 = 48 × 51.84 = 2,488.32 Mbps (Example 2.5.2)",
          ha="center", va="top", fontsize=10)
ax_b.set_xlim(-3.5, 91)
ax_b.set_ylim(-1.4, 12.4)
ax_b.set_title("(b) SONET STS-1 frame")
fig.tight_layout()
save(fig, "ch02_tdm_frames.png")

# --- 2.5.4 OFDMA resource grid (Example 2.5.4) ---
fig, ax = plt.subplots(figsize=(12, 7))
n_sym, n_rb = 14, 50
user_rb = [("User A: 30 RBs, 64-QAM 3/4 → 17.82 Mbps", 30, "#2266CC"),
           ("User B: 15 RBs, 16-QAM 1/2 → 3.96 Mbps", 15, "#33AA33"),
           ("User C: 5 RBs, QPSK 1/3 → 0.44 Mbps", 5, "#E68A00")]
ax.add_patch(_c1p.Rectangle((0, 0), 3, n_rb, facecolor="#DDDDDD",
                            edgecolor="gray", hatch="xx", linewidth=0.8,
                            label="Control + reference (3 of 14 symbols)"))
rb0 = 0
for lab, nrb, col in user_rb:
    ax.add_patch(_c1p.Rectangle((3, rb0), n_sym - 3, nrb, facecolor=col,
                                alpha=0.55, edgecolor=col, linewidth=1.2,
                                label=lab))
    ax.text(3 + (n_sym - 3) / 2, rb0 + nrb / 2,
            f"{lab.split(':')[0]}\n{nrb} RBs × 12 = {nrb * 12} subcarriers",
            ha="center", va="center", fontsize=10, fontweight="bold")
    rb0 += nrb
for s in range(n_sym + 1):
    ax.axvline(s, color="white", linewidth=0.6)
for r in range(n_rb + 1):
    ax.axhline(r, color="white", linewidth=0.4)
ax.axvline(7, color="black", linewidth=1.2, linestyle="--")
ax.text(3.5, n_rb + 0.6, "slot 1 (0.5 ms)", ha="center", fontsize=9)
ax.text(10.5, n_rb + 0.6, "slot 2 (0.5 ms)", ha="center", fontsize=9)
ax.set_xlim(0, n_sym)
ax.set_ylim(0, n_rb + 2.2)
ax.set_xticks(np.arange(0, n_sym + 1, 1))
ax.set_yticks(np.arange(0, n_rb + 1, 5))
ax.set_xlabel("Time: OFDM symbols in one 1 ms subframe (11 carry data)")
ax.set_ylabel("Frequency: resource blocks (12 × 15 kHz = 180 kHz each)")
ax.set_title("LTE OFDMA resource grid, 10 MHz = 50 RBs = 600 subcarriers "
             "(Example 2.5.4: total 22.22 Mbps)")
ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
fig.tight_layout()
save(fig, "ch02_ofdma_grid.png")

# --- 2.7.3 Receiver cascade and link-budget level diagrams (Ex 2.7.2-2.7.3) ---
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15, 6))
# Linear F and G as rounded in Example 2.7.2: LNA 1.413 / 100, cable 2.0 / 0.5,
# mixer 6.31.
stages_ok = [("LNA", 1.413, 100.0), ("Cable", 2.0, 0.5), ("Mixer", 6.31, 1.0)]
stages_bad = [("Cable", 2.0, 0.5), ("LNA", 1.413, 100.0), ("Mixer", 6.31, 1.0)]


def _c2_cascade(stages):
    F_tot, G_cum, out = 0.0, 1.0, []
    for k, (_, F, G) in enumerate(stages):
        F_tot = F if k == 0 else F_tot + (F - 1) / G_cum
        G_cum *= G
        out.append(10 * np.log10(F_tot))
    return out


for stages, col, lab in ((stages_ok, "#33AA33", "LNA first (Example 2.7.2)"),
                         (stages_bad, "#CC4444", "Cable first (part d)")):
    nf_c = _c2_cascade(stages)
    xs = np.arange(1, len(stages) + 1)
    ax_a.plot(xs, nf_c, "-o", color=col, linewidth=2.2, markersize=8,
              label=lab)
    for x, v, (nm, _, _) in zip(xs, nf_c, stages):
        ax_a.text(x, v + 0.15, f"+ {nm}\n{v:.2f} dB", ha="center",
                  va="bottom", fontsize=9, color=col)
ax_a.set_xlim(0.5, 3.5)
ax_a.set_ylim(0, 6)
ax_a.set_xticks([1, 2, 3])
ax_a.set_xticklabels(["after stage 1", "after stage 2", "after stage 3"])
ax_a.set_ylabel("Cumulative noise figure (dB, Friis)")
ax_a.set_title("(a) Example 2.7.2: cumulative NF along the chain\n"
               "1.84 dB (T$_e$ = 153 K) vs 4.67 dB (T$_e$ = 560 K)")
ax_a.legend(fontsize=9, loc="upper left")
ax_a.grid(True, alpha=0.3)

lv = [("Satellite\nEIRP", 52.0), ("After free-space\nloss −205.5 dB", 52.0 - 205.5),
      ("After 60 cm dish\n+36.0 dBi = C", 52.0 - 205.5 + 36.0)]
xs = np.arange(len(lv))
ys = [v for _, v in lv]
ax_b.plot(xs, ys, "-o", color="#2266CC", linewidth=2.2, markersize=8,
          label="Carrier power C")
for x, (nm, v) in zip(xs, lv):
    below = x == 1
    ax_b.text(x, v - 7 if below else v + 7, f"{nm}\n{v:.1f} dBW", ha="center",
              va="top" if below else "bottom", fontsize=9)
N_dbw = -228.6 + 10 * np.log10(150) + 10 * np.log10(27e6)
ax_b.axhline(N_dbw, color="#CC4444", linestyle="--", linewidth=1.5,
             label=f"Noise N = k + 10 log T + 10 log B = {N_dbw:.1f} dBW")
ax_b.axhline(N_dbw + 5.5, color="#E68A00", linestyle=":", linewidth=1.5,
             label="Threshold: N + 5.5 dB (DVB-S2 QPSK 3/4)")
xc = 2.25
ax_b.annotate("", xy=(xc, ys[-1]), xytext=(xc, N_dbw),
              arrowprops=dict(arrowstyle="<->", color="black", lw=1.2))
ax_b.text(xc, N_dbw - 4, f"C/N = {ys[-1] - N_dbw:.1f} dB", fontsize=10,
          ha="center", va="top")
xm2 = xc + 0.45
ax_b.annotate("", xy=(xm2, ys[-1]), xytext=(xm2, N_dbw + 5.5),
              arrowprops=dict(arrowstyle="<->", color="#E68A00", lw=1.2))
ax_b.text(xm2 + 0.05, ys[-1] + 12, "rain\nmargin\n9.5 dB", fontsize=9,
          ha="left", va="center", color="#E68A00")
ax_b.set_xlim(-0.4, 3.35)
ax_b.set_ylim(-205, 90)
ax_b.set_xticks(xs)
ax_b.set_xticklabels(["transmit", "path", "receive"])
ax_b.set_ylabel("Level (dBW)")
ax_b.set_title("(b) Example 2.7.3: Ku-band downlink level diagram\n"
               "(G/T = 14.2 dB/K, 27 MHz transponder)")
ax_b.legend(fontsize=8, loc="upper right")
ax_b.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch02_link_budget.png")


# ============================================================
# Chapter 3: Semiconductors
# ============================================================
print("Chapter 3: Semiconductors")

# --- 3.1.1 Energy Band Diagram ---
fig, axes = plt.subplots(1, 3, figsize=(12, 5))

materials = [
    ("Conductor\n(Copper)", 0, True),
    ("Semiconductor\n(Silicon, $E_g$ = 1.12 eV)", 1.12, False),
    ("Insulator\n(SiO\u2082, $E_g$ \u2248 9 eV)", 9.0, False),
]

for ax, (title, eg, overlap) in zip(axes, materials):
    ax.set_xlim(0, 10)
    ax.set_ylim(-2, 16)  # insulator CB top is 15
    ax.set_xticks([])
    ax.set_yticks([])
    if ax == axes[0]:
        ax.set_ylabel("Energy (eV)", fontsize=10)
    ax.set_title(title, fontsize=10, fontweight="bold")

    if overlap:
        ax.fill_between([1, 9], 2, 6, color="#4a90d9", alpha=0.5)
        ax.text(5, 4.0, "Valence\nBand", ha="center", va="center",
                fontsize=9, fontweight="bold", color="#1a3d6e")
        ax.fill_between([1, 9], 4.5, 8.5, color="#e8a040", alpha=0.4)
        ax.text(5, 7.5, "Conduction\nBand", ha="center", va="center",
                fontsize=9, fontweight="bold", color="#8b5e00")
        ax.annotate("Overlap", xy=(5, 5.25), fontsize=9, ha="center",
                    va="center", color="#cc3333", fontweight="bold")
        ax.annotate("", xy=(7.5, 6), xytext=(7.5, 4.5),
                    arrowprops=dict(arrowstyle="<->", color="#cc3333",
                                    linewidth=1.5))
        ax.axhline(y=5.25, xmin=0.1, xmax=0.9, color="black",
                    linestyle="--", linewidth=1.2)
        ax.text(9.2, 5.25, r"$E_F$", fontsize=10, va="center")
    else:
        vb_top = 4.0
        vb_bottom = 1.0
        ax.fill_between([1, 9], vb_bottom, vb_top, color="#4a90d9",
                        alpha=0.5)
        ax.text(5, (vb_top + vb_bottom) / 2, "Valence\nBand",
                ha="center", va="center", fontsize=9, fontweight="bold",
                color="#1a3d6e")

        cb_bottom = vb_top + eg * (8.0 / 9.0)
        cb_top = cb_bottom + 3.0
        ax.fill_between([1, 9], cb_bottom, cb_top, color="#e8a040",
                        alpha=0.3)
        ax.text(5, (cb_top + cb_bottom) / 2, "Conduction\nBand",
                ha="center", va="center", fontsize=9, fontweight="bold",
                color="#8b5e00")

        mid_x = 5
        ax.annotate("", xy=(mid_x + 3, cb_bottom),
                    xytext=(mid_x + 3, vb_top),
                    arrowprops=dict(arrowstyle="<->", color="#cc3333",
                                    linewidth=1.5))
        gap_label = (r"$E_g$" + f" = {eg} eV") if eg < 5 else (r"$E_g$" + f" \u2248 {eg:.0f} eV")
        ax.text(mid_x + 3.2, (vb_top + cb_bottom) / 2, gap_label,
                fontsize=9, va="center", ha="left", color="#cc3333",
                fontweight="bold")

        ax.fill_between([1, 9], vb_top, cb_bottom, color="#ffcccc",
                        alpha=0.3, hatch="//")
        ax.text(2.5, (vb_top + cb_bottom) / 2, "Bandgap",
                ha="center", va="center", fontsize=8, color="#cc3333",
                style="italic")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)

fig.suptitle("Energy Band Diagrams: Conductor vs Semiconductor vs Insulator",
              fontsize=12, fontweight="bold", y=1.02)
fig.tight_layout()
save(fig, "ch03_energy_bands.png")

# --- 3.3 PN Junction I-V Curve ---
I_S = 2e-14   # reverse saturation current (A)
V_T = 0.02585  # thermal voltage at 300 K (V)

V_fwd = np.linspace(0, 0.85, 2000)
V_rev = np.linspace(-2.0, 0, 500)
V_full = np.concatenate([V_rev, V_fwd[1:]])

I_n1_full = I_S * (np.exp(V_full / (1 * V_T)) - 1)
I_n2_full = I_S * (np.exp(V_full / (2 * V_T)) - 1)

I_n1_clip = np.clip(I_n1_full, -1e-10, 1.0)  # exits the 100 mA top, no flat
I_n2_clip = np.clip(I_n2_full, -1e-10, 1.0)

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 5))

ax_a.plot(V_full * 1000, I_n1_clip * 1000, "b-", linewidth=2,
          label="n = 1 (ideal)")
ax_a.plot(V_full * 1000, I_n2_clip * 1000, "r--", linewidth=2,
          label="n = 2 (\u2248 0 here: 0.27 \u03bcA at 0.85 V; see log panel)")
ax_a.axhline(y=0, color="black", linewidth=0.5)
ax_a.axvline(x=0, color="black", linewidth=0.5)

knee_v = 700  # mV
knee_idx = np.argmin(np.abs(V_full * 1000 - knee_v))
knee_i = I_n1_clip[knee_idx] * 1000
ax_a.plot(knee_v, knee_i, "ko", markersize=8, zorder=5)
ax_a.annotate(f"Knee \u2248 0.7 V\n({knee_i:.1f} mA)",
              xy=(knee_v, knee_i),
              xytext=(-250, 45), ha="center",
              fontsize=9, color="black",
              arrowprops=dict(arrowstyle="->", color="black"),
              bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                        alpha=0.8))

ax_a.annotate(r"$I_S$" + f" \u2248 {I_S:.0e} A\n(leakage)",
              xy=(-1500, -I_S * 1000),
              xytext=(-1500, 20),
              fontsize=9, color="gray",
              arrowprops=dict(arrowstyle="->", color="gray"))

ax_a.set_xlabel("Voltage (mV)", fontsize=10)
ax_a.set_ylabel("Current (mA)", fontsize=10)
ax_a.set_title("PN Junction I-V (Linear Scale)", fontsize=11,
                fontweight="bold")
ax_a.legend(fontsize=9, loc="upper left")
ax_a.grid(True, alpha=0.3)
ax_a.set_xlim(-2100, 900)
ax_a.set_ylim(-5, 100)

V_log = np.linspace(0.1, 0.80, 1500)
I_n1_log = I_S * (np.exp(V_log / (1 * V_T)) - 1)
I_n2_log = I_S * (np.exp(V_log / (2 * V_T)) - 1)

ax_b.semilogy(V_log * 1000, I_n1_log, "b-", linewidth=2,
              label="n = 1 (ideal)")
ax_b.semilogy(V_log * 1000, I_n2_log, "r--", linewidth=2,
              label="n = 2 (recombination)")

ax_b.annotate("Slope = q/(nkT)\nn=1: 38.7 /V\nn=2: 19.3 /V",
              xy=(350, 1e-6), fontsize=9,
              bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow",
                        alpha=0.8))

ax_b.axvline(x=knee_v, color="gray", linestyle=":", alpha=0.7)
ax_b.text(knee_v + 10, 1e-12, "0.7 V", fontsize=9, color="gray",
          rotation=90, va="bottom")

ax_b.set_xlabel("Voltage (mV)", fontsize=10)
ax_b.set_ylabel("Current (A)", fontsize=10)
ax_b.set_title("PN Junction I-V (Log Scale \u2014 Forward Bias)",
                fontsize=11, fontweight="bold")
ax_b.legend(fontsize=9, loc="upper left")
ax_b.grid(True, alpha=0.3, which="both")
ax_b.set_xlim(100, 820)
ax_b.set_ylim(1e-14, 1)

fig.tight_layout()
save(fig, "ch03_pn_junction.png")

# --- 3.5.2 MOSFET Characteristics ---
V_th = 1.0       # threshold voltage (V)
k_n = 1.0e-3     # transconductance parameter (A/V^2)

V_DS = np.linspace(0, 8, 500)
V_GS_values = [2.0, 3.0, 4.0, 5.0]
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 5))

for v_gs, color in zip(V_GS_values, colors):
    v_ov = v_gs - V_th
    I_D = np.where(
        V_DS < v_ov,
        k_n * ((v_gs - V_th) * V_DS - 0.5 * V_DS**2),
        0.5 * k_n * (v_gs - V_th)**2
    )
    ax_a.plot(V_DS, I_D * 1000, color=color, linewidth=2,
              label=rf"$V_{{GS}}$ = {v_gs:.0f} V")

v_ds_boundary = np.linspace(0, max(V_GS_values) - V_th, 200)
i_boundary = 0.5 * k_n * v_ds_boundary**2
ax_a.plot(v_ds_boundary, i_boundary * 1000, "k--", linewidth=1.5,
          alpha=0.6, label=r"$V_{DS} = V_{GS} - V_{th}$")

ax_a.text(1.0, 7.0, "Linear\n(Triode)", fontsize=9, ha="center",
          style="italic", color="gray")
ax_a.text(5.5, 7.0, "Saturation", fontsize=9, ha="center",
          style="italic", color="gray")

ax_a.set_xlabel(r"$V_{DS}$ (V)", fontsize=10)
ax_a.set_ylabel(r"$I_D$ (mA)", fontsize=10)
ax_a.set_title("MOSFET Output Characteristics", fontsize=11,
                fontweight="bold")
ax_a.legend(fontsize=9, loc="center right")
ax_a.grid(True, alpha=0.3)
ax_a.set_xlim(0, 8)
ax_a.set_ylim(0, 9)

V_GS_sweep = np.linspace(0, 6, 500)
V_DS_fixed = 5.0

I_D_transfer = np.where(
    V_GS_sweep <= V_th,
    0,
    np.where(
        V_DS_fixed < (V_GS_sweep - V_th),
        k_n * ((V_GS_sweep - V_th) * V_DS_fixed - 0.5 * V_DS_fixed**2),
        0.5 * k_n * (V_GS_sweep - V_th)**2
    )
)

ax_b.plot(V_GS_sweep, I_D_transfer * 1000, "b-", linewidth=2.5)

ax_b.axvline(x=V_th, color="red", linestyle="--", linewidth=1.2,
             alpha=0.7)
ax_b.annotate(rf"$V_{{th}}$ = {V_th:.0f} V",
              xy=(V_th, 0.3),
              xytext=(V_th + 0.25, 3.2),
              fontsize=10, color="red", fontweight="bold",
              arrowprops=dict(arrowstyle="->", color="red"))

ax_b.annotate(r"$I_D = (k_n/2)(V_{GS} - V_{th})^2$",
              xy=(3.5, 0.5 * k_n * (3.5 - V_th)**2 * 1000),
              xytext=(1.5, 7.5),
              fontsize=10, color="blue",
              bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                        alpha=0.8))

for v_gs in [2.0, 3.0, 4.0, 5.0]:
    i_d = 0.5 * k_n * (v_gs - V_th)**2 * 1000
    ax_b.plot(v_gs, i_d, "ko", markersize=5, zorder=5)
    ax_b.text(v_gs - 0.12, i_d + 0.25, f"{i_d:.1f} mA", fontsize=8, ha="right",
              color="black")

ax_b.set_xlabel(r"$V_{GS}$ (V)", fontsize=10)
ax_b.set_ylabel(r"$I_D$ (mA)", fontsize=10)
ax_b.set_title(rf"MOSFET Transfer Characteristic ($V_{{DS}}$ = {V_DS_fixed:.0f} V)",
                fontsize=11, fontweight="bold")
ax_b.grid(True, alpha=0.3)
ax_b.set_xlim(0, 6)
ax_b.set_ylim(0, 13)

fig.tight_layout()
save(fig, "ch03_mosfet.png")


# ============================================================
# Chapter 7: Circuit Analysis
# ============================================================
print("Chapter 7: Circuit Analysis")

# --- 7.7.1 Impedance ---
R_rl = 100; L_rl = 50e-3
f_rl = np.linspace(1, 1000, 1000)
omega_rl = 2 * np.pi * f_rl
X_L = omega_rl * L_rl
Z_mag_rl = np.sqrt(R_rl**2 + X_L**2)
Z_phase_rl = np.degrees(np.arctan2(X_L, R_rl))
f_ex = 60; omega_ex = 2*np.pi*f_ex
Z_ex = np.sqrt(R_rl**2 + (omega_ex*L_rl)**2)
theta_ex = np.degrees(np.arctan2(omega_ex*L_rl, R_rl))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax1.plot(f_rl, Z_mag_rl, "b-", linewidth=2)
ax1.axhline(y=R_rl, color="gray", linestyle="--", alpha=0.6, label="R = 100 Ω")
ax1.plot(f_ex, Z_ex, "ro", markersize=8, label="60 Hz: |Z| = 101.76 Ω")
ax1.set_ylabel("|Z| (Ω)"); ax1.set_title("Series RL Impedance vs Frequency (R = 100 Ω, L = 50 mH)")
ax1.legend(); ax1.grid(True, alpha=0.3)
ax2.plot(f_rl, Z_phase_rl, "r-", linewidth=2)
ax2.plot(f_ex, theta_ex, "ro", markersize=8, label="60 Hz: θ = 10.68°")
ax2.set_xlabel("Frequency (Hz)"); ax2.set_ylabel("Phase Angle (°)"); ax2.set_ylim(0, 90)
ax2.legend(); ax2.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch07_impedance_rl.png")

# --- 7.7.2 Resonance ---
R_r = 10; L_r = 1e-3; C_r = 10e-9
f0_r = 1/(2*np.pi*np.sqrt(L_r*C_r))
Q_r = (1/R_r)*np.sqrt(L_r/C_r); BW_r = f0_r/Q_r
f_r = np.linspace(10e3, 100e3, 5000)
omega_r = 2*np.pi*f_r
X_r = omega_r*L_r - 1/(omega_r*C_r)
Z_mag_r = np.sqrt(R_r**2 + X_r**2)
Z_phase_r = np.degrees(np.arctan2(X_r, R_r))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax1.semilogy(f_r/1e3, Z_mag_r, "b-", linewidth=2)
ax1.axvline(x=f0_r/1e3, color="red", linestyle="--", alpha=0.6, label=f"f₀ = {f0_r/1e3:.1f} kHz")
ax1.axhline(y=R_r, color="gray", linestyle=":", alpha=0.6, label=f"R = {R_r} Ω (minimum)")
f_low=(f0_r-BW_r/2)/1e3; f_high=(f0_r+BW_r/2)/1e3
ax1.axvspan(f_low, f_high, alpha=0.15, color="green", label="BW = 1,591 Hz, Q = 31.62")
ax1.set_ylabel("|Z| (Ω)"); ax1.set_title(f"Series RLC Resonance (R={R_r} Ω, L={L_r*1e3} mH, C={C_r*1e9} nF)")
ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3, which="both")
ax2.plot(f_r/1e3, Z_phase_r, "r-", linewidth=2)
ax2.axhline(y=0, color="gray", linestyle=":", alpha=0.6)
ax2.axvline(x=f0_r/1e3, color="red", linestyle="--", alpha=0.6)
ax2.set_xlabel("Frequency (kHz)"); ax2.set_ylabel("Phase Angle (°)"); ax2.set_ylim(-90, 90)
ax2.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch07_resonance_rlc.png")

# --- 7.8.1 RC Charging ---
R_rc=47e3; C_rc=10e-6; Vs_rc=9; tau_rc=R_rc*C_rc
t_rc = np.linspace(0, 5*tau_rc, 500)
Vc_rc = Vs_rc*(1-np.exp(-t_rc/tau_rc))
Vc_at_tau = Vs_rc*(1-np.exp(-1)); Vc_05 = Vs_rc*(1-np.exp(-0.5/tau_rc))

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(t_rc, Vc_rc, "b-", linewidth=2, label="Vc(t) = 9(1 − e⁻ᵗ/⁰·⁴⁷)")
ax.axhline(y=Vs_rc, color="gray", linestyle="--", alpha=0.5, label="Vs = 9 V")
ax.plot(tau_rc, Vc_at_tau, "go", markersize=10, zorder=5)
ax.annotate(f"τ = {tau_rc:.2f} s\nVc = {Vc_at_tau:.2f} V (63.2%)", xy=(tau_rc, Vc_at_tau),
            xytext=(0.10, 2.8), fontsize=10, arrowprops=dict(arrowstyle="->", color="green"), color="green")
ax.plot(0.5, Vc_05, "ro", markersize=10, zorder=5)
ax.annotate(f"t = 0.5 s\nVc = {Vc_05:.2f} V", xy=(0.5, Vc_05), xytext=(1.15, 7.15),
            fontsize=10, arrowprops=dict(arrowstyle="->", color="red"), color="red")
ax.axvline(x=5*tau_rc, color="orange", linestyle=":", alpha=0.6, label=f"5τ = {5*tau_rc:.2f} s (≈99.3%)")
ax.set_xlabel("Time (s)"); ax.set_ylabel("Capacitor Voltage (V)")
ax.set_title("RC Charging Curve (R = 47 kΩ, C = 10 μF, Vs = 9 V)")
ax.legend(); ax.grid(True, alpha=0.3); ax.set_xlim(0, 5*tau_rc); ax.set_ylim(0, 10)
fig.tight_layout()
save(fig, "ch07_rc_charging.png")

# --- 7.8.2 RL Transient ---
R_rl2=50; L_rl2=200e-3; Vs_rl2=24; tau_rl2=L_rl2/R_rl2; Iss=Vs_rl2/R_rl2
t_rl2 = np.linspace(0, 5*tau_rl2, 500)
I_rl2 = Iss*(1-np.exp(-t_rl2/tau_rl2)); VL_rl2 = Vs_rl2*np.exp(-t_rl2/tau_rl2)
t_ex2=2e-3; I_ex2=Iss*(1-np.exp(-t_ex2/tau_rl2)); VL_ex2=Vs_rl2*np.exp(-t_ex2/tau_rl2)

fig, ax1 = plt.subplots(figsize=(10, 5))
ax2 = ax1.twinx()
l1, = ax1.plot(t_rl2*1e3, I_rl2*1e3, "b-", linewidth=2, label="I(t)")
ax1.set_xlabel("Time (ms)"); ax1.set_ylabel("Current (mA)", color="blue"); ax1.tick_params(axis="y", labelcolor="blue")
l2, = ax2.plot(t_rl2*1e3, VL_rl2, "r-", linewidth=2, label="V_L(t)")
ax2.set_ylabel("Inductor Voltage (V)", color="red"); ax2.tick_params(axis="y", labelcolor="red")
ax1.plot(2, I_ex2*1e3, "bo", markersize=8, zorder=5)
ax2.plot(2, VL_ex2, "ro", markersize=8, zorder=5)
ax1.annotate(f"t=2 ms: I={I_ex2*1e3:.1f} mA", xy=(2, I_ex2*1e3), xytext=(6, I_ex2*1e3),
             fontsize=9, arrowprops=dict(arrowstyle="->", color="blue"), color="blue")
ax2.annotate(f"t=2 ms: V_L={VL_ex2:.2f} V", xy=(2, VL_ex2), xytext=(6, VL_ex2+2),
             fontsize=9, arrowprops=dict(arrowstyle="->", color="red"), color="red")
ax1.set_title("RL Circuit Transient (R = 50 Ω, L = 200 mH, Vs = 24 V, τ = 4 ms)")
ax1.legend([l1, l2], ["I(t)", "V_L(t)"], loc="center right"); ax1.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch07_rl_transient.png")

# --- 7.8.3 RLC Underdamped ---
R_rlc=100; L_rlc=10e-3; C_rlc=1e-6
omega0=1/np.sqrt(L_rlc*C_rlc); zeta=R_rlc/(2*np.sqrt(L_rlc/C_rlc))
omega_d=omega0*np.sqrt(1-zeta**2); sigma=zeta*omega0
t_rlc = np.linspace(0, 2e-3, 1000)
env = np.exp(-sigma*t_rlc); phi=np.arccos(zeta)
Vc = 1.0*(1-(1/np.sqrt(1-zeta**2))*env*np.sin(omega_d*t_rlc+phi))
env_u = 1.0*(1+(1/np.sqrt(1-zeta**2))*env)
env_l = 1.0*(1-(1/np.sqrt(1-zeta**2))*env)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(t_rlc*1e3, Vc, "b-", linewidth=2, label="Vc(t) — underdamped (ζ = 0.5)")
ax.plot(t_rlc*1e3, env_u, "r--", alpha=0.5, linewidth=1, label="Envelope")
ax.plot(t_rlc*1e3, env_l, "r--", alpha=0.5, linewidth=1)
ax.axhline(y=1.0, color="gray", linestyle=":", alpha=0.6, label="Steady state")
T_d=2*np.pi/omega_d
ax.annotate(f"T_d = {T_d*1e3:.3f} ms\n(f_d = {omega_d/(2*np.pi):.0f} Hz)",
            xy=(T_d*1e3, Vc[int(T_d/t_rlc[-1]*len(t_rlc))]), xytext=(1.2, 1.35),
            fontsize=9, arrowprops=dict(arrowstyle="->", color="green"), color="green")
ax.set_xlabel("Time (ms)"); ax.set_ylabel("Normalized Capacitor Voltage")
ax.set_title(f"Underdamped RLC Step Response (ζ = {zeta}, ω₀ = {omega0:.0f} rad/s, ω_d = {omega_d:.0f} rad/s)")
ax.legend(); ax.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch07_rlc_underdamped.png")


# ============================================================
# Chapter 8: Signal Processing
# ============================================================
print("Chapter 8: Signal Processing")

def _gd_poly(c, w):
    """Group delay (samples) contributed by polynomial c[0] + c[1]z^-1 + ..."""
    c=np.asarray(c, dtype=float); k=np.arange(len(c))
    E=np.exp(-1j*np.outer(w, k))
    return np.real((E@(k*c))/(E@c))

def grp_delay(b, a, w):
    """Group delay of H(z) = B(z)/A(z) in samples, evaluated analytically."""
    return _gd_poly(b, w)-_gd_poly(a, w)

# --- 8.2.1 Fourier Series ---
A_sq=5.0  # amplitude: the square wave swings between +5 V and -5 V
f_sq=500; t_sq=np.linspace(0, 4e-3, 2000)
h1=(4*A_sq/(1*np.pi))*np.sin(2*np.pi*1*f_sq*t_sq)
h3=(4*A_sq/(3*np.pi))*np.sin(2*np.pi*3*f_sq*t_sq)
h5=(4*A_sq/(5*np.pi))*np.sin(2*np.pi*5*f_sq*t_sq)
composite=h1+h3+h5; sq_ideal=A_sq*np.sign(np.sin(2*np.pi*f_sq*t_sq))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
ax1.plot(t_sq*1e3, h1, "b-", linewidth=1.5, label=f"1st (500 Hz): {4*A_sq/np.pi:.3f} V", alpha=0.8)
ax1.plot(t_sq*1e3, h3, "r-", linewidth=1.5, label=f"3rd (1500 Hz): {4*A_sq/(3*np.pi):.3f} V", alpha=0.8)
ax1.plot(t_sq*1e3, h5, "g-", linewidth=1.5, label=f"5th (2500 Hz): {4*A_sq/(5*np.pi):.3f} V", alpha=0.8)
ax1.set_ylabel("Voltage (V)"); ax1.set_title("Individual Fourier Harmonics of a 500 Hz, ±5 V Square Wave")
ax1.set_ylim(-8.5, 10.5); ax1.legend(ncol=3, fontsize=9, loc="upper center"); ax1.grid(True, alpha=0.3)
ax2.plot(t_sq*1e3, sq_ideal, "k--", linewidth=1, label="Ideal ±5 V square wave", alpha=0.5)
ax2.plot(t_sq*1e3, composite, "b-", linewidth=2, label="Sum of 3 harmonics")
ax2.set_xlabel("Time (ms)"); ax2.set_ylabel("Voltage (V)"); ax2.set_ylim(-7.5, 9.5)
ax2.set_title("Composite Waveform (1st + 3rd + 5th Harmonic)"); ax2.legend(ncol=2, loc="upper center"); ax2.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch08_fourier_series.png")

# --- 8.2.2 Rectangular pulse spectrum ---
t_p=np.linspace(-2e-3, 2e-3, 1000); pw=1e-3
x_p=np.where(np.abs(t_p)<=pw/2, 1.0, 0.0)
f_s=np.linspace(-5000, 5000, 2000); X_s=pw*np.sinc(f_s*pw)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
ax1.plot(t_p*1e3, x_p, "b-", linewidth=2); ax1.fill_between(t_p*1e3, x_p, alpha=0.2)
ax1.set_xlabel("Time (ms)"); ax1.set_ylabel("Amplitude"); ax1.set_title("Rectangular Pulse (width = 1 ms)")
ax1.set_ylim(-0.2, 1.3); ax1.grid(True, alpha=0.3)
ax2.plot(f_s/1e3, np.abs(X_s)*1e3, "r-", linewidth=2)
ax2.axvline(x=1, color="green", linestyle="--", alpha=0.7, label="First nulls at ±1 kHz")
ax2.axvline(x=-1, color="green", linestyle="--", alpha=0.7)
ax2.set_xlabel("Frequency (kHz)"); ax2.set_ylabel("|X(f)| (×10⁻³)")
ax2.set_title("Magnitude Spectrum |X(f)| = τ|sinc(fτ)|"); ax2.legend(); ax2.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch08_fourier_transform.png")

# --- 8.2.3 DFT ---
N_d=256; fs_d=8000; delta_f=fs_d/N_d; f_tone=1500; k_tone=int(round(f_tone/delta_f))
n_d=np.arange(N_d); x_d=np.sin(2*np.pi*f_tone/fs_d*n_d)
X_d=np.fft.fft(x_d); X_mag=2*np.abs(X_d[:N_d//2])/N_d; f_bins=np.arange(N_d//2)*delta_f

fig, (ax, axz) = plt.subplots(2, 1, figsize=(10, 7.5), gridspec_kw={"height_ratios": [3, 2]})
ml, sl, bl = ax.stem(f_bins/1e3, X_mag, linefmt="b-", markerfmt="b.", basefmt="k-")
sl.set_linewidth(0.6); ml.set_markersize(3)
ax.plot(f_bins[k_tone]/1e3, X_mag[k_tone], "ro", markersize=10, zorder=5, label=f"Bin {k_tone}: f = {f_bins[k_tone]:.0f} Hz")
ax.annotate(f"k = {k_tone}\nf = k·Δf = {f_bins[k_tone]:.0f} Hz", xy=(f_bins[k_tone]/1e3, X_mag[k_tone]),
            xytext=(f_bins[k_tone]/1e3+0.5, X_mag[k_tone]-0.25), fontsize=10,
            arrowprops=dict(arrowstyle="->", color="red"), color="red")
ax.set_xlabel("Frequency (kHz)"); ax.set_ylabel("Magnitude")
ax.set_title(f"256-point DFT (f_s = 8 kHz, Δf = {delta_f} Hz)")
ax.set_xlim(0, fs_d/2/1e3); ax.set_ylim(0, 1.15); ax.legend(); ax.grid(True, alpha=0.3)
kz=np.arange(k_tone-8, k_tone+9)
axz.stem(kz, X_mag[kz], linefmt="b-", markerfmt="bo", basefmt="k-")
axz.plot(k_tone, X_mag[k_tone], "ro", markersize=9, zorder=5)
axz.set_xticks(kz[::2]); axz.set_xlabel("Bin index k (each bin is Δf = 31.25 Hz wide)"); axz.set_ylabel("Magnitude")
axz.set_title("Zoom on bins 40–56: the on-bin tone lands entirely in bin 48 (no leakage)")
axz.set_ylim(-0.05, 1.15); axz.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch08_dft_bins.png")

# --- 8.5.1 FIR: 4-tap moving average (Example 8.5.1) ---
h_f=np.full(4, 0.25); n_f=np.arange(len(h_f))
N_fr=2048; w_f=np.linspace(0, np.pi, N_fr)
H_f=np.exp(-1j*np.outer(w_f, n_f))@h_f
H_mag_f=20*np.log10(np.abs(H_f)+1e-12); f_norm=w_f/np.pi
# -3 dB point: |sin(2w)/(4 sin(w/2))| = 1/sqrt(2); solve by bisection on the main lobe
lo, hi = 1e-6, np.pi/2
for _ in range(80):
    mid=(lo+hi)/2
    if abs(np.sin(2*mid)/(4*np.sin(mid/2)))>1/np.sqrt(2): lo=mid
    else: hi=mid
f3_f=lo/np.pi

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
ax1.stem(n_f, h_f, linefmt="b-", markerfmt="bo", basefmt="k-")
ax1.set_xlabel("Tap Index n"); ax1.set_ylabel("h[n]"); ax1.set_xlim(-0.5, 3.5); ax1.set_ylim(0, 0.32)
ax1.set_title("4-Tap Moving-Average Impulse Response: h[n] = 0.25 for n = 0…3"); ax1.grid(True, alpha=0.3)
ax2.plot(f_norm, H_mag_f, "b-", linewidth=2, label=r"$|H(e^{j\omega})|$")
ax2.axhline(y=-3, color="gray", linestyle=":", alpha=0.8, label="−3 dB")
ax2.plot(f3_f, -3, "go", markersize=8, zorder=5, label=f"−3 dB at {f3_f:.3f}×(f_s/2) = {f3_f/2:.3f}f_s")
ax2.axvline(x=0.5, color="red", linestyle="--", alpha=0.6, label="Null at f_s/4")
ax2.axvline(x=1.0, color="purple", linestyle="--", alpha=0.6, label="Null at f_s/2")
ax2.set_xlabel("Normalized Frequency (×f_s/2)"); ax2.set_ylabel("Magnitude (dB)")
ax2.set_title("4-Tap Moving-Average Magnitude Response"); ax2.set_xlim(0, 1.02); ax2.set_ylim(-50, 5)
ax2.legend(fontsize=9, loc="lower left"); ax2.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch08_fir_filter.png")

# --- 8.5.2 IIR ---
b0=0.1; a1=0.9; w_i=np.linspace(0, np.pi, 1000)
z_i=np.exp(1j*w_i); H_i=b0/(1-a1*z_i**(-1))
H_dc=b0/(1-a1); H_nyq=b0/(1+a1)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(w_i/np.pi, 20*np.log10(np.abs(H_i)+1e-12), "b-", linewidth=2)
ax.axhline(y=-3, color="gray", linestyle=":", alpha=0.6, label="−3 dB")
ax.plot(0, 20*np.log10(H_dc), "go", markersize=8, label=f"DC: |H| = {H_dc:.1f} ({20*np.log10(H_dc):.1f} dB)")
ax.plot(1, 20*np.log10(H_nyq), "ro", markersize=8, label=f"Nyquist: |H| = {H_nyq:.4f} ({20*np.log10(H_nyq):.1f} dB)".replace("(-", "(−"))
ax.set_xlabel("Normalized Frequency (×π rad/sample)"); ax.set_ylabel("Magnitude (dB)")
ax.set_title("IIR Lowpass: H(z) = 0.1 / (1 − 0.9z⁻¹)"); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch08_iir_filter.png")

# --- 8.6.1 PSD ---
psd_val=2e-6; bw_full=10e3; bw_red=1e3
f_psd=np.linspace(0, 15e3, 3001); psd_flat=np.full_like(f_psd, psd_val)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(f_psd/1e3, psd_flat*1e6, "b-", linewidth=2, label="PSD = 2 × 10⁻⁶ V²/Hz")
m1=f_psd<=bw_full; m2=f_psd<=bw_red
ax.fill_between(f_psd[m1]/1e3, psd_flat[m1]*1e6, alpha=0.15, color="blue",
                label=f"10 kHz BW: P = {psd_val*bw_full:.3f} V², Vrms = {np.sqrt(psd_val*bw_full)*1e3:.1f} mV")
ax.fill_between(f_psd[m2]/1e3, psd_flat[m2]*1e6, alpha=0.3, color="green",
                label=f"1 kHz BW: P = {psd_val*bw_red:.3f} V², Vrms = {np.sqrt(psd_val*bw_red)*1e3:.1f} mV")
ax.set_xlabel("Frequency (kHz)"); ax.set_ylabel("PSD (×10⁻⁶ V²/Hz)")
ax.set_title("White Noise Power Spectral Density"); ax.set_ylim(0, 4); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch08_psd.png")

# --- 8.1.5 Sampling and Aliasing ---
fs_al=44100; f_sig=25000; f_al=fs_al-f_sig; f_nyq_al=fs_al/2
t_c=np.linspace(0, 2e-3, 50000)
x_ultra=0.5*np.sin(2*np.pi*f_sig*t_c)
# A tone above f_s/2 folds back with its phase reversed:
# 0.5 sin(2π·25k·n/f_s) = −0.5 sin(2π·19.1k·n/f_s) exactly.
x_alias_c=-0.5*np.sin(2*np.pi*f_al*t_c)
n_s=np.arange(0, 2e-3, 1/fs_al)
x_ultra_s=0.5*np.sin(2*np.pi*f_sig*n_s)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
ax1.plot(t_c*1e3, x_ultra, "r-", linewidth=0.5, alpha=0.3, label="25 kHz original (continuous)")
ax1.plot(t_c*1e3, x_alias_c, "b-", linewidth=1.5, alpha=0.7, label="19.1 kHz alias (phase-inverted)")
ax1.plot(n_s[:40]*1e3, x_ultra_s[:40], "ko", markersize=4, zorder=5, label="Samples at 44.1 kHz")
ax1.set_xlabel("Time (ms)"); ax1.set_ylabel("Amplitude")
ax1.set_title("Aliasing: 25 kHz Tone Sampled at 44.1 kHz Appears as 19.1 kHz")
ax1.set_xlim(0, 0.5); ax1.set_ylim(-0.7, 0.95); ax1.legend(fontsize=9, ncol=3, loc="upper center"); ax1.grid(True, alpha=0.3)

ax2.axvline(x=f_nyq_al/1e3, color="red", linestyle="--", linewidth=2, label=f"Nyquist = {f_nyq_al/1e3:.2f} kHz")
ax2.annotate("", xy=(f_al/1e3, 0.6), xytext=(f_sig/1e3, 0.6),
             arrowprops=dict(arrowstyle="<->", color="purple", lw=2))
ax2.annotate("Folds back", xy=((f_al+f_sig)/2/1e3, 0.65), fontsize=10, ha="center", color="purple")
ax2.bar(f_sig/1e3, 0.5, width=0.3, color="red", alpha=0.7, label="25 kHz (original)")
ax2.bar(f_al/1e3, 0.5, width=0.3, color="blue", alpha=0.7, label="19.1 kHz (alias)")
ax2.axvspan(0, 20, alpha=0.08, color="green", label="Audible band (0–20 kHz)")
ax2.set_xlabel("Frequency (kHz)"); ax2.set_ylabel("Magnitude")
ax2.set_title("Spectral Folding Around the Nyquist Frequency")
ax2.set_xlim(0, 30); ax2.set_ylim(0, 1); ax2.legend(fontsize=9, loc="upper left"); ax2.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch08_aliasing.png")

# --- 8.2.6 Hilbert Transform (N = 1024 at f_s = 2048 Hz, as in Example 8.2.6) ---
fs_ht=2048; N_ht=1024; t_ht=np.arange(N_ht)/fs_ht
fc_ht=200; fm_ht=8
env_true=1+0.5*np.cos(2*np.pi*fm_ht*t_ht)
x_am=env_true*np.cos(2*np.pi*fc_ht*t_ht)
X_fft=np.fft.fft(x_am)
# keep k = 0 and k = N/2, double k = 1…N/2−1, zero k = N/2+1…N−1
h_ht=np.zeros(N_ht); h_ht[0]=1; h_ht[1:N_ht//2]=2; h_ht[N_ht//2]=1
z_ht=np.fft.ifft(X_fft*h_ht); env_ext=np.abs(z_ht)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
ax1.plot(t_ht, x_am, "b-", linewidth=0.5, alpha=0.6, label="AM signal x(t)")
ax1.plot(t_ht, env_true, "r-", linewidth=2, label="True envelope")
ax1.plot(t_ht, -env_true, "r-", linewidth=2, alpha=0.5)
ax1.set_ylabel("Amplitude"); ax1.set_title("AM Signal: 200 Hz Carrier Modulated at 8 Hz (m = 50%), N = 1024 at 2048 Hz")
ax1.set_ylim(-1.7, 2.1); ax1.legend(fontsize=9, ncol=2, loc="upper center"); ax1.grid(True, alpha=0.3)
ax2.plot(t_ht, env_ext, "b-", linewidth=2, label="Extracted envelope |z[n]|")
ax2.plot(t_ht, env_true, "r--", linewidth=1.5, alpha=0.7, label="True envelope")
ax2.axhline(y=1.5, color="gray", linestyle=":", alpha=0.5, label="Max = 1.5")
ax2.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5, label="Min = 0.5")
ax2.set_xlabel("Time (s)"); ax2.set_ylabel("Envelope Amplitude"); ax2.set_ylim(0.3, 1.9)
ax2.set_title("Hilbert Transform Envelope Extraction"); ax2.legend(fontsize=9, ncol=4, loc="upper center"); ax2.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch08_hilbert.png")

# --- 8.4.4 Bilinear Transform ---
fs_bt=10000; T_bt=1/fs_bt; fc_bt=2000
wc_dig=2*np.pi*fc_bt/fs_bt
Wc_an=(2/T_bt)*np.tan(wc_dig/2)
f_an=np.logspace(1, 4.5, 2000)
Ha=Wc_an/(1j*2*np.pi*f_an+Wc_an); Ha_dB=20*np.log10(np.abs(Ha))
b0_bt=0.4208; a1_bt=-0.1584
f_dig=np.linspace(1, fs_bt/2, 4000); w_dig=2*np.pi*f_dig/fs_bt
z_bt=np.exp(1j*w_dig)
Hd=b0_bt*(1+z_bt**(-1))/(1+a1_bt*z_bt**(-1))
Hd_dB=20*np.log10(np.abs(Hd)+1e-12)
# The bilinear design places the digital -3 dB point exactly at f_c (prewarped).
Hd_fc=b0_bt*(1+np.exp(-1j*wc_dig))/(1+a1_bt*np.exp(-1j*wc_dig))

fig, ax = plt.subplots(figsize=(10, 6))
ax.semilogx(f_an, Ha_dB, "b-", linewidth=2, label="Analog prototype H_a(s)")
ax.semilogx(f_dig, Hd_dB, "r-", linewidth=2, label="Digital filter H(z) via bilinear")
ax.axhline(y=-3, color="gray", linestyle=":", alpha=0.6, label="−3 dB")
ax.axvline(x=fc_bt, color="green", linestyle="--", alpha=0.7, label=f"f_c = {fc_bt} Hz")
ax.axvline(x=fs_bt/2, color="orange", linestyle="--", alpha=0.5, label=f"Nyquist = {fs_bt//2} Hz")
ax.plot(fc_bt, 20*np.log10(abs(Hd_fc)), "ro", markersize=8, zorder=5)
ax.annotate(f"|H| = {20*np.log10(abs(Hd_fc)):.2f} dB at {fc_bt} Hz".replace("-", "−"), xy=(fc_bt, -3),
            xytext=(250, -14), fontsize=10,
            arrowprops=dict(arrowstyle="->", color="red"), color="red")
ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Magnitude (dB)")
ax.set_title("Bilinear Transform: Analog vs Digital (f_s = 10 kHz)")
ax.set_xlim(10, 10000); ax.set_ylim(-40, 5); ax.legend(fontsize=9, loc="lower left"); ax.grid(True, alpha=0.3, which="both")
fig.tight_layout()
save(fig, "ch08_bilinear.png")

# --- 8.5.7 Allpass group delay equalization (Example 8.5.7) ---
# Base filter: 4th-order Chebyshev I, 0.5 dB ripple, passband edge 0.4π
# (scipy.signal.cheby1(4, 0.5, 0.4) coefficients, hard-coded to avoid a scipy dependency).
b_ch=[0.03044487, 0.12177948, 0.18266922, 0.12177948, 0.03044487]
a_ch=[1.0, -1.38342128, 1.47205854, -0.80124616, 0.22859037]
ap_secs=[(-1.34, 0.49), (-0.89, 0.52)]
w_ap=np.linspace(0, np.pi, 2001)
gd_secs=[grp_delay([a2, a1, 1.0], [1.0, a1, a2], w_ap) for a1, a2 in ap_secs]
gd_pair=gd_secs[0]+gd_secs[1]
gd_base=grp_delay(b_ch, a_ch, w_ap)
gd_eq=gd_base+gd_pair
pb=w_ap<=0.4*np.pi+1e-12
eq_mid=(gd_eq[pb].max()+gd_eq[pb].min())/2; eq_half=(gd_eq[pb].max()-gd_eq[pb].min())/2

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
ax1.plot(w_ap/np.pi, gd_secs[0], "b-", linewidth=1.5, label="Section 1 (a₁ = −1.34, a₂ = 0.49)")
ax1.plot(w_ap/np.pi, gd_secs[1], "g-", linewidth=1.5, label="Section 2 (a₁ = −0.89, a₂ = 0.52)")
ax1.plot(w_ap/np.pi, gd_pair, "k-", linewidth=2, label="Cascade of both sections")
ax1.axvspan(0, 0.4, alpha=0.08, color="orange", label="Passband (0–0.4π)")
ax1.set_xlabel("Normalized Frequency (×π rad/sample)"); ax1.set_ylabel("Group Delay (samples)")
ax1.set_title("Second-Order Allpass Equalizer Sections (|H| = 1 at all frequencies)")
ax1.set_xlim(0, 1); ax1.set_ylim(0, 15); ax1.legend(fontsize=9, loc="upper right"); ax1.grid(True, alpha=0.3)
w_pb=w_ap<=0.5*np.pi+1e-12
ax2.plot(w_ap[w_pb]/np.pi, gd_base[w_pb], "r-", linewidth=2,
         label=f"Chebyshev I alone: {gd_base[0]:.2f} → {gd_base[np.argmin(abs(w_ap-0.4*np.pi))]:.2f} samples")
ax2.plot(w_ap[w_pb]/np.pi, gd_eq[w_pb], "b-", linewidth=2,
         label=f"Equalized: {eq_mid:.1f} ± {eq_half:.1f} samples over the passband")
ax2.axhspan(gd_eq[pb].min(), gd_eq[pb].max(), xmax=0.8, alpha=0.15, color="blue")
ax2.axvline(x=0.4, color="gray", linestyle="--", alpha=0.7, label="Passband edge 0.4π")
ax2.annotate("", xy=(0.02, eq_mid), xytext=(0.02, gd_base[0]),
             arrowprops=dict(arrowstyle="<->", color="purple", lw=1.5))
ax2.annotate(f"Added latency ≈ {gd_eq[pb].mean()-gd_base[0]:.1f} samples\n(≈ {(gd_eq[pb].mean()-gd_base[0])/48:.3f} ms at 48 kHz)",
             xy=(0.03, (eq_mid+gd_base[0])/2), fontsize=9, color="purple", va="center")
ax2.set_xlabel("Normalized Frequency (×π rad/sample)"); ax2.set_ylabel("Group Delay (samples)")
ax2.set_title("Passband Group Delay Before and After Equalization")
ax2.set_xlim(0, 0.5); ax2.set_ylim(0, 15); ax2.legend(fontsize=9, loc="upper right"); ax2.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch08_allpass.png")

# --- 8.6.6 Wavelet Transform: db4 decomposition and soft-threshold denoising (Example 8.6.6) ---
fs_wt=8000; N_wt=1024; t_wt=np.arange(N_wt)/fs_wt
# Piecewise-smooth test signal: 100 Hz sine + 2 V step (40–90 ms) + 0.5 ms, 4 V transient at 60 ms.
# Wavelet thresholding suits signals like this: the smooth part lives in a₃ and the edges
# give a few large detail coefficients that survive the threshold.
sine_wt=np.sin(2*np.pi*100*t_wt)
step_wt=np.where((t_wt>=0.04)&(t_wt<0.09), 2.0, 0.0)
pulse_wt=np.zeros(N_wt); pc=int(0.06*fs_wt); pulse_wt[pc-2:pc+2]=4.0
sig_wt=sine_wt+step_wt+pulse_wt
sigma_wt=0.5
noisy_wt=sig_wt+sigma_wt*np.random.default_rng(8).standard_normal(N_wt)

# Daubechies-4 (8-tap) orthonormal filters, periodized (same as pywt mode="periodization")
db4_lo=np.array([-0.010597401784997278, 0.032883011666982945, 0.030841381835986965, -0.18703481171888114,
                 -0.02798376941698385, 0.6308807679295904, 0.7148465705525415, 0.23037781330885523])
db4_hi=np.array([(-1)**(k+1)*db4_lo[::-1][k] for k in range(8)])

def dwt_per(x, lo=db4_lo, hi=db4_hi):
    n=len(x); L=len(lo); k=np.arange(n//2)
    idx=(2*k[:, None]+L//2-np.arange(L)[None, :]) % n
    return x[idx]@lo, x[idx]@hi

def idwt_per(a, d, lo=db4_lo, hi=db4_hi):
    n=2*len(a); L=len(lo); x=np.zeros(n); k=np.arange(len(a))
    for j in range(L):
        idx=(2*k+L//2-j) % n
        np.add.at(x, idx, a*lo[j]+d*hi[j])
    return x

a_lv=noisy_wt; details=[]
for _ in range(3):
    a_lv, d_lv=dwt_per(a_lv); details.append(d_lv)
lam_wt=sigma_wt*np.sqrt(2*np.log(N_wt))
soft=lambda d: np.sign(d)*np.maximum(np.abs(d)-lam_wt, 0)
rec=a_lv
for d_lv in reversed(details):
    rec=idwt_per(rec, soft(d_lv))
den_wt=rec

fig, axes = plt.subplots(6, 1, figsize=(10, 13))
tm=t_wt[-1]*1e3
axes[0].plot(t_wt*1e3, noisy_wt, color="0.6", linewidth=0.6, label="Noisy input (σ = 0.5)")
axes[0].plot(t_wt*1e3, sig_wt, "b-", linewidth=0.8, label="Clean signal")
axes[0].set_ylabel("Amplitude"); axes[0].set_title("Input: 100 Hz sine + step (40–90 ms) + transient at 60 ms, f_s = 8 kHz, N = 1024")
axes[0].set_xlim(0, tm); axes[0].legend(fontsize=8, ncol=2, loc="upper right"); axes[0].grid(True, alpha=0.3)
info=[("d₁", "Level 1 Detail: 2–4 kHz", "r-"), ("d₂", "Level 2 Detail: 1–2 kHz", "g-"), ("d₃", "Level 3 Detail: 0.5–1 kHz", "m-")]
for i, (lab, ttl, sty) in enumerate(info):
    d_lv=details[i]; ax=axes[i+1]
    ax.plot(np.linspace(0, tm, len(d_lv)), d_lv, sty, linewidth=0.8)
    ax.axhline(lam_wt, color="k", linestyle=":", alpha=0.7); ax.axhline(-lam_wt, color="k", linestyle=":", alpha=0.7)
    ax.set_ylabel(lab); ax.set_xlim(0, tm); ax.grid(True, alpha=0.3)
    ax.set_title(f"{ttl} ({len(d_lv)} coeff), dotted lines at ±λ = ±{lam_wt:.3f}")
axes[4].plot(np.linspace(0, tm, len(a_lv)), a_lv, "k-", linewidth=0.8)
axes[4].set_ylabel("a₃"); axes[4].set_xlim(0, tm); axes[4].grid(True, alpha=0.3)
axes[4].set_title(f"Level 3 Approximation: 0–0.5 kHz ({len(a_lv)} coeff, not thresholded)")
axes[5].plot(t_wt*1e3, sig_wt, "b-", linewidth=0.8, alpha=0.6, label="Clean signal")
axes[5].plot(t_wt*1e3, den_wt, "r-", linewidth=0.9, label="Denoised (db4, soft threshold)")
axes[5].set_ylabel("Amplitude"); axes[5].set_xlim(0, tm); axes[5].grid(True, alpha=0.3)
rms_n=np.sqrt(np.mean((noisy_wt-sig_wt)**2)); rms_d=np.sqrt(np.mean((den_wt-sig_wt)**2))
axes[5].set_title(f"Reconstruction from soft-thresholded details (RMS error {rms_n:.2f} → {rms_d:.2f})"); axes[5].legend(fontsize=8, ncol=2, loc="upper right")
axes[5].set_xlabel("Time (ms)")
fig.tight_layout()
save(fig, "ch08_wavelet.png")


# ============================================================
# Chapter 9: Electromagnetics
# ============================================================
print("Chapter 9: Electromagnetics")

# Figure code shared verbatim with scripts/09_electromagnetics.py (one function per figure).

def _c9_fig_hysteresis(np, plt):
    # Arctangent hysteresis model: B = B_sat·(2/π)·arctan(k·(H ± H_c)).
    # Descending branch (coming down from +saturation): H + H_c, so B = +B_r at H = 0.
    # Ascending branch (coming up from −saturation):    H − H_c, so B = −B_r at H = 0.
    B_sat = 1.8      # T, asymptote of the model
    H_c = 50.0       # A/m, coercivity
    B_r = 1.2        # T, remanence
    k = np.tan(B_r / B_sat * np.pi / 2) / H_c
    H_max = 500.0
    H = np.linspace(-H_max, H_max, 1001)
    B_desc = B_sat * (2 / np.pi) * np.arctan(k * (H + H_c))
    B_asc = B_sat * (2 / np.pi) * np.arctan(k * (H - H_c))

    fig, ax = plt.subplots(figsize=(9, 7))
    for s in (1, -1):
        ax.axhline(y=s * B_sat, color="gray", linestyle="--", linewidth=1, alpha=0.7)
    ax.text(-490, B_sat + 0.05, "B$_\\mathrm{sat}$ = 1.8 T (model asymptote)", fontsize=9, color="gray")
    ax.plot(H[::-1], B_desc[::-1], "r-", linewidth=2,
            label="Descending branch (H decreasing from +500 A/m)")
    ax.plot(H, B_asc, "b-", linewidth=2,
            label="Ascending branch (H increasing from \u2212500 A/m)")
    # Direction arrows on each branch
    for Hx, Bfun, col, dx in [(-200.0, lambda h: B_sat * (2 / np.pi) * np.arctan(k * (h + H_c)), "red", -40),
                              (200.0, lambda h: B_sat * (2 / np.pi) * np.arctan(k * (h - H_c)), "blue", 40)]:
        ax.annotate("", xy=(Hx + dx, Bfun(Hx + dx)), xytext=(Hx, Bfun(Hx)),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=2))
    B_r0 = B_sat * (2 / np.pi) * np.arctan(k * H_c)
    ax.plot(0, B_r0, "go", markersize=10, zorder=5)
    ax.annotate(f"B$_\\mathrm{{r}}$ = {B_r0:.1f} T\n(remanence at H = 0)", xy=(0, B_r0),
                xytext=(-340, 0.95), fontsize=10, color="green",
                arrowprops=dict(arrowstyle="->", color="green"))
    ax.plot(-H_c, 0, "mo", markersize=10, zorder=5)
    ax.annotate(f"H = \u2212H$_\\mathrm{{c}}$ = \u2212{H_c:.0f} A/m\n(coercivity H$_\\mathrm{{c}}$ = {H_c:.0f} A/m)",
                xy=(-H_c, 0), xytext=(-340, -0.65), fontsize=10, color="purple",
                arrowprops=dict(arrowstyle="->", color="purple"))
    B_pk = B_sat * (2 / np.pi) * np.arctan(k * (H_max + H_c))
    ax.plot(H_max, B_pk, "ko", markersize=7, zorder=5, clip_on=False)
    ax.annotate(f"{B_pk:.2f} T at H = {H_max:.0f} A/m", xy=(H_max, B_pk),
                xytext=(220, 1.05), fontsize=10, color="black",
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.axhline(y=0, color="gray", linewidth=0.5)
    ax.axvline(x=0, color="gray", linewidth=0.5)
    ax.set_xlabel("Magnetic Field Intensity H (A/m)")
    ax.set_ylabel("Flux Density B (T)")
    ax.set_title("B-H Hysteresis Loop — Soft Magnetic Material (Silicon Steel, Arctangent Model)")
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-H_max, H_max)
    ax.set_ylim(-2.0, 2.0)
    fig.tight_layout()
    return fig


def _c9_fig_skin_depth(np, plt):
    mu0 = 4 * np.pi * 1e-7
    sigma_cu = 5.8e7      # S/m (copper)
    sigma_al = 3.5e7      # S/m (aluminum)
    sigma_steel = 1.0e7   # S/m (mild steel)
    mu_r_steel = 200
    f = np.logspace(0, 11, 1000)
    d_cu = 1 / np.sqrt(np.pi * f * mu0 * sigma_cu)
    d_al = 1 / np.sqrt(np.pi * f * mu0 * sigma_al)
    d_st = 1 / np.sqrt(np.pi * f * mu0 * mu_r_steel * sigma_steel)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.loglog(f, d_cu * 1e3, "b-", linewidth=2, label="Copper (σ = 5.8×10⁷ S/m)")
    ax.loglog(f, d_al * 1e3, "r-", linewidth=2, label="Aluminum (σ = 3.5×10⁷ S/m)")
    ax.loglog(f, d_st * 1e3, "g-", linewidth=2, label="Mild Steel (σ = 10⁷ S/m, μᵣ = 200)")
    for fp, lab in [(60, "60 Hz"), (1e6, "1 MHz"), (10e9, "10 GHz")]:
        dp = 1 / np.sqrt(np.pi * fp * mu0 * sigma_cu)
        txt = f"{dp*1e3:.3g} mm" if dp > 1e-3 else f"{dp*1e6:.3g} μm"
        ax.plot(fp, dp * 1e3, "ko", markersize=7, zorder=5)
        ax.annotate(f"{lab}\nδ = {txt}", xy=(fp, dp * 1e3), xytext=(fp * 3, dp * 1e3 * 2.2),
                    fontsize=9, arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Skin Depth (mm)")
    ax.set_title("Skin Depth vs Frequency for Common Conductors")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which="both")
    ax.set_xlim(1, 1e11)
    ax.set_ylim(1e-4, 100)
    fig.tight_layout()
    return fig


def _c9_fig_tdr(np, plt):
    # Example 9.5.6: 1 V step, 50 Ω source, 50 Ω line (3 m, 2×10⁸ m/s), 150 Ω load
    Vs, Z0, Zs, ZL = 1.0, 50.0, 50.0, 150.0
    v_p, length = 2e8, 3.0
    td = length / v_p                       # 15 ns
    V_inc = Vs * Z0 / (Zs + Z0)             # 0.5 V
    G_L = (ZL - Z0) / (ZL + Z0)             # 0.5
    G_S = (Zs - Z0) / (Zs + Z0)             # 0
    V_ref = G_L * V_inc                     # 0.25 V
    t = np.linspace(0, 80e-9, 1601)
    V_src = V_inc + V_ref * (t >= 2 * td)
    V_ld = (V_inc + V_ref) * (t >= td)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    td_ns = td * 1e9
    ax1.set_xlim(0, length)
    ax1.set_ylim(48, 0)                     # time increases downward
    ax1.set_yticks([0, 15, 30, 45])
    ax1.axvline(x=0, color="black", linewidth=2)
    ax1.axvline(x=length, color="black", linewidth=2)
    for tn in (15, 30, 45):
        ax1.axhline(y=tn, color="gray", linestyle=":", alpha=0.5)
    ax1.annotate("", xy=(length, td_ns), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color="blue", lw=2.5))
    ax1.annotate("", xy=(0, 2 * td_ns), xytext=(length, td_ns),
                 arrowprops=dict(arrowstyle="-|>", color="red", lw=2.5))
    ax1.set_xlabel("Position along line (m)")
    ax1.set_ylabel("Time (ns)")
    ax1.set_title("Lattice (Bounce) Diagram: 50 Ω Source → 50 Ω Line → 150 Ω Load")
    ax2.step(t * 1e9, V_src, "b-", linewidth=2, where="post", label="V at source end")
    ax2.step(t * 1e9, V_ld, "r-", linewidth=2, where="post", label="V at load end")
    ax2.axhline(y=Vs * ZL / (Zs + ZL), color="green", linestyle="--", alpha=0.6,
                label=f"Steady state = {Vs*ZL/(Zs+ZL):.2f} V")
    ax2.annotate(f"V⁺ = {V_inc:.2f} V", xy=(1, V_inc), xytext=(4, V_inc - 0.22),
                 fontsize=10, color="blue", arrowprops=dict(arrowstyle="->", color="blue"))
    ax2.annotate(f"V$_\\mathrm{{L}}$ = V⁺(1 + Γ$_\\mathrm{{L}}$) = {V_inc + V_ref:.2f} V at {td_ns:.0f} ns",
                 xy=(td_ns + 0.5, V_inc + V_ref), xytext=(td_ns + 3, V_inc + V_ref + 0.12),
                 fontsize=10, color="red", arrowprops=dict(arrowstyle="->", color="red"))
    ax2.annotate(f"reflection reaches source at {2*td_ns:.0f} ns", xy=(2 * td_ns, 0.6),
                 xytext=(2 * td_ns + 5, 0.45), fontsize=9, color="blue",
                 arrowprops=dict(arrowstyle="->", color="blue"))
    ax2.set_xlabel("Time (ns)")
    ax2.set_ylabel("Voltage (V)")
    ax2.set_title("Voltage vs Time at Source and Load Ends")
    ax2.set_xlim(0, 80)
    ax2.set_ylim(-0.1, 1.0)
    ax2.legend(fontsize=9, loc="lower right")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    # Labels along the lattice lines, rotated to the on-screen slope (after layout)
    def _ang(p, q):
        a = ax1.transData.transform(p)
        b = ax1.transData.transform(q)
        return np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))
    ang_i = _ang((0, 0), (length, td_ns))
    ang_r = _ang((length, td_ns), (0, 2 * td_ns)) + 180
    ax1.annotate(f"V⁺ = {V_inc:.2f} V", xy=(length / 2, td_ns / 2), xytext=(0, 7),
                 textcoords="offset points", rotation=ang_i, rotation_mode="anchor",
                 ha="center", va="bottom", fontsize=11, color="blue", fontweight="bold")
    ax1.annotate(f"V⁻ = Γ$_\\mathrm{{L}}$V⁺ = {G_L:.1f} × {V_inc:.2f} = {V_ref:.2f} V",
                 xy=(length / 2, 1.5 * td_ns), xytext=(0, -7),
                 textcoords="offset points", rotation=ang_r, rotation_mode="anchor",
                 ha="center", va="top", fontsize=11, color="red", fontweight="bold")
    ax1.text(0.06, 2 * td_ns + 1.5, f"Γ$_\\mathrm{{S}}$ = {G_S:.0f}: absorbed at the source", fontsize=9,
             color="gray", style="italic", va="top")
    ax1.text(length / 2, 44.3, f"{3*td_ns:.0f} ns: no further waves reach the load", fontsize=9,
             color="gray", ha="center", va="bottom")
    ax1.text(0.04, 47.6, "Source end (Z$_\\mathrm{S}$ = 50 Ω)", fontsize=9, fontweight="bold",
             ha="left", va="bottom")
    ax1.text(length - 0.04, 47.6, "Load end (Z$_\\mathrm{L}$ = 150 Ω, Γ$_\\mathrm{L}$ = 0.5)", fontsize=9,
             fontweight="bold", ha="right", va="bottom")
    return fig


def _c9_fig_shielding(np, plt):
    sigma_al = 3.5e7
    sigma_r = sigma_al / 5.8e7          # relative to copper
    mu_r = 1
    t_sh = 1.5e-3                       # 1.5 mm wall
    mu0 = 4 * np.pi * 1e-7
    f = np.logspace(3, 10, 1000)
    delta = 1 / np.sqrt(np.pi * f * mu0 * sigma_al)
    A = 8.686 * (t_sh / delta)
    R = 168 - 10 * np.log10(f * mu_r / sigma_r)   # plane-wave reflection loss
    SE = A + R
    y_top = 300

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axhspan(150, y_top, color="gray", alpha=0.12,
               label="Above ~150 dB: theoretical only (not measurable)")
    ax.semilogx(f, A, "b--", linewidth=1.5, label="Absorption loss A")
    ax.semilogx(f, R, "r--", linewidth=1.5, label="Reflection loss R (plane wave)")
    ax.semilogx(f, SE, "k-", linewidth=2.5, label="Total SE = A + R")
    ax.axhline(y=60, color="orange", linestyle=":", linewidth=1.5, alpha=0.9, label="Target: 60 dB")
    # Example 9.7.1 point (100 MHz) is far off scale: use the example's rounded δ = 8.51 μm
    f_m = 1e8
    d_m = round(1 / np.sqrt(np.pi * f_m * mu0 * sigma_al) * 1e6, 2) * 1e-6
    A_m = 8.686 * t_sh / d_m
    R_m = 168 - 10 * np.log10(f_m * mu_r / sigma_r)
    ax.plot(f_m, R_m, "ro", markersize=8, zorder=5)
    ax.annotate("", xy=(f_m, y_top), xytext=(f_m, 235),
                arrowprops=dict(arrowstyle="-|>", color="green", lw=2))
    ax.text(f_m * 0.8, 262,
            f"100 MHz (Ex 9.7.1):\nA = {A_m:,.0f} dB, R = {R_m:.1f} dB\nA + R ≈ {A_m + R_m:,.0f} dB\n(off scale; theoretical)",
            fontsize=9, color="green", ha="right", va="top")
    ax.text(1.3e3, 292, "A and SE exceed 300 dB above ~2 MHz", fontsize=9, color="dimgray", va="top")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Shielding Effectiveness (dB)")
    ax.set_title("Shielding Effectiveness — 1.5 mm Aluminum Wall (Solid, No Apertures)")
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    ax.grid(True, alpha=0.3, which="both")
    ax.set_xlim(1e3, 1e10)
    ax.set_ylim(0, y_top)
    fig.tight_layout()
    return fig


def _c9_ms_Z0(wh, er, t_h=0.0):
    """Hammerstad microstrip Z0 (Ω) and the zero-thickness εeff of §9.5.5.

    t_h > 0 applies the copper-thickness width correction (effective width
    W + ΔW, ΔW = (t/π)(1 + ln(2h/t)) for W/h ≥ 1/(2π)) to Z0 only.
    """
    eta0 = 376.73
    if wh < 1:
        e = (er + 1) / 2 + (er - 1) / 2 * (1 / np.sqrt(1 + 12 / wh) + 0.04 * (1 - wh) ** 2)
    else:
        e = (er + 1) / 2 + (er - 1) / 2 / np.sqrt(1 + 12 / wh)
    we = wh
    if t_h > 0:
        if wh >= 1 / (2 * np.pi):
            we = wh + t_h / np.pi * (1 + np.log(2 / t_h))
        else:
            we = wh + t_h / np.pi * (1 + np.log(4 * np.pi * wh / t_h))
    if we < 1:
        Z = eta0 / (2 * np.pi * np.sqrt(e)) * np.log(8 / we + we / 4)
    else:
        Z = eta0 / (np.sqrt(e) * (we + 1.393 + 0.667 * np.log(we + 1.444)))
    return Z, e


def _c9_fig_microstrip(np, plt):
    t_h = 0.035 / 0.254          # 35 μm copper on 0.254 mm (t/h = 0.138)
    wh_arr = np.linspace(0.05, 6.0, 800)
    subs = [("FR-4 (εᵣ = 4.3)", 4.3, "blue"),
            ("Rogers RO4003 (εᵣ = 3.55)", 3.55, "red"),
            ("PTFE (εᵣ = 2.2)", 2.2, "green")]
    fig, (axa, axb) = plt.subplots(2, 1, figsize=(10, 9), sharex=True)
    for lbl, er, col in subs:
        Zv = np.array([_c9_ms_Z0(w, er, t_h)[0] for w in wh_arr])
        ev = np.array([_c9_ms_Z0(w, er)[1] for w in wh_arr])
        axa.plot(wh_arr, Zv, color=col, linewidth=2, label=lbl + ", t = 35 μm")
        axb.plot(wh_arr, ev, color=col, linewidth=2, label=lbl)
    Z_t0 = np.array([_c9_ms_Z0(w, 4.3)[0] for w in wh_arr])
    axa.plot(wh_arr, Z_t0, color="blue", linestyle="--", linewidth=1.2, alpha=0.7,
             label="FR-4, t = 0 (for comparison)")
    axa.axhline(y=50, color="gray", linestyle="--", alpha=0.7, linewidth=1.5, label="Z₀ = 50 Ω target")
    axa.axhline(y=75, color="gray", linestyle=":", alpha=0.5, linewidth=1.5, label="Z₀ = 75 Ω target")
    wh_ex = 1.81
    Z_ex = _c9_ms_Z0(wh_ex, 4.3, t_h)[0]
    Z_ex0, e_ex = _c9_ms_Z0(wh_ex, 4.3)
    axa.plot(wh_ex, Z_ex, "ko", markersize=9, zorder=6)
    axa.annotate(f"FR-4: W/h = {wh_ex}, Z₀ = {Z_ex:.1f} Ω (t = 35 μm)\n(t = 0 would give {Z_ex0:.1f} Ω)",
                 xy=(wh_ex, Z_ex), xytext=(wh_ex + 0.8, Z_ex + 45), fontsize=9,
                 arrowprops=dict(arrowstyle="->", color="black"))
    axb.plot(wh_ex, e_ex, "ko", markersize=9, zorder=6)
    axb.annotate(f"ε$_\\mathrm{{eff}}$ = {e_ex:.2f}", xy=(wh_ex, e_ex), xytext=(wh_ex + 0.8, e_ex - 0.25),
                 fontsize=9, arrowprops=dict(arrowstyle="->", color="black"))
    axa.set_ylabel("Characteristic Impedance Z₀ (Ω)", fontsize=10)
    axa.set_title("Microstrip Z₀ vs W/h (Hammerstad, 35 μm Copper on h = 0.254 mm, t/h = 0.138)", fontsize=11)
    axa.legend(fontsize=9)
    axa.grid(True, alpha=0.3)
    axa.set_ylim(0, 200)
    axb.set_xlabel("W/h  (Trace Width / Substrate Height)", fontsize=10)
    axb.set_ylabel("Effective Dielectric Constant ε$_\\mathrm{eff}$", fontsize=10)
    axb.set_title("Effective Dielectric Constant vs W/h (Zero-Thickness Formula)", fontsize=11)
    axb.legend(fontsize=9)
    axb.grid(True, alpha=0.3)
    axb.set_xlim(0.05, 6)
    fig.tight_layout()
    return fig


save(_c9_fig_hysteresis(np, plt), "ch09_hysteresis.png")      # 9.2.5
save(_c9_fig_skin_depth(np, plt), "ch09_skin_depth.png")      # 9.4.4
save(_c9_fig_tdr(np, plt), "ch09_tdr.png")                    # 9.5.6
save(_c9_fig_shielding(np, plt), "ch09_shielding.png")        # 9.7.1
save(_c9_fig_microstrip(np, plt), "ch09_microstrip_Z0.png")   # 9.5.5


# ============================================================
# Chapter 10: Power Electronics
# ============================================================
print("Chapter 10: Power Electronics")

# --- 10.2.1 Rectifier ---
f_ac=60; Vrms=120; Vpeak=Vrms*np.sqrt(2); Vd=0.7; Vpeak_rect=Vpeak-2*Vd
t_rect=np.linspace(0, 3/f_ac, 2000)
v_ac=Vpeak*np.sin(2*np.pi*f_ac*t_rect)
v_rectified=np.maximum(np.abs(Vpeak*np.sin(2*np.pi*f_ac*t_rect))-2*Vd, 0)
C_f=1000e-6; R_l=100; tau_f=R_l*C_f
v_filt=np.zeros_like(t_rect); v_filt[0]=Vpeak_rect; dt=t_rect[1]-t_rect[0]
for i in range(1, len(t_rect)):
    if v_rectified[i]>v_filt[i-1]: v_filt[i]=v_rectified[i]
    else: v_filt[i]=v_filt[i-1]*np.exp(-dt/tau_f)
ripple=np.max(v_filt[len(t_rect)//3:])-np.min(v_filt[len(t_rect)//3:])

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax1.plot(t_rect*1e3, v_ac, "b-", linewidth=1, alpha=0.5, label="AC Input")
ax1.plot(t_rect*1e3, v_rectified, "r-", linewidth=1.5, label="Full-Wave Rectified")
ax1.set_ylabel("Voltage (V)"); ax1.set_title("Full-Wave Bridge Rectifier"); ax1.legend(); ax1.grid(True, alpha=0.3)
ax2.plot(t_rect*1e3, v_rectified, "r-", linewidth=1, alpha=0.3, label="Rectified (no filter)")
ax2.plot(t_rect*1e3, v_filt, "b-", linewidth=2, label="Filtered (C = 1000 μF)")
ax2.axhline(y=np.mean(v_filt[len(t_rect)//3:]), color="green", linestyle="--", alpha=0.6,
            label=f"Avg DC ≈ {np.mean(v_filt[len(t_rect)//3:]):.1f} V")
ax2.set_xlabel("Time (ms)"); ax2.set_ylabel("Voltage (V)")
ax2.set_title("Capacitor-Filtered Output (R_load = 100 Ω)"); ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch10_rectifier.png")

# --- 10.3.1 Buck ---
Vin_b=48; Vout_b=12; Iout_b=2.5; L_b=100e-6; fsw_b=100e3
D_b=Vout_b/Vin_b; T_b=1/fsw_b; dI_b=(Vin_b-Vout_b)*D_b*T_b/L_b
t_b=np.linspace(0, 3*T_b, 3000); i_b=np.zeros_like(t_b); pwm_b=np.zeros_like(t_b)
for i, tv in enumerate(t_b):
    tc=tv%T_b
    if tc<D_b*T_b: i_b[i]=Iout_b-dI_b/2+(Vin_b-Vout_b)/L_b*tc; pwm_b[i]=1
    else: i_b[i]=Iout_b+dI_b/2-Vout_b/L_b*(tc-D_b*T_b); pwm_b[i]=0

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [1, 3]})
ax1.fill_between(t_b*1e6, pwm_b*Vin_b, step="post", alpha=0.3, color="orange")
ax1.step(t_b*1e6, pwm_b*Vin_b, "orange", linewidth=1.5, where="post", label="Switch Node")
ax1.set_ylabel("V_sw (V)"); ax1.set_title(f"Buck Converter (Vin={Vin_b}V → Vout={Vout_b}V, D={D_b:.2f})"); ax1.legend(); ax1.grid(True, alpha=0.3)
ax2.plot(t_b*1e6, i_b, "b-", linewidth=2, label=f"I_L(t), ΔI = {dI_b:.2f} A ({dI_b/Iout_b*100:.0f}% ripple)")
ax2.axhline(y=Iout_b, color="red", linestyle="--", alpha=0.6, label=f"I_avg = {Iout_b} A")
ax2.set_xlabel("Time (μs)"); ax2.set_ylabel("Inductor Current (A)"); ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch10_buck.png")

# --- 10.3.2 Boost ---
Vin_bo=12; Vout_bo=48; Iout_bo=0.5; L_bo=220e-6; fsw_bo=150e3
D_bo=1-Vin_bo/Vout_bo; T_bo=1/fsw_bo; Iin_bo=Iout_bo/(1-D_bo)
dI_bo=Vin_bo*D_bo*T_bo/L_bo
t_bo=np.linspace(0, 3*T_bo, 3000); i_bo=np.zeros_like(t_bo)
for i, tv in enumerate(t_bo):
    tc=tv%T_bo
    if tc<D_bo*T_bo: i_bo[i]=Iin_bo-dI_bo/2+Vin_bo/L_bo*tc
    else: i_bo[i]=Iin_bo+dI_bo/2-(Vout_bo-Vin_bo)/L_bo*(tc-D_bo*T_bo)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(t_bo*1e6, i_bo, "b-", linewidth=2, label=f"I_L(t), ΔI = {dI_bo:.2f} A")
ax.axhline(y=Iin_bo, color="red", linestyle="--", alpha=0.6, label=f"I_avg = {Iin_bo:.1f} A")
ax.set_xlabel("Time (μs)"); ax.set_ylabel("Inductor Current (A)")
ax.set_title(f"Boost Converter (Vin={Vin_bo}V → Vout={Vout_bo}V, D={D_bo:.2f})"); ax.legend(); ax.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch10_boost.png")

# --- 10.4.1 SPWM ---
f_ref=60; f_car=20000; ma=0.85; Vdc=400  # Ex 10.4.1: full bridge, m_a = 0.85, 20 kHz
t_sp=np.linspace(0, 1/f_ref, 200000)
v_ref=ma*np.sin(2*np.pi*f_ref*t_sp)
v_car=2*np.abs(2*(t_sp*f_car-np.floor(t_sp*f_car+0.5)))-1
v_pwm=np.where(v_ref>v_car, Vdc, -Vdc)  # bipolar full-bridge output, ±V_dc

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax1.plot(t_sp*1e3, v_ref, "b-", linewidth=2, label=f"Reference (60 Hz, m_a={ma})")
ax1.plot(t_sp*1e3, v_car, "gray", linewidth=0.5, alpha=0.7, label="Carrier (20 kHz)")
ax1.set_ylabel("Normalized Amplitude"); ax1.set_title("SPWM: Reference vs Carrier"); ax1.legend(); ax1.grid(True, alpha=0.3)
ax2.fill_between(t_sp*1e3, v_pwm, step="mid", alpha=0.3, color="orange")
ax2.step(t_sp*1e3, v_pwm, "orange", linewidth=0.5, where="mid")
V1p=ma*Vdc  # full bridge: V1(peak) = m_a × V_dc = 340 V
ax2.plot(t_sp*1e3, V1p*np.sin(2*np.pi*f_ref*t_sp), "b--", linewidth=2, label=f"Fundamental: V₁ = {V1p:.0f} V peak ({V1p/np.sqrt(2):.1f} V rms)")
ax2.set_xlabel("Time (ms)"); ax2.set_ylabel("Output Voltage (V)")
ax2.set_title("Full-Bridge Inverter Output (bipolar ±400 V)"); ax2.legend(loc="upper right"); ax2.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch10_spwm.png")

# --- 10.6.1 Power Losses ---
Rds=0.05; Id=10; P_c=Id**2*Rds; Vds=48; tr=30e-9; tf=50e-9
fsw_r=np.linspace(10e3, 500e3, 500)
P_sw=0.5*Vds*Id*(tr+tf)*fsw_r; P_tot=P_c+P_sw
ci=np.argmin(np.abs(P_sw-P_c))

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(fsw_r/1e3, np.full_like(fsw_r, P_c), "b--", linewidth=2, label=f"Conduction: {P_c:.1f} W")
ax.plot(fsw_r/1e3, P_sw, "r--", linewidth=2, label="Switching: P_sw ∝ f_sw")
ax.plot(fsw_r/1e3, P_tot, "k-", linewidth=2.5, label="Total Losses")
ax.plot(fsw_r[ci]/1e3, P_tot[ci], "go", markersize=10, label=f"Equal at {fsw_r[ci]/1e3:.0f} kHz")
ax.set_xlabel("Switching Frequency (kHz)"); ax.set_ylabel("Power Loss (W)")
ax.set_title(f"MOSFET Losses (R_DS(on)={Rds*1e3:.0f} mΩ, I_D={Id} A)"); ax.legend(); ax.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch10_power_losses.png")

# --- 10.2.3 Rectifier Harmonics (6-pulse vs 12-pulse) ---
harmonics_6 = [5, 7, 11, 13, 17, 19, 23, 25]
I1 = 100  # fundamental current per bridge
I_6pulse = [I1/h for h in harmonics_6]
# 12-pulse: 5th & 7th cancel, 11th & 13th add (from 2 bridges), etc.
I_12pulse = []
for h in harmonics_6:
    if h in (5, 7, 17, 19):  # cancelled by 30° phase shift
        I_12pulse.append(0)
    else:  # 11, 13, 23, 25 add in phase from 2 bridges, normalize to I1_total=200A
        I_12pulse.append(2 * I1/h / (2 * I1) * 100)  # percent of combined fundamental
I_6pulse_pct = [I1/h / I1 * 100 for h in harmonics_6]

fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(harmonics_6))
w = 0.35
ax.bar(x - w/2, I_6pulse_pct, w, color="tab:red", alpha=0.8, label="6-pulse")
ax.bar(x + w/2, I_12pulse, w, color="tab:blue", alpha=0.8, label="12-pulse")
ax.set_xticks(x)
ax.set_xticklabels([f"{h}th" for h in harmonics_6])
ax.set_xlabel("Harmonic Order"); ax.set_ylabel("Current (% of fundamental)")
ax.set_title("Rectifier Harmonic Spectrum: 6-Pulse vs 12-Pulse")
ax.legend(); ax.grid(True, alpha=0.3, axis="y")
for i, v in enumerate(I_6pulse_pct):
    if v > 1:
        ax.text(i - w/2, v + 0.3, f"{v:.1f}%", ha="center", fontsize=8)
fig.tight_layout()
save(fig, "ch10_harmonics.png")

# --- 10.4.3 Multilevel Inverter (2-level vs 3-level) ---
Vdc_ml = 800; f_fund = 60; f_car_ml = 5000; ma_ml = 0.85
t_ml = np.linspace(0, 1/f_fund, 8000)
v_ref_ml = ma_ml * np.sin(2 * np.pi * f_fund * t_ml)
# Carrier: triangle wave
v_car_ml = 2 * np.abs(2 * (t_ml * f_car_ml - np.floor(t_ml * f_car_ml + 0.5))) - 1

# 2-level: +Vdc/2 or -Vdc/2
v_2level = np.where(v_ref_ml > v_car_ml, Vdc_ml/2, -Vdc_ml/2)

# 3-level NPC: two carriers (upper 0..1, lower -1..0)
v_3level = np.zeros_like(t_ml)
for i in range(len(t_ml)):
    ref = v_ref_ml[i]
    car = v_car_ml[i]
    if ref >= 0:
        v_3level[i] = Vdc_ml/2 if ref > car else 0
    else:
        v_3level[i] = -Vdc_ml/2 if ref < car else 0

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax1.step(t_ml*1e3, v_2level, "tab:red", linewidth=0.5, where="mid", alpha=0.7)
ax1.plot(t_ml*1e3, ma_ml*Vdc_ml/2*np.sin(2*np.pi*f_fund*t_ml), "b--", linewidth=2, label=f"Fundamental ({ma_ml*Vdc_ml/2:.0f} V peak)")
ax1.set_ylabel("Voltage (V)"); ax1.set_title("Two-Level Inverter Output (±400 V steps)")
ax1.legend(); ax1.grid(True, alpha=0.3)
ax2.step(t_ml*1e3, v_3level, "tab:green", linewidth=0.5, where="mid", alpha=0.7)
ax2.plot(t_ml*1e3, ma_ml*Vdc_ml/2*np.sin(2*np.pi*f_fund*t_ml), "b--", linewidth=2, label=f"Fundamental ({ma_ml*Vdc_ml/2:.0f} V peak)")
ax2.set_xlabel("Time (ms)"); ax2.set_ylabel("Voltage (V)")
ax2.set_title("Three-Level NPC Inverter Output (0/±400 V steps)"); ax2.legend(); ax2.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch10_multilevel.png")

# --- 10.7.1 Active PFC Current Shaping ---
f_line = 50; Vrms_pfc = 230; Vpk = Vrms_pfc * np.sqrt(2)
Vout_pfc = 400; P_pfc = 500
t_pfc = np.linspace(0, 2/f_line, 2000)
v_in = Vpk * np.sin(2 * np.pi * f_line * t_pfc)
# Without PFC: capacitor-input current (narrow pulses near peak)
theta_cond = np.radians(30)  # approx conduction angle
i_nopfc = np.zeros_like(t_pfc)
for k in range(4):  # 4 half-cycles in 2 line periods
    t_peak = (k * 0.5 + 0.25) / f_line
    mask = np.abs(t_pfc - t_peak) < theta_cond / (2 * np.pi * f_line)
    window = np.cos(2 * np.pi * f_line * (t_pfc[mask] - t_peak)) - np.cos(theta_cond)
    i_nopfc[mask] = window / np.max(window) * 12  # peak ~12 A

# With PFC: sinusoidal current in phase with voltage
Ipk = P_pfc / Vrms_pfc * np.sqrt(2)
i_pfc = Ipk * np.abs(np.sin(2 * np.pi * f_line * t_pfc))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax1.plot(t_pfc*1e3, np.abs(v_in)/Vpk*5, "gray", linewidth=1, alpha=0.5, label="Voltage (scaled)")
ax1.plot(t_pfc*1e3, i_nopfc, "r-", linewidth=1.5, label="Input current (no PFC)")
ax1.set_ylabel("Current (A)"); ax1.set_title("Without PFC: Peaky Capacitor-Input Current")
ax1.legend(); ax1.grid(True, alpha=0.3)
ax2.plot(t_pfc*1e3, np.abs(v_in)/Vpk*Ipk, "gray", linewidth=1, alpha=0.5, label="Voltage (scaled)")
ax2.plot(t_pfc*1e3, i_pfc, "g-", linewidth=1.5, label=f"Input current (PFC), I_peak = {Ipk:.1f} A")
ax2.set_xlabel("Time (ms)"); ax2.set_ylabel("Current (A)")
ax2.set_title("With Active PFC: Sinusoidal Input Current (PF ≈ 1.0)"); ax2.legend(); ax2.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch10_pfc.png")

# --- 10.8.1 Battery Pack Voltage vs SOC ---
soc_pct = np.linspace(0, 100, 200)
soc_frac = soc_pct / 100.0
# Empirical NMC OCV shape, scaled to 3.0 V (0%), 3.70 V (50%), 4.20 V (100%)
_ocv_shape = lambda s: 3.0 + 1.2 * s - 0.35 * (1 - s) * np.exp(-20 * s) + 0.05 * np.log(s + 0.001) + 0.15 * s**2
_ocv_lin = lambda s: 3.0 + 1.2 * (_ocv_shape(s) - _ocv_shape(0.0)) / (_ocv_shape(1.0) - _ocv_shape(0.0))
_k_mid = 4 * (_ocv_lin(0.5) - 3.70)
ocv_cell = _ocv_lin(soc_frac) - _k_mid * soc_frac * (1 - soc_frac)
n_cells = 96; R_pack = 0.192; I_load = 150
ocv_pack = ocv_cell * n_cells
v_loaded = ocv_pack - I_load * R_pack

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(soc_pct, ocv_pack, "b-", linewidth=2, label="Open-Circuit Voltage (no load)")
ax.plot(soc_pct, v_loaded, "r--", linewidth=2, label=f"Terminal Voltage (150 A load, IR = {I_load * R_pack:.1f} V)")
v_nom = np.interp(50, soc_pct, ocv_pack); v_nom_loaded = np.interp(50, soc_pct, v_loaded)
ax.annotate(f"Nominal (3.70 V/cell): {v_nom:.1f} V",
            xy=(50, v_nom), xytext=(18, v_nom + 20),
            fontsize=10, color="blue", arrowprops=dict(arrowstyle="->", color="blue"))
ax.annotate(f"Loaded (150 A): {v_nom_loaded:.1f} V",
            xy=(50, v_nom_loaded), xytext=(60, v_nom_loaded - 15),
            fontsize=10, color="red", arrowprops=dict(arrowstyle="->", color="red"))
ax.fill_between(soc_pct, v_loaded, ocv_pack, alpha=0.1, color="orange", label="IR voltage drop")
ax.set_xlabel("State of Charge (%)"); ax.set_ylabel("Pack Voltage (V)")
ax.set_title("96s NMC Battery Pack: OCV and Loaded Voltage vs SOC")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3); ax.set_xlim(0, 100)
fig.tight_layout()
save(fig, "ch10_bms_discharge.png")

# --- 10.8.2 Cell Balancing Convergence ---
# Visualization uses compressed time scale to show convergence behavior
R_bleed = 33
v_init = np.array([3.95, 3.97, 3.99, 4.01, 4.03, 4.05, 4.08, 4.10, 4.12, 4.14, 4.16, 4.18])
v_target = v_init.min()
t_min = np.linspace(0, 30, 500)

fig, ax = plt.subplots(figsize=(10, 5))
colors = plt.cm.coolwarm(np.linspace(0, 1, len(v_init)))
for idx, v0 in enumerate(v_init):
    if v0 > v_target:
        # Use a visualization-friendly time constant (~10 min for largest delta)
        tau = 10.0 * (v0 - v_target) / (v_init.max() - v_target)
        tau = max(tau, 3)
        v_t = v_target + (v0 - v_target) * np.exp(-t_min / tau)
    else:
        v_t = np.full_like(t_min, v0)
    ax.plot(t_min, v_t, linewidth=1.5, color=colors[idx],
            label=f"Cell {idx+1}: {v0:.2f} V" if idx % 3 == 0 or idx == 11 else None)
ax.axhline(y=v_target, color="green", linestyle="--", alpha=0.6, linewidth=1.5, label=f"Target: {v_target:.2f} V")
ax.set_xlabel("Balancing Time (minutes)"); ax.set_ylabel("Cell Voltage (V)")
ax.set_title(f"Passive Cell Balancing: 12 Cells with {R_bleed} \u03a9 Bleed Resistors")
ax.legend(fontsize=9, loc="upper right"); ax.grid(True, alpha=0.3); ax.set_ylim(3.93, 4.20)
fig.tight_layout()
save(fig, "ch10_bms_balancing.png")

# --- 10.8.3 SOC Estimation with Drift ---
# Exaggerate drift for visualization (real ±0.5% is too subtle at full scale)
Q_full = 100; soc_init_bms = 85; sensor_error = 0.005
q_discharged = np.linspace(0, 80, 300)
soc_true = soc_init_bms - (q_discharged / Q_full) * 100
drift_ah = sensor_error * q_discharged
drift_soc = (drift_ah / Q_full) * 100
# Exaggerate by 10× for visual clarity; label shows true values
drift_viz = drift_soc * 10
soc_estimated = soc_true + drift_viz * 0.7  # biased high

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(q_discharged, soc_true, "b-", linewidth=2, label="True SOC")
ax.plot(q_discharged, soc_estimated, "r--", linewidth=2, label="Estimated SOC (drift exaggerated 10\u00d7)")
ax.fill_between(q_discharged, soc_true - drift_viz, soc_true + drift_viz,
                alpha=0.15, color="red", label="Uncertainty band (exaggerated 10\u00d7)")
idx_60 = np.argmin(np.abs(q_discharged - 60))
ax.annotate(f"At 60 Ah: true error = \u00b1{drift_soc[idx_60]:.2f}%\n(shown 10\u00d7 for visibility)",
            xy=(60, soc_true[idx_60]), xytext=(30, soc_true[idx_60] + 12),
            fontsize=10, color="darkred", arrowprops=dict(arrowstyle="->", color="darkred"),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
ax.set_xlabel("Charge Discharged (Ah)"); ax.set_ylabel("State of Charge (%)")
ax.set_title("Coulomb Counting SOC Estimation with \u00b10.5% Current Sensor Drift")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3); ax.set_xlim(0, 80); ax.set_ylim(0, 90)
fig.tight_layout()
save(fig, "ch10_bms_soc.png")

# --- 10.9.3 Frequency Regulation Droop Response ---
P_rated_bess = 20  # MW
R_droop = 0.04
f_nom = 60.0
deadband = 0.036  # Hz

freq = np.linspace(59.5, 60.5, 500)
delta_f = freq - f_nom
delta_p = np.zeros_like(delta_f)
for i, df in enumerate(delta_f):
    if abs(df) > deadband:
        df_eff = abs(df) - deadband
        power = P_rated_bess * df_eff / (f_nom * R_droop)
        power = min(power, P_rated_bess)
        delta_p[i] = -np.sign(df) * power  # negative df -> positive power (discharge)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(freq, delta_p, "b-", linewidth=2)
ax.axhline(y=0, color="black", linewidth=0.8)
ax.axvline(x=f_nom, color="gray", linestyle="--", alpha=0.5, label="Nominal 60 Hz")
ax.axvspan(f_nom - deadband, f_nom + deadband, alpha=0.1, color="green", label=f"Deadband ±{deadband} Hz")
# Mark example points from 10.9.3
ax.plot(59.85, 0.95, "ro", markersize=10, zorder=5)
ax.annotate("59.85 Hz → 0.95 MW\n(discharge)", xy=(59.85, 0.95), xytext=(59.6, 4),
            fontsize=9, color="red", arrowprops=dict(arrowstyle="->", color="red"),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
ax.plot(60.10, -0.533, "bs", markersize=10, zorder=5)
ax.annotate("60.10 Hz → −0.533 MW\n(charge)", xy=(60.10, -0.533), xytext=(60.2, -4),
            fontsize=9, color="blue", arrowprops=dict(arrowstyle="->", color="blue"),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
ax.fill_between(freq, 0, delta_p, where=(delta_p > 0), alpha=0.15, color="red", label="Discharge (support)")
ax.fill_between(freq, 0, delta_p, where=(delta_p < 0), alpha=0.15, color="blue", label="Charge (absorb)")
ax.set_xlabel("Grid Frequency (Hz)"); ax.set_ylabel("BESS Power Output (MW)")
ax.set_title(f"BESS Frequency Regulation: {P_rated_bess} MW, {R_droop*100:.0f}% Droop, ±{deadband} Hz Deadband")
ax.legend(fontsize=9, loc="upper right"); ax.grid(True, alpha=0.3)
ax.set_xlim(59.5, 60.5); ax.set_ylim(-12, 12)
fig.tight_layout()
save(fig, "ch10_bess_droop.png")

# --- 10.9.4 Peak Shaving Load Profile ---
hours = np.linspace(0, 24, 288)
# Synthetic commercial load profile
base_load = 2.0 + 0.5 * np.sin(2 * np.pi * (hours - 6) / 24)
peak_bump = 2.5 * np.exp(-0.5 * ((hours - 14) / 1.5)**2)
load_profile = base_load + peak_bump
load_profile = np.clip(load_profile, 1.5, 5.0)

threshold = 3.5
shaved_load = np.minimum(load_profile, threshold)
bess_discharge = load_profile - shaved_load

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(hours, load_profile, "b-", linewidth=2, label="Original Load Profile")
ax.plot(hours, shaved_load, "g-", linewidth=2, label=f"Load with BESS (capped at {threshold} MW)")
ax.fill_between(hours, shaved_load, load_profile, where=(load_profile > threshold),
                alpha=0.3, color="red", label="BESS Discharge (peak shaved)")
ax.axhline(y=threshold, color="green", linestyle="--", alpha=0.6, linewidth=1.5)
ax.axhline(y=5.0, color="red", linestyle=":", alpha=0.5)
ax.annotate("Peak: 5.0 MW", xy=(14, 5.0), xytext=(16, 4.7),
            fontsize=10, color="red", arrowprops=dict(arrowstyle="->", color="red"))
ax.annotate(f"Target: {threshold} MW", xy=(8, threshold), xytext=(3, 4.0),
            fontsize=10, color="green", arrowprops=dict(arrowstyle="->", color="green"))
# Annotate savings
ax.annotate("Demand charge\nsavings: $27k/mo", xy=(14, 4.2), xytext=(18, 4.5),
            fontsize=9, color="darkred",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
ax.set_xlabel("Hour of Day"); ax.set_ylabel("Demand (MW)")
ax.set_title("Commercial Peak Shaving: 1.5 MW / 3.0 MWh BESS")
ax.legend(fontsize=9, loc="upper left"); ax.grid(True, alpha=0.3)
ax.set_xlim(0, 24); ax.set_ylim(0, 5.5)
fig.tight_layout()
save(fig, "ch10_bess_peak_shaving.png")

# --- 10.9.5 Capacity Degradation and LCOS ---
years_bess = np.arange(0, 16)
degradation_rate = 0.025
capacity = 100 * (1 - degradation_rate * years_bess)
annual_discharge = capacity * 0.80 * 365 / 1000  # GWh

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Left: Capacity fade
ax1.bar(years_bess, capacity, color="steelblue", alpha=0.7, edgecolor="navy", linewidth=0.5)
ax1.axhline(y=81.25, color="orange", linestyle="--", linewidth=1.5, label="15-yr average: 81.25 MWh")
ax1.axhline(y=62.5, color="red", linestyle=":", linewidth=1.5, label="End-of-life: 62.5 MWh (37.5% fade)")
ax1.set_xlabel("Year"); ax1.set_ylabel("Usable Capacity (MWh)")
ax1.set_title("100 MWh LFP BESS: 2.5%/yr Capacity Fade")
ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3, axis="y")
ax1.set_xlim(-0.5, 15.5); ax1.set_ylim(0, 110)

# Right: Cumulative energy and LCOS components
capital = 28_000_000
# Year-t discharge with mid-year capacity (same convention as Ex 10.9.5: 355,875 MWh total)
_t_yr = np.arange(1, 16)
_e_yr = 100 * (1 - degradation_rate * (_t_yr - 0.5)) * 0.80 * 365   # MWh/yr
_df = 1.08 ** (-_t_yr)
_pw_cost = capital + np.cumsum(6 * _e_yr * _df)     # capex + PW of O&M
_pw_energy = np.cumsum(_e_yr * _df)                    # PW of energy (discounted too)
lcos_over_time = _pw_cost / _pw_energy
_lcos15 = lcos_over_time[-1]

ax2.plot(_t_yr, lcos_over_time, "r-", linewidth=2, marker="o", markersize=5,
        label="LCOS, cost and energy both discounted")
ax2.axhline(y=_lcos15, color="red", linestyle="--", alpha=0.6, label=f"15-yr LCOS: ${_lcos15:.1f}/MWh")
ax2.axhline(y=140, color="green", linestyle=":", linewidth=1.5, label="Revenue: $140/MWh")
ax2.axhline(y=82.1, color="gray", linestyle="-.", alpha=0.7,
           label="Shortcut (undiscounted energy): $82.1/MWh, misleading")
ax2.annotate("Roughly break-even\n(\\$138–144/MWh vs \\$140/MWh)", xy=(15, _lcos15), xytext=(8.5, 215),
            fontsize=9, arrowprops=dict(arrowstyle="->", color="black"))
ax2.set_xlabel("Project Year (analysis horizon)"); ax2.set_ylabel("LCOS ($/MWh)")
ax2.set_title("Levelized Cost of Storage vs Analysis Horizon")
ax2.legend(fontsize=8, loc="upper right"); ax2.grid(True, alpha=0.3)
ax2.set_xlim(0.5, 15.5); ax2.set_ylim(0, 300)

fig.tight_layout()
save(fig, "ch10_bess_degradation.png")


# --- 10.10.1 CC/CV Charging Profile ---

dt_h = 0.001
# CC phase
t_cc_h = 1.6; I_cc_val = 2.5; V_start = 3.0; V_cutoff = 4.20
t_cc_arr = np.arange(0, t_cc_h, dt_h)
v_cc = V_start + (V_cutoff - V_start) * (t_cc_arr / t_cc_h) ** 0.7
i_cc_arr = np.full_like(t_cc_arr, I_cc_val)

# CV phase
tau_cv = 0.4; I_term = 0.25
t_cv_end = -tau_cv * np.log(I_term / I_cc_val)
t_cv_arr = np.arange(0, t_cv_end, dt_h)
i_cv_arr = I_cc_val * np.exp(-t_cv_arr / tau_cv)
v_cv = np.full_like(t_cv_arr, V_cutoff)

t_total = np.concatenate([t_cc_arr, t_cc_h + t_cv_arr])
v_total = np.concatenate([v_cc, v_cv])
i_total = np.concatenate([i_cc_arr, i_cv_arr])
q_total = np.cumsum(i_total * dt_h)

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
ax1.plot(t_total, v_total, "b-", linewidth=2)
ax1.axhline(y=V_cutoff, color="red", linestyle="--", alpha=0.5, label=f"Cutoff {V_cutoff} V")
ax1.axvline(x=t_cc_h, color="gray", linestyle=":", alpha=0.7)
ax1.set_ylabel("Cell Voltage (V)"); ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3)
ax1.set_ylim(2.8, 4.4)
ax1.set_title("CC/CV Charging Profile — 5.0 Ah NMC 21700 Cell at 0.5C")
ax1.text(t_cc_h / 2, 3.1, "CC Phase", ha="center", fontsize=11, fontweight="bold", color="green")
ax1.text(t_cc_h + t_cv_end / 2, 3.1, "CV Phase", ha="center", fontsize=11, fontweight="bold", color="purple")

ax2.plot(t_total, i_total, "r-", linewidth=2)
ax2.axhline(y=I_term, color="orange", linestyle="--", alpha=0.5, label=f"Termination {I_term} A (C/20)")
ax2.axvline(x=t_cc_h, color="gray", linestyle=":", alpha=0.7)
ax2.set_ylabel("Charge Current (A)"); ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)
ax2.set_ylim(0, 3.0)

ax3.plot(t_total, q_total, "g-", linewidth=2)
ax3.axhline(y=5.0, color="gray", linestyle="--", alpha=0.5, label="Rated 5.0 Ah")
ax3.axvline(x=t_cc_h, color="gray", linestyle=":", alpha=0.7)
ax3.set_xlabel("Time (hours)"); ax3.set_ylabel("Charge Delivered (Ah)")
ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3)

fig.tight_layout()
save(fig, "ch10_cccv_charging.png")

# --- 10.10.4 Fast Charging Thermal ---

I_chg = 280; R_25C = 0.6e-3; R_5C = 1.5e-3
m_cell = 5.5; cp_cell = 1100; T_max_safe = 45
Q_25C = I_chg**2 * R_25C; Q_5C = I_chg**2 * R_5C
t_m = np.linspace(0, 60, 500); t_s = t_m * 60
T_from25 = 25 + Q_25C * t_s / (m_cell * cp_cell)
T_from5 = 5 + Q_5C * t_s / (m_cell * cp_cell)
t_lim = m_cell * cp_cell * (T_max_safe - 5) / Q_5C / 60

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.plot(t_m, T_from25, "b-", linewidth=2, label="Start at 25°C (R = 0.6 mΩ)")
ax1.plot(t_m, T_from5, "r-", linewidth=2, label="Start at 5°C (R = 1.5 mΩ)")
ax1.axhline(y=T_max_safe, color="red", linestyle="--", alpha=0.6, label=f"Max safe {T_max_safe}°C")
ax1.axvline(x=t_lim, color="red", linestyle=":", alpha=0.5)
ax1.annotate(f"Limit at {t_lim:.1f} min", xy=(t_lim, T_max_safe), xytext=(t_lim + 5, 50),
             fontsize=9, color="red", arrowprops=dict(arrowstyle="->", color="red"),
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
ax1.fill_between(t_m, T_max_safe, 70, alpha=0.08, color="red", label="Plating risk zone")
ax1.set_xlabel("Time (minutes)"); ax1.set_ylabel("Cell Temperature (°C)")
ax1.set_title("Adiabatic Temperature Rise — 280 Ah LFP at 1C")
ax1.legend(fontsize=9, loc="upper left"); ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, 60); ax1.set_ylim(0, 70)

bars = ax2.bar(["25°C\n(0.6 mΩ)", "5°C\n(1.5 mΩ)"], [Q_25C, Q_5C],
               color=["#6699CC", "#CC4444"], edgecolor="black", linewidth=0.8, width=0.5)
for bar, q in zip(bars, [Q_25C, Q_5C]):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
             f"{q:.1f} W", ha="center", fontsize=12, fontweight="bold")
ax2.set_ylabel("I²R Heat Generation (W)")
ax2.set_title("Heat Generation: I²R at 280 A (1C)")
ax2.grid(True, alpha=0.3, axis="y"); ax2.set_ylim(0, 140)
ax2.annotate("2.5× increase", xy=(1, Q_5C / 2), fontsize=11, fontweight="bold", color="darkred", ha="center")

fig.tight_layout()
save(fig, "ch10_fast_charging_thermal.png")

# --- 10.10.5 Wireless Charging Efficiency ---

k_arr = np.linspace(0.01, 0.8, 500)
def _eta_max(k, Q1, Q2):
    kQQ = k**2 * Q1 * Q2
    return kQQ / (1 + np.sqrt(1 + kQQ))**2

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(k_arr, _eta_max(k_arr, 712, 890) * 100, "b-", linewidth=2, label="EV (Q₁=712, Q₂=890)")
ax.plot(k_arr, _eta_max(k_arr, 200, 250) * 100, "g-", linewidth=2, label="Mid-range (Q₁=200, Q₂=250)")
ax.plot(k_arr, _eta_max(k_arr, 31, 11) * 100, "r-", linewidth=2, label="Qi consumer (Q₁=31, Q₂=11)")
ax.axvspan(0.1, 0.3, alpha=0.1, color="blue", label="EV range (k = 0.1–0.3)")
ax.axvspan(0.5, 0.8, alpha=0.1, color="red", label="Qi range (k = 0.5–0.8)")
ax.plot(0.20, _eta_max(0.20, 712, 890) * 100, "bo", markersize=10, zorder=5)
ax.annotate(f"Example 10.10.5\nk = 0.20, η = {_eta_max(0.20, 712, 890)*100:.1f}%",
            xy=(0.20, _eta_max(0.20, 712, 890) * 100), xytext=(0.35, 96),
            fontsize=9, arrowprops=dict(arrowstyle="->", color="blue"),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
ax.set_xlabel("Coupling Coefficient (k)"); ax.set_ylabel("Maximum Theoretical Efficiency (%)")
ax.set_title("Wireless Charging Efficiency vs Coupling Coefficient")
ax.legend(fontsize=9, loc="lower right"); ax.grid(True, alpha=0.3)
ax.set_xlim(0, 0.8); ax.set_ylim(0, 100)

fig.tight_layout()
save(fig, "ch10_wireless_charging_efficiency.png")


# --- 10.11.2 Ragone Plot ---
import matplotlib.patches as _mp10_rag
_technologies_g = [
    (1e-3,  0.05,   1e6,   1e8,   "Conventional\nCapacitor",  "#9B59B6"),
    (1,     15,     500,   1e4,   "EDLC\n(Supercapacitor)",   "#2980B9"),
    (5,     30,     200,   5e3,   "Pseudocapacitor /\nHybrid", "#27AE60"),
    (10,    30,     100,   2e3,   "Lithium-Ion\nCapacitor",    "#1ABC9C"),
    (20,    40,     50,    300,   "Lead-Acid\nBattery",        "#E67E22"),
    (100,   250,    100,   1000,  "Li-Ion\nBattery",           "#E74C3C"),
    (150,   400,    50,    500,   "Li-S / Li-Air\n(emerging)", "#C0392B"),
]
fig, ax = plt.subplots(figsize=(10, 7))
for _emin, _emax, _pmin, _pmax, _lbl, _col in _technologies_g:
    _rect_g = _mp10_rag.FancyBboxPatch(
        (_emin, _pmin), _emax - _emin, _pmax - _pmin,
        boxstyle="round,pad=0", linewidth=1.5,
        edgecolor=_col, facecolor=_col, alpha=0.20,
    )
    ax.add_patch(_rect_g)
    _xe = (_emin * _emax) ** 0.5
    _xp = (_pmin * _pmax) ** 0.5
    ax.text(_xe, _xp, _lbl, ha="center", va="center",
            fontsize=8.5, color=_col, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7, edgecolor="none"))
ax.plot(5.9, 8000, "b^", markersize=11, zorder=6, label="Example 10.11.2 EDLC")
ax.annotate("§10.11.2\nEDLC example", xy=(5.9, 8000), xytext=(2, 12000),
            fontsize=8, color="#2980B9", arrowprops=dict(arrowstyle="->", color="#2980B9"))
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Specific Energy (Wh/kg)", fontsize=11)
ax.set_ylabel("Specific Power (W/kg)", fontsize=11)
ax.set_title("Ragone Plot — Energy Storage Technology Comparison\n"
             "(Approximate performance envelopes; actual values vary by product and condition)", fontsize=11)
ax.set_xlim(5e-4, 600); ax.set_ylim(30, 2e8)
ax.grid(True, which="both", alpha=0.25)
fig.tight_layout()
save(fig, "ch10_supercap_ragone.png")


# --- 10.11.3 Supercapacitor Discharge Voltage Profile ---
_C_g = 10.0; _ESR_g = 0.050; _V0_g = 16.2; _I_g = 20.0
_Vmin_g = _V0_g / 2
_t_end_g = (_V0_g - _Vmin_g) / (_I_g / _C_g)
_t_g = np.linspace(0, _t_end_g + 0.5, 500)
_Vc_g   = np.where(_t_g <= _t_end_g, _V0_g - (_I_g / _C_g) * _t_g, _Vmin_g)
_Vt_g   = np.where(_t_g <= _t_end_g, _Vc_g - _I_g * _ESR_g,        _Vmin_g)
_Vb_g   = np.full_like(_t_g, np.mean(_Vc_g[_t_g <= _t_end_g]))
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(_t_g, _Vc_g,  "b-",  linewidth=2.5, label="V_C (capacitor voltage, ideal)")
ax.plot(_t_g, _Vt_g,  "r--", linewidth=2.0, label=f"V_terminal (ESR = {_ESR_g*1000:.0f} mΩ)")
ax.plot(_t_g, _Vb_g,  "g:",  linewidth=1.5, alpha=0.7,
        label=f"Battery reference (flat at {_Vb_g[0]:.1f} V)")
ax.annotate(f"ESR drop = {_I_g*_ESR_g:.1f} V",
            xy=(0.1, _V0_g - _I_g * _ESR_g), xytext=(0.8, _V0_g - _I_g * _ESR_g - 2.5),
            fontsize=9, color="red", arrowprops=dict(arrowstyle="->", color="red"))
ax.axvline(x=_t_end_g, color="gray", linestyle="--", alpha=0.6, linewidth=1.2)
ax.axhline(y=_Vmin_g,  color="gray", linestyle="--", alpha=0.6, linewidth=1.2)
ax.annotate(f"t = {_t_end_g:.2f} s, V₀/2 = {_Vmin_g:.1f} V\n(75% energy extracted)",
            xy=(_t_end_g, _Vmin_g), xytext=(_t_end_g - 1.8, _Vmin_g + 2.5),
            fontsize=9, color="gray", arrowprops=dict(arrowstyle="->", color="gray"))
ax.set_xlabel("Time (s)", fontsize=11); ax.set_ylabel("Voltage (V)", fontsize=11)
ax.set_title(f"Supercapacitor Constant-Current Discharge (C={_C_g} F, ESR={_ESR_g*1000:.0f} mΩ, "
             f"V₀={_V0_g} V, I={_I_g:.0f} A)", fontsize=11)
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
ax.set_xlim(0, _t_end_g + 0.5); ax.set_ylim(0, _V0_g + 2)
fig.tight_layout()
save(fig, "ch10_supercap_discharge.png")


# --- 10.11.1 EDLC Fundamentals: Energy vs Voltage ---
_C_edlc_g = 750.0
_V_org_g  = 2.7
_V_aq_g   = 1.2
_V_std_g  = 2.5
_v_sw_g   = np.linspace(0, _V_org_g, 500)
_E_sw_g   = 0.5 * _C_edlc_g * _v_sw_g**2
_E_org_g  = 0.5 * _C_edlc_g * _V_org_g**2
_E_aq_g   = 0.5 * _C_edlc_g * _V_aq_g**2
_E_std_g  = 0.5 * _C_edlc_g * _V_std_g**2
fig, (ax_ec_g, ax_eb_g) = plt.subplots(1, 2, figsize=(12, 5))
ax_ec_g.plot(_v_sw_g, _E_sw_g, "b-", linewidth=2.5, label="E = ½CV²  (C = 750 F)")
_v_use_g    = np.linspace(_V_org_g / 2, _V_org_g, 200)
_E_use_g    = 0.5 * _C_edlc_g * _v_use_g**2
ax_ec_g.fill_between(_v_use_g, _E_use_g, alpha=0.25, color="green",
                     label="Usable 75%  (V_max/2 → V_max)")
_v_str_g    = np.linspace(0, _V_org_g / 2, 200)
_E_str_g    = 0.5 * _C_edlc_g * _v_str_g**2
ax_ec_g.fill_between(_v_str_g, _E_str_g, alpha=0.12, color="red",
                     label="Stranded 25%  (0 → V_max/2)")
ax_ec_g.axvline(x=_V_org_g / 2, color="gray", linestyle="--", alpha=0.5, linewidth=1.2)
ax_ec_g.plot(_V_org_g, _E_org_g, "bo", markersize=10, zorder=5)
ax_ec_g.plot(_V_aq_g,  _E_aq_g,  "rs", markersize=10, zorder=5)
ax_ec_g.annotate(f"Organic max\n{_E_org_g:.0f} J  ({_E_org_g/3600:.3f} Wh)",
                 xy=(_V_org_g, _E_org_g), xytext=(1.85, _E_org_g - 280),
                 fontsize=9, color="blue", arrowprops=dict(arrowstyle="->", color="blue"))
ax_ec_g.annotate(f"Aqueous max\n{_E_aq_g:.0f} J  ({_E_aq_g/3600:.4f} Wh)",
                 xy=(_V_aq_g, _E_aq_g), xytext=(0.2, _E_aq_g + 350),
                 fontsize=9, color="red", arrowprops=dict(arrowstyle="->", color="red"))
ax_ec_g.text(1.6, 1600, f"Ratio: {_E_org_g/_E_aq_g:.2f}×", fontsize=11,
             fontweight="bold", color="purple")
ax_ec_g.set_xlabel("Cell Voltage (V)"); ax_ec_g.set_ylabel("Energy Stored (J)")
ax_ec_g.set_title(f"EDLC Energy vs Voltage  (C = {_C_edlc_g:.0f} F)")
ax_ec_g.legend(fontsize=9); ax_ec_g.grid(True, alpha=0.3)
ax_ec_g.set_xlim(0, _V_org_g * 1.05); ax_ec_g.set_ylim(0, _E_org_g * 1.18)
_v_lab_g = ["Aqueous\n1.2 V", "Organic\n2.5 V", "Organic\n2.7 V"]
_en_g    = [_E_aq_g, _E_std_g, _E_org_g]
_bc_g    = ["#E74C3C", "#F39C12", "#2980B9"]
_bars_g  = ax_eb_g.bar(_v_lab_g, _en_g, color=_bc_g, edgecolor="black", linewidth=0.8)
for _b_g, _ej_g in zip(_bars_g, _en_g):
    ax_eb_g.text(_b_g.get_x() + _b_g.get_width() / 2, _ej_g + 50,
                 f"{_ej_g:.0f} J\n({_ej_g/3600*1000:.0f} mWh)",
                 ha="center", fontsize=10, fontweight="bold")
ax_eb_g.set_ylabel("Energy Stored (J)")
ax_eb_g.set_title(f"Energy at Different V_max  (C = {_C_edlc_g:.0f} F)")
ax_eb_g.grid(True, alpha=0.3, axis="y"); ax_eb_g.set_ylim(0, _E_org_g * 1.22)
fig.tight_layout()
save(fig, "ch10_supercap_edlc_energy.png")


# --- 10.11.4 Series-Parallel Bank Design ---
_C_cb_g  = 3000.0; _V_cb_g = 2.7
_E_cb_g  = 0.5 * _C_cb_g * _V_cb_g**2
_ns_g    = np.arange(1, 28)
def _bank_g(ns, np_):
    V = ns * _V_cb_g; C = np_ * _C_cb_g / ns; E = 0.5 * C * V**2
    return V, C, E
_V1_g, _C1_g, _E1_g = _bank_g(_ns_g, 1)
_V2_g, _C2_g, _E2_g = _bank_g(_ns_g, 2)
fig, (ax_bv_g, ax_bc_g, ax_be_g) = plt.subplots(1, 3, figsize=(14, 5))
ax_bv_g.plot(_ns_g, _V1_g, "b-o", linewidth=2, markersize=5, label="n_p = 1")
ax_bv_g.plot(_ns_g, _V2_g, "r--s", linewidth=2, markersize=5, label="n_p = 2 (same V)")
ax_bv_g.set_xlabel("Series Cells (n_s)"); ax_bv_g.set_ylabel("Bank Voltage (V)")
ax_bv_g.set_title("Bank Voltage vs n_s"); ax_bv_g.legend(fontsize=9); ax_bv_g.grid(True, alpha=0.3)
ax_bc_g.plot(_ns_g, _C1_g, "b-o", linewidth=2, markersize=5, label="n_p = 1")
ax_bc_g.plot(_ns_g, _C2_g, "r--s", linewidth=2, markersize=5, label="n_p = 2")
ax_bc_g.set_xlabel("Series Cells (n_s)"); ax_bc_g.set_ylabel("Bank Capacitance (F)")
ax_bc_g.set_title("Bank Capacitance vs n_s"); ax_bc_g.legend(fontsize=9); ax_bc_g.grid(True, alpha=0.3)
ax_be_g.plot(_ns_g, _E1_g / 3600, "b-o", linewidth=2, markersize=5, label="n_p = 1")
ax_be_g.plot(_ns_g, _E2_g / 3600, "r--s", linewidth=2, markersize=5, label="n_p = 2")
ax_be_g.axhline(y=_E_cb_g / 3600, color="gray", linestyle=":", alpha=0.5,
                label=f"1 cell = {_E_cb_g/3600:.2f} Wh")
_ns_ex_g, _np_ex_g = 18, 2
_, _, _E_ex_g = _bank_g(_ns_ex_g, _np_ex_g)
ax_be_g.plot(_ns_ex_g, _E_ex_g / 3600, "g*", markersize=15, zorder=6,
             label=f"Ex 10.11.4: n_s={_ns_ex_g}, n_p={_np_ex_g}\n{_E_ex_g/3600:.1f} Wh @ 48.6 V")
ax_be_g.set_xlabel("Series Cells (n_s)"); ax_be_g.set_ylabel("Bank Energy (Wh)")
ax_be_g.set_title("Bank Energy vs n_s\n(E = n_s × n_p × E_cell)")
ax_be_g.legend(fontsize=8, loc="upper left"); ax_be_g.grid(True, alpha=0.3)
fig.suptitle(f"Series-Parallel Bank Design  (C_cell = {_C_cb_g:.0f} F, V_cell = {_V_cb_g} V)",
             fontsize=12, fontweight="bold")
fig.tight_layout()
save(fig, "ch10_supercap_bank_design.png")


# --- 10.11.5 Applications: Regenerative Braking Cycle ---
_C_rg_g = 2.67; _Vmn_g = 100.0; _Vmx_g = 200.0
_E_rg_g = 40_000; _tb_g = 5.0; _th_g = 1.0; _ta_g = 5.0
_Ir_g   = _E_rg_g / (_tb_g * (_Vmn_g + _Vmx_g) / 2)
_dt_g   = 0.02
_t_b_g  = np.arange(0, _tb_g, _dt_g)
_t_h_g  = np.arange(0, _th_g, _dt_g)
_t_a_g  = np.arange(0, _ta_g, _dt_g)
_Vc_b_g = _Vmn_g + (_Ir_g / _C_rg_g) * _t_b_g
_Vc_h_g = np.full_like(_t_h_g, _Vmx_g)
_Vc_a_g = _Vmx_g - (_Ir_g / _C_rg_g) * _t_a_g
_I_b_g  = np.full_like(_t_b_g,  _Ir_g)
_I_h_g  = np.zeros_like(_t_h_g)
_I_a_g  = np.full_like(_t_a_g, -_Ir_g)
_P_b_g  = (_Vc_b_g * _Ir_g)  / 1000
_P_h_g  = np.zeros_like(_t_h_g)
_P_a_g  = -(_Vc_a_g * _Ir_g) / 1000
_tall_g = np.concatenate([_t_b_g, _tb_g + _t_h_g, _tb_g + _th_g + _t_a_g])
_Vca_g  = np.concatenate([_Vc_b_g, _Vc_h_g, _Vc_a_g])
_Ia_g   = np.concatenate([_I_b_g,  _I_h_g,  _I_a_g])
_Pa_g   = np.concatenate([_P_b_g,  _P_h_g,  _P_a_g])
fig, (ax_rv_g, ax_ri_g, ax_rp_g) = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
for _ax_rg in (ax_rv_g, ax_ri_g, ax_rp_g):
    _ax_rg.axvspan(0, _tb_g, alpha=0.06, color="green")
    _ax_rg.axvspan(_tb_g, _tb_g + _th_g, alpha=0.06, color="gray")
    _ax_rg.axvspan(_tb_g + _th_g, _tb_g + _th_g + _ta_g, alpha=0.06, color="orange")
ax_rv_g.plot(_tall_g, _Vca_g, "b-", linewidth=2.5)
ax_rv_g.axhline(y=_Vmx_g, color="red",  linestyle="--", alpha=0.4, label=f"V_max = {_Vmx_g:.0f} V")
ax_rv_g.axhline(y=_Vmn_g, color="gray", linestyle="--", alpha=0.4, label=f"V_min = {_Vmn_g:.0f} V")
ax_rv_g.set_ylabel("V_C (V)")
ax_rv_g.set_title(f"Regenerative Braking Cycle — Light Rail Tram\n"
                  f"C = {_C_rg_g} F,  V range = {_Vmn_g:.0f}–{_Vmx_g:.0f} V,  I_avg = {_Ir_g:.1f} A")
ax_rv_g.legend(fontsize=9); ax_rv_g.grid(True, alpha=0.3)
ax_rv_g.set_ylim(_Vmn_g * 0.82, _Vmx_g * 1.12)
ax_rv_g.text(2.5, _Vmn_g + 5, "Braking\n(charging)", ha="center",
             fontsize=10, color="darkgreen", fontweight="bold")
ax_rv_g.text(_tb_g + _th_g / 2, _Vmx_g - 10, "Hold", ha="center", fontsize=9, color="gray")
ax_rv_g.text(_tb_g + _th_g + 2.5, _Vmn_g + 5, "Acceleration\n(discharging)",
             ha="center", fontsize=10, color="darkorange", fontweight="bold")
ax_ri_g.plot(_tall_g, _Ia_g, "r-", linewidth=2)
ax_ri_g.axhline(y=0, color="black", linewidth=0.8)
ax_ri_g.set_ylabel("Current (A)"); ax_ri_g.set_ylim(-_Ir_g * 1.4, _Ir_g * 1.4)
ax_ri_g.grid(True, alpha=0.3)
ax_ri_g.text(2.5,  _Ir_g * 0.45, f"+{_Ir_g:.1f} A", ha="center", fontsize=10, color="darkgreen")
ax_ri_g.text(_tb_g + _th_g + 2.5, -_Ir_g * 0.45, f"−{_Ir_g:.1f} A",
             ha="center", fontsize=10, color="darkorange")
ax_rp_g.fill_between(_tall_g, _Pa_g, 0, where=(_Pa_g >= 0),
                     alpha=0.3, color="green", label=f"Regen in ≈ {_E_rg_g/1000:.0f} kJ")
ax_rp_g.fill_between(_tall_g, _Pa_g, 0, where=(_Pa_g <= 0),
                     alpha=0.3, color="orange", label="Traction assist")
ax_rp_g.plot(_tall_g, _Pa_g, "k-", linewidth=2)
ax_rp_g.axhline(y=0, color="black", linewidth=0.8)
ax_rp_g.set_xlabel("Time (s)"); ax_rp_g.set_ylabel("Power (kW)")
ax_rp_g.legend(fontsize=9, loc="lower right"); ax_rp_g.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch10_supercap_regen.png")


# --- §10.12.1 PV Module I-V and P-V Curves — Effect of Irradiance ---
fig, (ax_iv, ax_pv) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
fig.suptitle("PV Module I-V and P-V Curves — Effect of Irradiance at 25 °C\n"
             "(60-cell mono-Si: V_oc = 45 V, I_sc = 9.0 A at STC)",
             fontsize=12, fontweight="bold")

# Single-diode model parameters at STC (G=1000 W/m²)
_Isc_stc = 9.0       # A
_Voc_stc = 45.0      # V
_n_id    = 1.3       # ideality factor
_Ns      = 60        # cells in series
_Vt      = 0.02585 * _Ns          # module thermal voltage (V)
_a       = _n_id * _Vt            # n·V_T for module
_I0      = _Isc_stc / np.exp(_Voc_stc / _a)   # saturation current (A)

_irradiances = [1000, 750, 500, 250]
_colors      = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
_labels      = ["1000 W/m² (STC)", "750 W/m²", "500 W/m²", "250 W/m²"]

for _G, _col, _lbl in zip(_irradiances, _colors, _labels):
    _Isc_g = _Isc_stc * (_G / 1000)
    _Voc_g = _Voc_stc + _a * np.log(_G / 1000) if _G < 1000 else _Voc_stc
    _I0_g  = _Isc_g / np.exp(_Voc_g / _a)

    _Vv = np.linspace(0, _Voc_g * 1.01, 500)
    _Ii = _Isc_g - _I0_g * (np.exp(_Vv / _a) - 1)
    _Ii = np.clip(_Ii, 0, None)
    _Pp = _Vv * _Ii

    # Find MPP
    _idx_mpp = np.argmax(_Pp)
    _Vmp_g   = _Vv[_idx_mpp]
    _Imp_g   = _Ii[_idx_mpp]
    _Pmp_g   = _Pp[_idx_mpp]

    ax_iv.plot(_Vv, _Ii, color=_col, linewidth=2, label=_lbl)
    ax_iv.plot(_Vmp_g, _Imp_g, "o", color=_col, markersize=7)

    ax_pv.plot(_Vv, _Pp, color=_col, linewidth=2, label=f"{_lbl}  (P_max = {_Pmp_g:.0f} W)")
    ax_pv.plot(_Vmp_g, _Pmp_g, "o", color=_col, markersize=7)

ax_iv.set_ylabel("Current (A)", fontsize=11)
ax_iv.set_title("I-V Curves (dots = MPP)", fontsize=11)
ax_iv.legend(fontsize=9, loc="upper right")
ax_iv.set_ylim(0, 10)
ax_iv.grid(True, alpha=0.3)

ax_pv.set_xlabel("Voltage (V)", fontsize=11)
ax_pv.set_ylabel("Power (W)", fontsize=11)
ax_pv.set_title("P-V Curves (dots = MPP)", fontsize=11)
ax_pv.legend(fontsize=9, loc="upper left")
ax_pv.set_ylim(0, 360)
ax_pv.grid(True, alpha=0.3)

fig.tight_layout()
save(fig, "ch10_pv_iv_curves.png")

# ============================================================
# Chapter 10: figures added after the Ch 10 sanity re-pass.
# Every number below comes from the example or prose of the subsection the
# figure sits in, so the figure and the text agree.
# ============================================================

# --- §10.1 Device selection map: blocking voltage vs switching frequency ---
fig, ax = plt.subplots(figsize=(10, 6.2))
# (name, f_min, f_max [Hz], V_min, V_max [V], color, label position)
_c10_dev = [
    ("Thyristor\n(up to 12 kV,\nline frequency)", 50, 1e3, 1e3, 12e3, "#8c564b", (220, 3.2e3)),
    ("Si IGBT\n(> 600 V, ≤ 20–50 kHz)", 1e3, 50e3, 600, 6.5e3, "#ff7f0e", (7e3, 2.2e3)),
    ("SiC MOSFET\n(650 V – 3.3 kV)", 10e3, 500e3, 650, 3.3e3, "#d62728", (80e3, 1.45e3)),
    ("Si MOSFET\n(< 600–650 V)", 10e3, 1e6, 20, 650, "#1f77b4", (40e3, 60)),
    ("GaN HEMT\n(100–650 V, 1–10 MHz)", 100e3, 10e6, 100, 650, "#2ca02c", (1.6e6, 230)),
]
for _n, _f0, _f1, _v0, _v1, _c, (_tx, _ty) in _c10_dev:
    ax.fill([_f0, _f1, _f1, _f0], [_v0, _v0, _v1, _v1], color=_c, alpha=0.22,
            edgecolor=_c, linewidth=1.8)
    ax.text(_tx, _ty, _n, color=_c, fontsize=10, fontweight="bold",
            ha="center", va="center")
ax.plot(200e3, 48, "k*", markersize=13, zorder=5)
ax.annotate("Ex 10.1.2: 48 V, 200 kHz", xy=(200e3, 48), xytext=(2.5e5, 16),
            fontsize=9, arrowprops=dict(arrowstyle="->", color="black"))
ax.plot(100e3, 400, "kD", markersize=8, zorder=5)
ax.annotate("Ex 10.1.5: 400 V PFC, 100 kHz\n(Si SJ vs SiC, both 650 V)", xy=(100e3, 400),
            xytext=(1.2e3, 150), fontsize=9, arrowprops=dict(arrowstyle="->", color="black"))
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(20, 3e7); ax.set_ylim(10, 2e4)
ax.set_xlabel("Switching frequency (Hz)")
ax.set_ylabel("Device blocking voltage (V)")
ax.set_title("Power Switch Selection: Voltage vs Switching Frequency (approximate regions, §10.1)")
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
save(fig, "ch10_device_map.png")

# --- §10.1.2 MOSFET switching waveforms and V-I overlap loss (Example 10.1.2) ---
_c10_V, _c10_I, _c10_R = 48.0, 10.0, 0.0585   # bus V, drain A, R_DS(on) at 100 °C
_c10_ton, _c10_toff = 20.0, 30.0               # ns
fig, axs = plt.subplots(2, 2, figsize=(12, 6.8), sharex="col",
                        gridspec_kw={"height_ratios": [1.15, 1]})
_t = np.linspace(-10, 40, 2001)
# Turn-on (clamped inductive load): current rises first, then voltage falls.
_tri = _c10_ton / 2
_i_on = np.clip(_t / _tri, 0, 1) * _c10_I
_v_on = np.where(_t < _tri, _c10_V,
                 np.clip(_c10_V - (_t - _tri) / (_c10_ton - _tri) * _c10_V, 0, None))
_v_on = np.maximum(_v_on, _c10_I * _c10_R * (_t >= _c10_ton))
_t2 = np.linspace(-10, 50, 2001)
_trv = _c10_toff / 2
_v_off = np.where(_t2 < 0, _c10_I * _c10_R, np.clip(_t2 / _trv, 0, 1) * _c10_V)
_i_off = np.where(_t2 < _trv, _c10_I,
                  np.clip(_c10_I - (_t2 - _trv) / (_c10_toff - _trv) * _c10_I, 0, None))
for _col, (_tt, _vv, _ii, _ttl, _tsw) in enumerate([
        (_t, _v_on, _i_on, f"Turn-on (t_on = {_c10_ton:.0f} ns)", _c10_ton),
        (_t2, _v_off, _i_off, f"Turn-off (t_off = {_c10_toff:.0f} ns)", _c10_toff)]):
    _a = axs[0, _col]
    _a.plot(_tt, _vv, "b-", linewidth=2, label="v_DS")
    _a.set_ylabel("v_DS (V)", color="b"); _a.set_ylim(-3, 58)
    _a2 = _a.twinx()
    _a2.plot(_tt, _ii, "r-", linewidth=2, label="i_D")
    _a2.set_ylabel("i_D (A)", color="r"); _a2.set_ylim(-0.6, 12)
    _a.set_title(_ttl); _a.grid(True, alpha=0.3)
    _a.legend(loc="center left", fontsize=9); _a2.legend(loc="center right", fontsize=9)
    _p = _vv * _ii
    _msk = (_tt >= 0) & (_tt <= _tsw)
    _E = np.trapezoid(_p[_msk], _tt[_msk]) * 1e-9 * 1e6   # µJ, transition only
    _b = axs[1, _col]
    _b.plot(_tt, _p, "k-", linewidth=1.8)
    _b.fill_between(_tt, 0, _p, where=(_tt >= 0) & (_tt <= _tsw), color="orange", alpha=0.45,
                    label=f"Overlap energy = ½·V·I·t = {_E:.1f} µJ")
    _b.set_ylabel("p = v_DS·i_D (W)"); _b.set_xlabel("Time (ns)")
    _b.set_ylim(0, 560); _b.grid(True, alpha=0.3); _b.legend(loc="upper right", fontsize=9)
fig.suptitle("MOSFET Hard-Switching Waveforms (Example 10.1.2: 48 V, 10 A, 200 kHz)\n"
             "P_sw = (4.8 + 7.2) µJ × 200 kHz = 2.40 W;  P_cond = 10² × 58.5 mΩ = 5.85 W;  "
             "P_total = 8.25 W", fontsize=11)
fig.tight_layout()
save(fig, "ch10_mosfet_switching.png")

# --- §10.2.2 Six-pulse bridge output and line-to-line envelopes (Example 10.2.2) ---
_c10_Vll, _c10_f = 480.0, 60.0
_c10_Vpk = _c10_Vll * np.sqrt(2)                       # 678.8 V
_c10_Vdc = 3 / np.pi * _c10_Vpk                         # 648.2 V
_c10_Vmin = _c10_Vpk * np.cos(np.pi / 6)                # 587.9 V
_t = np.linspace(0, 1 / _c10_f, 4000)
_w = 2 * np.pi * _c10_f
_ll = {"v_ab": 0, "v_ac": -60, "v_bc": -120, "v_ba": -180, "v_ca": -240, "v_cb": -300}
_cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
fig, ax = plt.subplots(figsize=(11, 5.6))
_env = []
for (_n, _ph), _c in zip(_ll.items(), _cols):
    _v = _c10_Vpk * np.sin(_w * _t + np.radians(30 + _ph))
    _env.append(_v)
    ax.plot(_t * 1e3, _v, color=_c, linewidth=1, alpha=0.55, label=_n)
_vo = np.max(_env, axis=0)
ax.plot(_t * 1e3, _vo, "k-", linewidth=2.6, label="v_dc (bridge output)")
ax.axhline(_c10_Vdc, color="red", linestyle="--", linewidth=1.5,
           label=f"V_dc = (3/π)·V_pk(LL) = {_c10_Vdc:.1f} V")
ax.axhline(_c10_Vmin, color="gray", linestyle=":", linewidth=1.2)
ax.axhline(_c10_Vpk, color="gray", linestyle=":", linewidth=1.2)
_tval = 1e3 / (12 * _c10_f)   # first valley, 1.39 ms
ax.annotate("", xy=(_tval, _c10_Vpk), xytext=(_tval, _c10_Vmin),
            arrowprops=dict(arrowstyle="<->", color="black", linewidth=1.4, shrinkA=0, shrinkB=0))
ax.annotate(f"Ripple {_c10_Vpk - _c10_Vmin:.1f} V p-p = V_pk(1 − cos 30°), 14.0% of V_dc",
            xy=(_tval, _c10_Vpk + 5), xytext=(2.3, 770), fontsize=9.5,
            arrowprops=dict(arrowstyle="->", color="black"))
ax.text(9.0, 770, f"V_pk(LL) = {_c10_Vpk:.1f} V (dotted, top)", fontsize=9)
ax.text(13.0, 770, f"V_pk cos 30° = {_c10_Vmin:.1f} V (dotted)", fontsize=9)
ax.set_xlim(0, 1e3 / _c10_f); ax.set_ylim(-760, 840)
ax.set_xlabel("Time (ms)"); ax.set_ylabel("Voltage (V)")
ax.set_title("Six-Pulse Diode Bridge, 480 V(LL) 60 Hz: Output Rides the Highest Line-to-Line Voltage "
             "(ripple at 360 Hz; RMS ripple ≈ 4.2% = 27.2 V)", fontsize=10)
ax.legend(loc="lower left", fontsize=8.5, ncol=4)
ax.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch10_six_pulse.png")

# --- §10.3.5 LLC resonant tank gain vs normalized frequency (Example 10.3.5) ---
_c10_k = 250 / 50                                       # L_m / L_r = 5
_c10_fr = 1 / (2 * np.pi * np.sqrt(50e-6 * 10e-9))      # 225 kHz
_fn = np.logspace(np.log10(0.25), np.log10(3.0), 2000)
fig, ax = plt.subplots(figsize=(10, 6))
for _Q, _c in zip([0.2, 0.5, 1.0, 2.0], ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]):
    _M = 1 / np.sqrt((1 + (1 - 1 / _fn**2) / _c10_k) ** 2 + (_Q * (_fn - 1 / _fn)) ** 2)
    ax.plot(_fn, _M, color=_c, linewidth=2, label=f"Q = {_Q}")
_fp = 1 / np.sqrt(1 + _c10_k)
ax.axvline(1.0, color="black", linestyle="--", linewidth=1.2)
ax.axvline(_fp, color="gray", linestyle=":", linewidth=1.2,
           label=f"f_p = f_r/√(1 + L_m/L_r) = {_c10_fr / np.sqrt(1 + _c10_k) / 1e3:.1f} kHz")
ax.axhline(1.0, color="black", linewidth=0.8, alpha=0.6)
ax.axhline(0.96, color="purple", linestyle="-.", linewidth=1.3,
           label="M = 12/12.5 = 0.96 (12 V target)")
ax.plot(1.0, 1.0, "ko", markersize=8, zorder=5)
ax.annotate(f"f_r = {_c10_fr / 1e3:.0f} kHz: M = 1 at every load\n(400/2 × 1/16 = 12.5 V)",
            xy=(1.0, 1.0), xytext=(1.25, 1.75), fontsize=9,
            arrowprops=dict(arrowstyle="->", color="black"))
ax.text(0.52, 0.12, "Below resonance:\nZCS of secondary rectifiers", fontsize=9, ha="center")
ax.text(1.9, 0.12, "Above resonance:\nprimary ZVS, more circulating current", fontsize=9, ha="center")
ax.set_xscale("log")
ax.set_xticks([0.3, 0.5, 0.7, 1, 1.5, 2, 3])
ax.set_xticklabels(["0.3", "0.5", "0.7", "1", "1.5", "2", "3"])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlim(0.25, 3.0); ax.set_ylim(0, 2.6)
ax.set_xlabel("Normalized switching frequency f_sw / f_r")
ax.set_ylabel("Tank voltage gain M")
_sec = ax.secondary_xaxis("top", functions=(lambda x: x * _c10_fr / 1e3, lambda x: x * 1e3 / _c10_fr))
_sec.set_xticks([75, 100, 150, 225, 300, 450, 600])
_sec.set_xticklabels(["75", "100", "150", "225", "300", "450", "600"])
_sec.xaxis.set_minor_formatter(plt.NullFormatter())
_sec.set_xlabel("Switching frequency (kHz) for L_r = 50 µH, C_r = 10 nF")
ax.set_title("LLC Gain Curves (first-harmonic approximation, L_m/L_r = 5)")
ax.legend(loc="upper right", fontsize=9)
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
save(fig, "ch10_llc_gain.png")

# --- §10.4.2 Space-vector hexagon: SVPWM vs SPWM limit circles (Example 10.4.2) ---
_c10_Vdc = 650.0
_c10_R6 = 2 / 3 * _c10_Vdc                 # active vector length 433.3 V
_c10_rsv = _c10_Vdc / np.sqrt(3)           # 375.3 V (inscribed circle)
_c10_rsp = _c10_Vdc / 2                    # 325.0 V (SPWM, m_a = 1)
fig, ax = plt.subplots(figsize=(8.4, 8))
_ang = np.radians(np.arange(0, 361, 60))
ax.plot(_c10_R6 * np.cos(_ang), _c10_R6 * np.sin(_ang), "k-", linewidth=2)
_names = ["V₁ (100)", "V₂ (110)", "V₃ (010)", "V₄ (011)", "V₅ (001)", "V₆ (101)"]
for _k, _n in enumerate(_names):
    _x, _y = _c10_R6 * np.cos(np.radians(60 * _k)), _c10_R6 * np.sin(np.radians(60 * _k))
    ax.annotate("", xy=(_x, _y), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#555555", linewidth=1.2))
    ax.text(_x * 1.13, _y * 1.13, _n, ha="center", va="center", fontsize=10, fontweight="bold")
for _k in range(6):
    _a0 = np.radians(60 * _k + 30)
    ax.text(0.62 * _c10_R6 * np.cos(_a0), 0.62 * _c10_R6 * np.sin(_a0), ["I", "II", "III", "IV", "V", "VI"][_k],
            ha="center", va="center", fontsize=10, color="#777777")
_th = np.linspace(0, 2 * np.pi, 400)
ax.plot(_c10_rsv * np.cos(_th), _c10_rsv * np.sin(_th), color="#2ca02c", linewidth=2.2,
        label=f"SVPWM limit: V_dc/√3 = {_c10_rsv:.1f} V peak (phase)")
ax.plot(_c10_rsp * np.cos(_th), _c10_rsp * np.sin(_th), color="#d62728", linewidth=2.2, linestyle="--",
        label=f"SPWM limit (m_a = 1): V_dc/2 = {_c10_rsp:.1f} V peak")
ax.annotate("", xy=(_c10_rsv * np.cos(np.radians(30)), _c10_rsv * np.sin(np.radians(30))), xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color="#2ca02c", linewidth=2.2))
ax.text(150, 40, "V_ref", color="#2ca02c", fontsize=11, fontweight="bold")
ax.plot(0, 0, "ko", markersize=6)
ax.text(12, -30, "V₀ (000), V₇ (111)", fontsize=9)
ax.text(0, -545, f"Active vectors: (2/3)·V_dc = {_c10_R6:.1f} V;  ratio {_c10_rsv:.1f}/{_c10_rsp:.1f} = "
        f"{_c10_rsv / _c10_rsp:.3f} (15.5% more bus utilization)\n"
        f"Line-to-line rms (× √3/√2 = 1.225, as in the example): SVPWM {round(_c10_rsv, 1) * 1.225:.1f} V "
        f"vs SPWM {_c10_rsp * 1.225:.1f} V", ha="center", fontsize=9.5)
ax.set_aspect("equal"); ax.set_xlim(-560, 560); ax.set_ylim(-590, 520)
ax.set_xlabel("α axis (V)"); ax.set_ylabel("β axis (V)")
ax.set_title("Space-Vector Hexagon, V_dc = 650 V (Example 10.4.2)")
ax.legend(loc="upper right", fontsize=8.5)
ax.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch10_svpwm_hexagon.png")

# --- §10.5.1 AC voltage controller output at α = 60° and 90° (Example 10.5.1) ---
_c10_Vin, _c10_R, _c10_fl = 240.0, 10.0, 50.0
_wt = np.linspace(0, 2 * np.pi, 4000)
_vs = _c10_Vin * np.sqrt(2) * np.sin(_wt)
fig, axs = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
for _a, _al in zip(axs, [60, 90]):
    _alr = np.radians(_al)
    _on = (np.mod(_wt, np.pi) >= _alr)
    _vo = np.where(_on, _vs, 0.0)
    _Vo = _c10_Vin * np.sqrt((np.pi - _alr + np.sin(2 * _alr) / 2) / np.pi)
    _P = _Vo**2 / _c10_R
    _a.plot(np.degrees(_wt), _vs, color="gray", linestyle="--", linewidth=1.2, label="Source v_s (240 V rms)")
    _a.fill_between(np.degrees(_wt), 0, _vo, color="#1f77b4", alpha=0.3)
    _a.plot(np.degrees(_wt), _vo, color="#1f77b4", linewidth=2,
            label=f"Load v_o: {_Vo:.1f} V rms, P = {_P:,.0f} W")
    for _fire in (_al, 180 + _al):
        _a.axvline(_fire, color="red", linestyle=":", linewidth=1.2)
    _a.text(_al + 3, 300, f"α = {_al}°", color="red", fontsize=10)
    _a.text(180 + _al + 3, -330, f"180° + α", color="red", fontsize=9)
    _a.set_ylabel("Voltage (V)"); _a.set_ylim(-380, 380)
    _a.set_title(f"α = {_al}°  ({_P / (_c10_Vin**2 / _c10_R) * 100:.1f}% of the 5,760 W full power)")
    _a.legend(loc="upper right", fontsize=9); _a.grid(True, alpha=0.3)
axs[1].set_xlabel("ωt (degrees)"); axs[1].set_xticks(range(0, 361, 30)); axs[1].set_xlim(0, 360)
fig.suptitle("Phase-Controlled AC Voltage Controller, 10 Ω Resistive Load, 240 V 50 Hz (Example 10.5.1)",
             fontsize=11)
fig.tight_layout()
save(fig, "ch10_ac_controller.png")

# --- §10.6.2 Thermal-resistance ladder, junction to ambient (Example 10.6.2) ---
_c10_P, _c10_TA = 200.0, 40.0
_c10_Rs = [("R_θJC", 0.15), ("R_θCS", 0.05), ("R_θSA", 0.25)]
_c10_T = [_c10_TA + _c10_P * sum(r for _, r in _c10_Rs[k:]) for k in range(3)] + [_c10_TA]
fig, ax = plt.subplots(figsize=(12, 4.6))
_c1_blank(ax)
_xs = [1.6, 4.4, 7.2, 10.0]
_y = 2.0
_nodes = ["T_J (junction)", "T_C (case)", "T_S (heat sink)", "T_A (ambient)"]
for _k, (_n, _r) in enumerate(_c10_Rs):
    _c1_resistor(ax, _xs[_k], _xs[_k + 1], _y, n=6, h=0.16)
    ax.text((_xs[_k] + _xs[_k + 1]) / 2, _y + 0.42, f"{_n} = {_r:.2f} °C/W",
            ha="center", fontsize=10, fontweight="bold")
    ax.text((_xs[_k] + _xs[_k + 1]) / 2, _y - 0.5, f"ΔT = 200 × {_r:.2f} = {_c10_P * _r:.0f} °C",
            ha="center", fontsize=9.5, color="#B03030")
for _x, _n, _T in zip(_xs, _nodes, _c10_T):
    _c1_dot(ax, _x, _y)
    ax.text(_x, _y + 1.05, _n, ha="center", fontsize=10)
    ax.text(_x, _y + 0.75, f"{_T:.0f} °C", ha="center", fontsize=11, fontweight="bold", color="#2266CC")
# heat-flow source at the junction (current-source analog) and ambient reference
_c1_wire(ax, [(_xs[0], _y), (_xs[0], 0.95)])
ax.add_patch(_c1p.Circle((_xs[0], 0.62), 0.33, facecolor="white", edgecolor="black", linewidth=1.6, zorder=3))
_c1_arrow(ax, (_xs[0], 0.40), (_xs[0], 0.86), ms=10)
ax.text(_xs[0] - 0.45, 0.62, "P_loss =\n200 W", ha="right", va="center", fontsize=10)
_c1_wire(ax, [(_xs[0], 0.29), (_xs[0], 0.05)])
_c1_wire(ax, [(_xs[3], _y), (_xs[3], 0.05)])
_c1_wire(ax, [(_xs[0], 0.05), (_xs[3], 0.05)], ls="--")
ax.text(_xs[3] + 0.15, 0.95, "ambient\nreference\n40 °C", fontsize=9, va="center")
ax.text(5.8, -0.55, "T_J = T_A + P·(R_θJC + R_θCS + R_θSA) = 40 + 200 × 0.45 = 130 °C  "
        "< T_J(max) = 150 °C  (20 °C margin)", ha="center", fontsize=10.5)
ax.set_xlim(0, 11.6); ax.set_ylim(-0.9, 3.4)
ax.set_title("Thermal-Resistance Ladder (electrical analog: heat flow ↔ current, temperature ↔ voltage), "
             "Example 10.6.2", fontsize=11)
fig.tight_layout()
save(fig, "ch10_thermal_ladder.png")

# --- §10.9.1 BESS architecture block diagram (Example 10.9.1) ---
fig, ax = plt.subplots(figsize=(14, 6.4))
_c1_blank(ax)
_yb = 3.0
_blocks = [
    (1.0, "LFP cell\n3.2 V, 280 Ah\n0.896 kWh"),
    (3.25, "Module\n16 cells in series\n51.2 V"),
    (5.5, "Rack\n10 modules in series\n512 V, 143.36 kWh\n(rack BMS)"),
    (7.75, "DC bus\n≈140 racks\nin parallel\n(≈20 MWh)"),
    (10.0, "PCS\n5 MW bidirectional\nDC-AC inverter"),
    (12.25, "Step-up\ntransformer"),
]
for _x, _t in _blocks:
    _c1_box(ax, _x, _yb, 1.68, 1.35, _t, fs=9)
for (_x0, _), (_x1, _) in zip(_blocks[:-1], _blocks[1:]):
    _c1_arrow(ax, (_x0 + 0.86, _yb), (_x1 - 0.86, _yb))
_c1_box(ax, 13.7, _yb, 0.9, 0.9, "Grid", fc="#E8F5E8", ec="#2E8B2E", fs=10, weight="bold")
_c1_arrow(ax, (13.11, _yb), (13.24, _yb))
for _x, _t in [(2.125, "×16\nseries"), (4.375, "×10\nseries"), (6.625, "≈140\nparallel")]:
    ax.text(_x, _yb + 0.72, _t.replace("\n", " "), ha="center", va="bottom", fontsize=8.5, color="#B03030", fontweight="bold")
ax.add_patch(_c1p.FancyBboxPatch((4.5, 1.85), 8.6, 2.35, boxstyle="round,pad=0.05", facecolor="none",
                                 edgecolor="#888888", linestyle="--", linewidth=1.3))
ax.text(8.8, 4.35, "One of 10 identical 5 MW / 20 MWh blocks (1,396 racks total)", ha="center",
        fontsize=9.5, color="#555555")
# supervisory systems
_c1_box(ax, 7.75, 5.55, 4.6, 0.8, "EMS / site controller  (dispatch; SCADA or IEEE 2030.5 to grid operator)",
        fc="#FFF4DD", ec="#CC8800", fs=9)
for _x in (5.5, 10.0):
    _c1_arrow(ax, (_x, 5.15), (_x, _yb + 0.72), color="#CC8800", lw=1.3, style="<|-|>")
_c1_box(ax, 3.6, 0.75, 2.6, 0.75, "HVAC (thermal control)", fc="#F3F3F3", ec="#777777", fs=9)
_c1_box(ax, 7.0, 0.75, 3.4, 0.75, "Fire detection and suppression\n(clean agent or aerosol)",
        fc="#F3F3F3", ec="#777777", fs=9)
ax.text(10.9, 0.75, "Container auxiliaries", fontsize=9, color="#555555", va="center")
ax.text(7.0, -0.35, "Totals for 50 MW / 200 MWh (4 h): 1,396 racks × 160 cells = 223,360 cells;  "
        "10 PCS × 5 MW = 50 MW", ha="center", fontsize=10.5, fontweight="bold")
ax.set_xlim(-0.2, 14.4); ax.set_ylim(-0.7, 6.2)
ax.set_title("Utility-Scale BESS Architecture: Cell → Module → Rack → PCS → Grid (Example 10.9.1)")
fig.tight_layout()
save(fig, "ch10_bess_architecture.png")


# --- PV module model used by §10.12.2 and §10.12.5 ---------------------------
def _c10_pv_fit(Isc, Voc, Vmp, Imp):
    """Single-diode module with series R, fitted so V_oc, I_sc and the MPP match.

    V(I) = a·ln((Isc − I)/I0 + 1) − I·Rs with I0 = Isc/(e^(Voc/a) − 1). The MPP
    conditions V(Imp) = Vmp and d(VI)/dI = 0 reduce to one equation in a."""
    def _g(a):
        I0 = Isc / np.expm1(Voc / a)
        return a * np.log((Isc - Imp) / I0 + 1) + Imp * a / (Isc - Imp + I0) - 2 * Vmp
    lo, hi = 0.2, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.sign(_g(mid)) == np.sign(_g(lo)):
            lo = mid
        else:
            hi = mid
    a = 0.5 * (lo + hi)
    I0 = Isc / np.expm1(Voc / a)
    Rs = Vmp / Imp - a / (Isc - Imp + I0)
    return a, I0, Rs


def _c10_pv_v(I, Iph, a, I0, Rs):
    """Module voltage at current I (NaN beyond the module's photocurrent)."""
    I = np.asarray(I, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(I < Iph, a * np.log((Iph - I) / I0 + 1) - I * Rs, np.nan)


# --- §10.12.2 P&O trajectory on the P-V curve (Example 10.12.2) ---
_pa, _pI0, _pRs = _c10_pv_fit(9.0, 45.0, 36.0, 8.5)
_Ig = np.linspace(0, 9.0 - 1e-9, 6000)
_Vg = _c10_pv_v(_Ig, 9.0, _pa, _pI0, _pRs)
_Pg = _Vg * _Ig


def _c10_P_at(V):
    return float(np.interp(V, _Vg[::-1], _Pg[::-1]))


_v, _dv = 34.0, 0.5
_traj = [(_v, _c10_P_at(_v))]
_dir = +1
for _ in range(10):
    _vn = _v + _dir * _dv
    _pn = _c10_P_at(_vn)
    if _pn < _traj[-1][1]:
        _dir = -_dir
    _v = _vn
    _traj.append((_v, _pn))
fig, (ax, axz) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.15, 1]})
for _a in (ax, axz):
    _a.plot(_Vg, _Pg, "b-", linewidth=2, label="Module P-V curve")
    _a.plot(36.0, 306.0, "g*", markersize=15, zorder=6, label="MPP: 36 V × 8.5 A = 306 W")
    _a.grid(True, alpha=0.3); _a.set_xlabel("Module voltage V (V)"); _a.set_ylabel("Power P (W)")
ax.set_xlim(0, 47); ax.set_ylim(0, 340)
ax.add_patch(_c1p.Rectangle((32.8, 280), 5.4, 32, fill=False, edgecolor="gray", linestyle="--"))
ax.text(1, 320, "V_oc = 45 V, I_sc = 9.0 A", fontsize=10)
ax.set_title("P&O on the Module P-V Curve (Example 10.12.2)")
ax.legend(loc="lower left", fontsize=9)
_tv = np.array([p[0] for p in _traj]); _tp = np.array([p[1] for p in _traj])
axz.plot(_tv, _tp, "o", color="#d62728", markersize=7, zorder=5, label="P&O operating points (ΔV = 0.5 V)")
for _k in range(len(_traj) - 1):
    _y_off = 0.6 * (_k % 2) - 0.3 if _k >= 4 else 0.0
    axz.annotate("", xy=(_tv[_k + 1], _tp[_k + 1] + _y_off), xytext=(_tv[_k], _tp[_k] + _y_off),
                 arrowprops=dict(arrowstyle="->", color="#d62728", linewidth=1.2,
                                 connectionstyle="arc3,rad=0.25"))
_p0, _p1 = _c10_P_at(34.0), _c10_P_at(34.5)
axz.annotate(f"Start: P(34.0 V) = {_p0:.1f} W\nStep to 34.5 V: P = {_p1:.1f} W\n"
             f"ΔP = {_p1 - _p0:+.1f} W > 0 with ΔV > 0:\nkeep increasing V", xy=(34.25, _c10_P_at(34.25)),
             xytext=(32.95, 311.6), va="top", fontsize=9, arrowprops=dict(arrowstyle="->", color="black"))
axz.annotate("Past the MPP ΔP < 0:\nreverse; steady state\noscillates ±ΔV about 36 V",
             xy=(36.5, _c10_P_at(36.5)), xytext=(36.7, 287), fontsize=9,
             arrowprops=dict(arrowstyle="->", color="black"))
axz.set_xlim(32.8, 38.2); axz.set_ylim(280, 312)
axz.set_title("Zoom: hill-climb to the MPP, then ±ΔV oscillation")
axz.legend(loc="lower center", fontsize=9)
fig.tight_layout()
save(fig, "ch10_po_trajectory.png")

# --- §10.12.5 String I-V with one shaded module, with and without bypass diodes ---
_sa, _sI0, _sRs = _c10_pv_fit(9.5, 45.0, 37.0, 9.0)
_c10_Ns, _c10_Ish = 20, 1.0          # modules per string; shaded-module photocurrent (A)
_I = np.unique(np.concatenate([np.linspace(0, 9.4, 6000),
                              9.5 - np.logspace(-13, np.log10(0.1), 3000),
                              1.0 - np.logspace(-13, -1, 2000)]))
_Vh = _c10_pv_v(_I, 9.5, _sa, _sI0, _sRs)                       # healthy module
_Vsh = _c10_pv_v(_I, _c10_Ish, _sa, _sI0, _sRs)                 # shaded module
_V_all = _c10_Ns * _Vh
# With ideal bypass diodes the shaded module drops to ≈ 0 V once I exceeds its photocurrent.
_V_byp = (_c10_Ns - 1) * _Vh + np.where(np.isnan(_Vsh), 0.0, np.maximum(_Vsh, 0.0))
# Without bypass the shaded module goes into steep reverse bias above its photocurrent.
_Rrev = 2000.0
_V_nob = (_c10_Ns - 1) * _Vh + np.where(np.isnan(_Vsh), -(_I - _c10_Ish) * _Rrev, _Vsh)
fig, (ax_i, ax_p) = plt.subplots(1, 2, figsize=(13, 5.6))
for _V, _lab, _c, _ls in [(_V_all, "Unshaded string (20 modules)", "#1f77b4", "-"),
                          (_V_byp, "1 module shaded, with bypass diodes", "#2ca02c", "-"),
                          (_V_nob, "1 module shaded, no bypass diodes", "#d62728", "--")]:
    _m = (~np.isnan(_V)) & (_V >= 0)
    ax_i.plot(_V[_m], _I[_m], color=_c, linestyle=_ls, linewidth=2, label=_lab)
    _Pw = _V[_m] * _I[_m]
    ax_p.plot(_V[_m], _Pw / 1e3, color=_c, linestyle=_ls, linewidth=2, label=_lab)
    _k = np.argmax(_Pw)
    if _lab.endswith("no bypass diodes"):
        ax_p.plot(_V[_m][_k], _Pw[_k] / 1e3, "o", color=_c, markersize=8)
        ax_p.annotate(f"No bypass: P_max = {_Pw[_k]:,.0f} W\n({_V[_m][_k]:.1f} V × {_I[_m][_k]:.4f} A);\n"
                      f"loss = 6,660 − {_Pw[_k]:,.0f} = {6660 - _Pw[_k]:,.0f} W ({(6660 - _Pw[_k]) / 6660 * 100:.1f}%)",
                      xy=(_V[_m][_k], _Pw[_k] / 1e3), xytext=(300, 1.9), fontsize=9, color=_c,
                      arrowprops=dict(arrowstyle="->", color=_c))
        continue
    ax_p.plot(_V[_m][_k], _Pw[_k] / 1e3, "o", color=_c, markersize=8)
    _txy = (770, 7.3) if _lab.startswith("Unshaded") else (380, 5.6)
    ax_p.annotate(f"P_mp = {_Pw[_k]:,.0f} W\n({_V[_m][_k]:.0f} V × {_I[_m][_k]:.1f} A)",
                  xy=(_V[_m][_k], _Pw[_k] / 1e3), xytext=_txy,
                  fontsize=9, color=_c, arrowprops=dict(arrowstyle="->", color=_c))
ax_i.axhline(_c10_Ish, color="gray", linestyle=":", linewidth=1.2)
ax_i.text(250, _c10_Ish + 1.0, "shaded module limits current to ≈ 1.0 A", fontsize=9, color="gray")
ax_i.set_xlim(0, 950); ax_i.set_ylim(0, 10.5)
ax_i.set_xlabel("String voltage (V)"); ax_i.set_ylabel("String current (A)")
ax_i.set_title("String I-V: bypass diodes give a stepped curve")
ax_i.legend(loc="center left", fontsize=9); ax_i.grid(True, alpha=0.3)
ax_p.set_xlim(0, 950); ax_p.set_ylim(0, 8.2)
ax_p.set_xlabel("String voltage (V)"); ax_p.set_ylabel("String power (kW)")
ax_p.set_title("String P-V (dots = maximum power point)")
ax_p.legend(loc="upper left", fontsize=9); ax_p.grid(True, alpha=0.3)
fig.suptitle("20-Module String, One Module Fully Shaded (Example 10.12.5: V_oc = 45 V, I_sc = 9.5 A, "
             "V_mp = 37 V, I_mp = 9.0 A per module)", fontsize=11)
fig.tight_layout()
save(fig, "ch10_string_shading.png")



# ============================================================
# Chapter 12: Electric Motors
# ============================================================
print("Chapter 12: Electric Motors")

# --- 12.3.4 Stepper Motor Torque Curves ---
# Ex 12.3.4: NEMA 23, 1.9 N·m holding, natural resonance ~219 full steps/s,
# pull-out torque 0.8 N·m at 1,000 steps/s.
st_T_hold = 1.9  # N·m holding torque
st_f_res = 219  # low-frequency (natural) resonance, full steps/s
st_T_1k = 0.8  # N·m pull-out torque at 1,000 steps/s (Ex 12.3.4)
st_tau_out = 1000 / np.log(st_T_hold / st_T_1k)  # ≈ 1,156 steps/s
st_tau_in = 500 * st_tau_out / 800  # pull-in decays faster (same ratio as before)
st_steps = np.linspace(0, 2000, 2001)
st_dip = 0.3 * np.exp(-((st_steps - st_f_res) / 30)**2)  # ±30 steps/s (190–250 band)
st_pullout = np.maximum(st_T_hold * np.exp(-st_steps / st_tau_out) - st_dip, 0)
st_pullin = np.maximum(0.7 * st_T_hold * np.exp(-st_steps / st_tau_in) - 0.8 * st_dip, 0)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(st_steps, st_pullout, "b-", linewidth=2, label="Pull-out torque")
ax.plot(st_steps, st_pullin, "r--", linewidth=2, label="Pull-in torque")
ax.fill_between(st_steps, st_pullin, st_pullout, alpha=0.1, color="blue", label="Slew range (run only)")
ax.fill_between(st_steps, 0, st_pullin, alpha=0.1, color="green", label="Start/stop range")
ax.axvline(x=st_f_res, color="orange", linestyle=":", alpha=0.7)
st_i_res = int(np.argmin(np.abs(st_steps - st_f_res)))
ax.annotate(f"Low-frequency resonance\n(≈{st_f_res} steps/s)",
            xy=(st_f_res, st_pullout[st_i_res]), xytext=(st_f_res + 160, 1.62), fontsize=9,
            arrowprops=dict(arrowstyle="->", color="darkorange"), color="darkorange")
st_i_1k = int(np.argmin(np.abs(st_steps - 1000)))
ax.plot(1000, st_pullout[st_i_1k], "go", markersize=8, zorder=5)
ax.annotate(f"1,000 steps/s\nPull-out ≈ {st_pullout[st_i_1k]:.2f} N·m",
            xy=(1000, st_pullout[st_i_1k]), xytext=(1120, st_pullout[st_i_1k] + 0.35), fontsize=9,
            arrowprops=dict(arrowstyle="->", color="green"), color="green")
ax.set_xlabel("Step Rate (full steps/s)"); ax.set_ylabel("Torque (N·m)")
ax.set_title("Stepper Motor Torque vs Speed (NEMA 23, 1.9 N·m holding)")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3); ax.set_xlim(0, 2000); ax.set_ylim(0, 2.2)
fig.tight_layout()
save(fig, "ch12_stepper_torque.png")

# --- 12.4.5 FOC Vector Diagram ---
# Ex 12.4.5: 4-pole PMSM, Id = 0, 1,500 RPM, lambda_m = 0.50 Wb
# (consistent with Kt = (3/2)(P/2)lambda_m = 1.5 N·m/A).
foc_Id = 0.0; foc_Iq = 8.0  # A
foc_Rs = 0.5; foc_Ld = 8e-3; foc_Lq = 12e-3  # Ω, H, H
foc_lam = 0.50  # Wb
foc_we = 2 * 1500 * 2 * np.pi / 60  # electrical rad/s (P/2 = 2), 314.2
foc_Vd = foc_Rs * foc_Id - foc_we * foc_Lq * foc_Iq  # −30.2 V
foc_Vq = foc_Rs * foc_Iq + foc_we * foc_Ld * foc_Id + foc_we * foc_lam  # 161.1 V
foc_Vs = np.hypot(foc_Vd, foc_Vq)  # 163.9 V
foc_Is = np.hypot(foc_Id, foc_Iq)  # 8.0 A
foc_emf = foc_we * foc_lam  # 157.1 V
foc_kI = 10.0  # current drawn at 10 V per A
foc_kL = 150.0  # flux linkage drawn at 150 V per Wb
foc_off = 7.0  # Is drawn beside the q-axis so it is not hidden by the back-EMF arrow
m = "\u2212"  # true minus sign for labels

fig, ax = plt.subplots(figsize=(8, 8.6))
ax.axhline(y=0, color="gray", linewidth=0.6); ax.axvline(x=0, color="gray", linewidth=0.6)
ax.annotate("", xy=(foc_Vd, foc_Vq), xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color="red", lw=2.5))
ax.text(foc_Vd - 28, foc_Vq + 8,
        f"Vs = {foc_Vs:.1f} V\n(Vd = {foc_Vd:.1f} V, Vq = {foc_Vq:.1f} V)".replace("-", m),
        fontsize=11, color="red")
ax.annotate("", xy=(0, foc_emf), xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color="green", lw=2, linestyle="--"))
ax.text(foc_off + 4, foc_emf - 14, f"Back-EMF ωeλm = {foc_emf:.1f} V", fontsize=10, color="green")
ax.annotate("", xy=(foc_off + foc_Id * foc_kI, foc_Iq * foc_kI), xytext=(foc_off, 0),
            arrowprops=dict(arrowstyle="-|>", color="blue", lw=2.5))
ax.text(foc_off + 4, foc_Iq * foc_kI - 12, f"Is = Iq = {foc_Is:.1f} A\n(Id = 0)",
        fontsize=11, color="blue")
ax.annotate("", xy=(foc_lam * foc_kL, 0), xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color="purple", lw=2, linestyle="--"))
ax.text(foc_lam * foc_kL - 26, 6, f"λm = {foc_lam:.2f} Wb", fontsize=10, color="purple")
ax.text(0.98, 0.02, "Voltages to scale in volts; Is drawn at 10 V/A\n(offset beside the q-axis); λm drawn at 150 V/Wb",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color="dimgray",
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="lightgray"))
ax.set_xlim(-70, 110); ax.set_ylim(-30, 195); ax.set_aspect("equal")
ax.set_xlabel("d-axis (V)"); ax.set_ylabel("q-axis (V)")
ax.set_title("FOC Vector Diagram: PMSM with Id = 0 at 1500 RPM"); ax.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch12_foc_vectors.png")

# --- 12.5.6 Motor Insulation Life vs Temperature ---
# Ex 12.5.6: 45°C ambient + 1.21 × 105°C rise + 10°C hot-spot allowance = 182.1°C
ins_T_rated = 155; ins_L_rated = 20000  # Class F: 20,000 h at 155°C
ins_T = np.linspace(130, 200, 200)
ins_L = ins_L_rated * 2**((ins_T_rated - ins_T) / 10)
ins_T_ex = 182.1  # → about 3,057 h
ins_L_ex = ins_L_rated * 2**((ins_T_rated - ins_T_ex) / 10)
ins_red = 100 * (1 - ins_L_ex / ins_L_rated)  # ≈ 85% reduction

fig, ax = plt.subplots(figsize=(10, 5))
ax.semilogy(ins_T, ins_L, "b-", linewidth=2, label="Class F insulation life (halves per 10°C)")
ax.plot(ins_T_rated, ins_L_rated, "go", markersize=10, zorder=5)
ax.annotate(f"Rated: {ins_T_rated}°C, {ins_L_rated:,} hrs",
            xy=(ins_T_rated, ins_L_rated), xytext=(ins_T_rated - 19, ins_L_rated * 0.3),
            fontsize=10, arrowprops=dict(arrowstyle="->", color="green"), color="green")
ax.plot(ins_T_ex, ins_L_ex, "ro", markersize=10, zorder=5)
ax.annotate(f"Example 12.5.6: {ins_T_ex}°C\n{ins_L_ex:,.0f} hrs ({ins_red:.0f}% reduction)",
            xy=(ins_T_ex, ins_L_ex), xytext=(ins_T_ex - 24, ins_L_ex * 0.33),
            fontsize=10, arrowprops=dict(arrowstyle="->", color="red"), color="red")
for temp, cls in [(130, "Class B"), (155, "Class F"), (180, "Class H")]:
    ax.axvline(x=temp, color="gray", linestyle=":", alpha=0.5)
    ax.text(temp + 1.0, 800, cls, fontsize=8, color="gray", rotation=90)
ax.set_xlabel("Hot-Spot Temperature (°C)"); ax.set_ylabel("Insulation Life (hours)")
ax.set_title("Motor Insulation Life vs Temperature (Arrhenius / 10°C Rule)")
ax.legend(); ax.grid(True, alpha=0.3, which="both"); ax.set_xlim(130, 200)
fig.tight_layout()
save(fig, "ch12_insulation_life.png")


# ============================================================
# Chapter 13: Op-Amps
# ============================================================
print("Chapter 13: Op-Amps")
# Every number below comes from scripts/ch13_params.py, the same module the
# Chapter 13 notebook and tests/check_ch13_figure_params.py use, so a figure
# cannot drift from its worked example without the parity test failing.
import sys as _c13sys
_c13sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ch13_params as P13


def _um(s):
    """Typeset minus signs: replace ASCII '-' in a formatted number string."""
    return s.replace("-", "\u2212")


def _num(x, fmt):
    return _um(format(x, fmt))


# --- 13.1.2 Open-loop vs closed-loop gain (GBW) ---
_p = P13.GBW_BODE; _d = P13.gbw_bode()
f_g = np.logspace(0, 7.3, 2000)
A_ol = _p["A_OL"] / (1 + 1j * f_g / _d["fp"])
fig, ax = plt.subplots(figsize=(10, 5.5))
ax.semilogx(f_g, 20 * np.log10(np.abs(A_ol)), "k-", linewidth=2,
            label=r"Open loop $A_{\mathrm{OL}}$ ($f_p$ = %g Hz)" % _d["fp"])
for g, f3, c in zip(_p["gains"], _d["f3dB"], ("b", "r")):
    A_cl = A_ol / (1 + A_ol / g)
    ax.semilogx(f_g, 20 * np.log10(np.abs(A_cl)), c + "-", linewidth=2,
                label=r"$A_{\mathrm{CL}}$ = %d (%d dB), $f_{\mathrm{3dB}}$ = %s kHz"
                % (g, round(20 * np.log10(g)), f"{f3/1e3:,.0f}"))
    ax.plot(f3, 20 * np.log10(g) - 3, c + "o", markersize=7, zorder=5)
    ax.annotate(f"{f3/1e3:,.0f} kHz", xy=(f3, 20 * np.log10(g) - 3),
                xytext=(-12, -22), textcoords="offset points", ha="right",
                fontsize=10, color=c, arrowprops=dict(arrowstyle="->", color=c))
ax.plot(_p["GBW"], 0, "ko", markersize=7, zorder=5)
ax.annotate(f"GBW = {_p['GBW']/1e6:g} MHz (unity gain)", xy=(_p["GBW"], 0),
            xytext=(-20, -26), textcoords="offset points", ha="right", fontsize=10,
            arrowprops=dict(arrowstyle="->", color="k"))
ax.annotate(f"{_d['A_OL_dB']:.0f} dB", xy=(2, _d["A_OL_dB"]), xytext=(0, 6),
            textcoords="offset points", fontsize=10)
ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Gain (dB)")
ax.set_title("Gain–Bandwidth Trade-off (Example 13.1.2: $A_{\\mathrm{OL}}$ = 200,000, GBW = 5 MHz)")
ax.set_ylim(-30, 120); ax.set_xlim(1, 2e7)
ax.legend(loc="lower left", fontsize=10); ax.grid(True, alpha=0.3, which="both")
fig.tight_layout()
save(fig, "ch13_gbw_bode.png")

# --- 13.2.3 Integrator ---
_p = P13.INTEGRATOR; _d = P13.integrator()
t_int = np.linspace(0, 8e-3, 1000)
Vout_int = np.minimum(_d["rate"] * t_int, _p["Vrail"])
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
ax1.plot(t_int*1e3, np.full_like(t_int, _p["Vin"]), "b-", linewidth=2)
ax1.set_ylabel(r"$V_{\mathrm{in}}$ (V)"); ax1.set_title(f"Integrator: Input Step ({_num(_p['Vin'], '.1f')} V)")
ax1.set_ylim(-3, 1); ax1.grid(True, alpha=0.3)
ax2.plot(t_int*1e3, Vout_int, "r-", linewidth=2, label=r"$V_{\mathrm{out}}(t)$")
ax2.axhline(y=_p["Vrail"], color="gray", linestyle="--", alpha=0.5, label=r"$V_{\mathrm{out}}$ = %g V rail" % _p["Vrail"])
tr = _d["t_rail"] * 1e3
ax2.plot(tr, _p["Vrail"], "go", markersize=10, zorder=5)
ax2.annotate(r"$t$ = %g ms, $V_{\mathrm{out}}$ = %g V" % (tr, _p["Vrail"]), xy=(tr, _p["Vrail"]),
             xytext=(tr + 0.3, _p["Vrail"] - 3), fontsize=10,
             arrowprops=dict(arrowstyle="->", color="green"), color="green")
ax2.set_xlabel("Time (ms)"); ax2.set_ylabel(r"$V_{\mathrm{out}}$ (V)")
ax2.set_title(f"Integrator Output Ramp (R = {_p['R']/1e3:g} kΩ, C = {_p['C']*1e9:g} nF, {_d['rate']/1e3:g} V/ms)")
ax2.legend(loc="lower right"); ax2.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch13_integrator.png")

# --- 13.2.4 Differentiator ---
_p = P13.DIFFERENTIATOR; _d = P13.differentiator()
per = _p["period"]; Vpp = _p["Vpp"]
t_d = np.linspace(0, 3 * per, 6001)
v_tri = (2*Vpp/per)*(per/2-np.abs(t_d % per-per/2))-Vpp/2
dv = np.gradient(v_tri, t_d); v_out_d = -_p["Rf"]*_p["C"]*dv
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax1.plot(t_d*1e3, v_tri, "b-", linewidth=2, label=r"$V_{\mathrm{in}}$ (triangular)")
ax1.set_ylabel(r"$V_{\mathrm{in}}$ (V)"); ax1.set_ylim(-3, 3)
ax1.set_title(f"Differentiator Input: {_d['f']:g} Hz Triangular Wave, {Vpp:g} V" + r"$_{\mathrm{pp}}$")
ax1.legend(loc="upper right"); ax1.grid(True, alpha=0.3)
lev = _d["Vout"]
ax2.plot(t_d*1e3, v_out_d, "r-", linewidth=2, label=r"$V_{\mathrm{out}} = -R_{\mathrm{f}}C\,dV_{\mathrm{in}}/dt$")
ax2.axhline(y=lev, color="gray", linestyle=":", alpha=0.6, label=f"±{lev:.1f} V")
ax2.axhline(y=-lev, color="gray", linestyle=":", alpha=0.6)
ax2.set_xlabel("Time (ms)"); ax2.set_ylabel(r"$V_{\mathrm{out}}$ (V)"); ax2.set_ylim(-6.5, 6.5)
ax2.set_title(r"Differentiator Output: Square Wave ($R_{\mathrm{f}}C$ = %g ms)" % (_p['Rf']*_p['C']*1e3))
ax2.legend(loc="upper right", ncol=2); ax2.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch13_differentiator.png")

# --- 13.2.5 Log Amplifier Transfer Curve ---
_p = P13.LOG_AMP; _d = P13.log_amp()
kT_q = _p["kT_q"]; I_S_log = _p["IS"]; R_in_log = _p["Rin"]
V_in_log = np.logspace(-2, 1, 500)
V_out_log = -kT_q * np.log(V_in_log / R_in_log / I_S_log)
fig, ax = plt.subplots(figsize=(10, 5.5))
ax.semilogx(V_in_log, V_out_log * 1000, "b-", linewidth=2,
            label=r"$V_{\mathrm{out}} = -(kT/q)\,\ln(V_{\mathrm{in}}/(I_S R_{\mathrm{in}}))$")
for i, (v, vo) in enumerate(zip(_p["Vin"], _d["Vout"])):
    ax.plot(v, vo * 1000, "ro", markersize=8, zorder=5)
    last = i == len(_p["Vin"]) - 1
    ax.annotate(f"{_num(vo*1000, '.0f')} mV", xy=(v, vo*1000),
                xytext=((-12, -4) if last else (10, 6)), textcoords="offset points",
                ha=("right" if last else "left"), va=("top" if last else "bottom"),
                fontsize=10, color="red")
ax.text(0.012, -640, f"{_num(_d['per_decade']*1000, '.1f')} mV/decade\n(kT/q = {kT_q*1e3:.2f} mV at 25 °C)",
        fontsize=11, color="green", va="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.9))
ax.set_xlabel(r"$V_{\mathrm{in}}$ (V)"); ax.set_ylabel(r"$V_{\mathrm{out}}$ (mV)")
ax.set_ylim(-680, -440)
ax.set_title(r"Log Amplifier Transfer Curve ($I_S$ = 10$^{-14}$ A, $R_{\mathrm{in}}$ = 10 kΩ, T = 25 °C)")
ax.legend(loc="upper right"); ax.grid(True, alpha=0.3, which="both")
fig.tight_layout()
save(fig, "ch13_log_amp.png")

# --- 13.3.3 TIA stability (noise gain vs open-loop gain) ---
_p = P13.TIA; _d = P13.tia()
pm_on = P13.tia_phase_margin(True); pm_off = P13.tia_phase_margin(False)
f_t = np.logspace(3, 8, 3000); s_t = 2j * np.pi * f_t
A_t = _p["A_OL0"] / (1 + s_t / (2 * np.pi * _p["GBW"] / _p["A_OL0"]))
Rf, Cin, Cf = _p["Rf"], _p["Cin"], _p["Cf"]
ng_off = 1 + s_t * Rf * Cin
ng_on = (1 + s_t * Rf * (Cin + Cf)) / (1 + s_t * Rf * Cf)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
ax1.loglog(f_t, np.abs(A_t), "k-", linewidth=2, label=r"$|A_{\mathrm{OL}}|$ (GBW = 10 MHz)")
ax1.loglog(f_t, np.abs(ng_off), "r--", linewidth=2, label=r"Noise gain, no $C_{\mathrm{f}}$")
ax1.loglog(f_t, np.abs(ng_on), "b-", linewidth=2, label=r"Noise gain, $C_{\mathrm{f}}$ = 2 pF")
ax1.plot(pm_off["fc"], np.abs(1 + 2j*np.pi*pm_off["fc"]*Rf*Cin), "ro", zorder=5)
ax1.plot(pm_on["fc"], abs(_p["GBW"] / pm_on["fc"]), "bo", zorder=5)
ax1.annotate(f"meets near {_d['fp']/1e3:.0f} kHz,\n40 dB/decade closure\nPM ≈ {pm_off['pm']:.0f}°",
             xy=(pm_off["fc"], np.abs(1 + 2j*np.pi*pm_off["fc"]*Rf*Cin)), xytext=(1.5e6, 3e3),
             fontsize=10, color="red", arrowprops=dict(arrowstyle="->", color="red"))
ax1.annotate(f"flat at 1 + " + r"$C_{\mathrm{in}}/C_{\mathrm{f}}$" + f" = {_d['hf_noise_gain']:.1f}\nPM ≈ {pm_on['pm']:.0f}°",
             xy=(pm_on["fc"], _p["GBW"] / pm_on["fc"]), xytext=(1.2e7, 3.0),
             fontsize=10, color="blue", arrowprops=dict(arrowstyle="->", color="blue"))
ax1.axvline(_d["fz_noCf"], color="gray", linestyle=":", alpha=0.6)
ax1.text(_d["fz_noCf"] * 0.9, 300, f"zero {_d['fz_noCf']/1e3:.1f} kHz", rotation=90, ha="right", fontsize=9, color="gray")
ax1.axvline(_d["f3dB"], color="gray", linestyle=":", alpha=0.6)
ax1.text(_d["f3dB"] * 0.9, 300, r"$1/(2\pi R_{\mathrm{f}}C_{\mathrm{f}})$ = %d kHz" % round(_d["f3dB"]/1e3),
         rotation=90, ha="right", fontsize=9, color="gray")
ax1.set_xlabel("Frequency (Hz)"); ax1.set_ylabel("Gain (V/V)")
ax1.set_title("Loop Gain Picture: Open-Loop Gain vs Noise Gain")
ax1.set_ylim(0.5, 2e5); ax1.legend(loc="center left", bbox_to_anchor=(0.0, 0.40), fontsize=9); ax1.grid(True, alpha=0.3, which="both")
for ng, c, lab in ((ng_off, "r--", r"no $C_{\mathrm{f}}$"), (ng_on, "b-", r"$C_{\mathrm{f}}$ = 2 pF")):
    zf = Rf / (1 + s_t * Rf * (Cf if ng is ng_on else 0.0))
    Z = zf / (1 + ng / A_t)
    ax2.semilogx(f_t, 20 * np.log10(np.abs(Z) / Rf), c, linewidth=2, label=lab)
ax2.axhline(-3, color="gray", linestyle=":", alpha=0.6, label="−3 dB")
ax2.axvline(_d["f3dB"], color="green", linestyle=":", alpha=0.7)
ax2.text(_d["f3dB"] * 1.1, -32, f"{_d['f3dB']/1e3:.0f} kHz", color="green", fontsize=10)
ax2.set_xlabel("Frequency (Hz)"); ax2.set_ylabel(r"$|V_{\mathrm{out}}/I_{\mathrm{in}}|$ relative to $R_{\mathrm{f}}$ = 100 kΩ (dB)")
ax2.set_title("Closed-Loop Transimpedance Response")
ax2.set_ylim(-40, 30); ax2.legend(loc="lower left", fontsize=10); ax2.grid(True, alpha=0.3, which="both")
fig.suptitle(r"TIA Compensation (Example 13.3.3: $C_{\mathrm{in}}$ = 25 pF, $R_{\mathrm{f}}$ = 100 kΩ, GBW = 10 MHz)", fontsize=13)
fig.tight_layout()
save(fig, "ch13_tia_stability.png")

# --- 13.5.2 Sallen-Key ---
_p = P13.SALLEN_KEY; _d = P13.sallen_key()
fc_sk = _p["fc"]; Q_sk = _d["Q"]; f_sk = np.logspace(1, 5, 1000)
s_n = 1j*f_sk/fc_sk; H_sk = 1/(1+s_n/Q_sk+s_n**2)
H_mag_sk = 20*np.log10(np.abs(H_sk)); H_ph_sk = np.degrees(np.angle(H_sk))
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
ax1.semilogx(f_sk, H_mag_sk, "b-", linewidth=2)
ax1.axhline(y=-3, color="red", linestyle="--", alpha=0.6, label="−3 dB")
ax1.axvline(x=fc_sk, color="red", linestyle=":", alpha=0.6, label=r"$f_c$ = %s Hz" % f"{fc_sk:,.0f}")
f_sl = np.array([5000, 50000]); sl = -40*np.log10(f_sl/fc_sk)-3
ax1.plot(f_sl, sl, "g--", linewidth=1.5, alpha=0.7, label="−40 dB/decade")
ax1.set_ylabel("Magnitude (dB)"); ax1.set_title(r"Sallen-Key 2nd-Order Butterworth ($f_c$ = 1 kHz, Q = 0.707)")
ax1.set_ylim(-80, 5); ax1.legend(loc="lower left"); ax1.grid(True, alpha=0.3, which="both")
ax2.semilogx(f_sk, H_ph_sk, "r-", linewidth=2)
ax2.axhline(y=-90, color="gray", linestyle=":", alpha=0.5); ax2.axvline(x=fc_sk, color="red", linestyle=":", alpha=0.6)
ax2.set_xlabel("Frequency (Hz)"); ax2.set_ylabel("Phase (°)"); ax2.set_ylim(-180, 0)
ax2.grid(True, alpha=0.3, which="both")
fig.tight_layout()
save(fig, "ch13_sallen_key.png")

# --- 13.5.4 MFB Bandpass Filter (Example 13.5.4 parts) ---
_p = P13.MFB; _d = P13.mfb()
f0_mfb = _p["f0"]
f_mfb = np.logspace(np.log10(200), np.log10(20000), 2000)
H_mfb = np.array([P13.mfb_response(_d["R1"], _d["R2"], _d["R3"], _p["C"], f) for f in f_mfb])
H_dB_mfb = 20 * np.log10(np.abs(H_mfb))
pk = _d["peak_dB"]; lvl = pk - 3
fig, ax = plt.subplots(figsize=(10, 5.5))
ax.semilogx(f_mfb, H_dB_mfb, "b-", linewidth=2, label=f"MFB bandpass (Q = {_p['Q']:g})")
ax.plot(f0_mfb, pk, "ro", markersize=8, zorder=5)
ax.annotate(f"f₀ = {f0_mfb/1e3:g} kHz, |A₀| = {_p['A0']:g} ({pk:.0f} dB)", xy=(f0_mfb, pk),
            xytext=(f0_mfb * 1.35, pk + 2.2), fontsize=10, color="red",
            arrowprops=dict(arrowstyle="->", color="red"))
ax.axhline(y=lvl, color="green", linestyle=":", alpha=0.7, label=f"−3 dB level ({lvl:.0f} dB)")
for fx in (_d["fL"], _d["fH"]):
    ax.axvline(x=fx, color="green", linestyle=":", alpha=0.5)
ax.annotate("", xy=(_d["fH"], lvl), xytext=(_d["fL"], lvl),
            arrowprops=dict(arrowstyle="<->", color="green", lw=1.5))
ax.text(_d["fL"] * 0.95, lvl + 0.6, f"BW = {_d['BW']:.0f} Hz\n{_d['fL']:,.0f}–{_d['fH']:,.0f} Hz",
        ha="right", va="bottom", fontsize=10, color="green")
ax.text(230, 24, f"Q = f₀/BW = {_p['Q']:g}\n" + r"$R_1$ = %.2f kΩ, $R_2$ = %.1f kΩ," % (_d["R1"]/1e3, _d["R2"]/1e3)
        + "\n" + r"$R_3$ = %.0f Ω, $C$ = %g nF" % (_d["R3"], _p["C"]*1e9),
        fontsize=10, va="top", bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.9))
ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Magnitude (dB)")
ax.set_title(f"MFB Bandpass Filter (f₀ = {f0_mfb/1e3:g} kHz, Q = {_p['Q']:g}, |A₀| = {_p['A0']:g})")
ax.set_ylim(-18, 27); ax.legend(loc="center right"); ax.grid(True, alpha=0.3, which="both")
fig.tight_layout()
save(fig, "ch13_mfb_bandpass.png")

# --- 13.5.5 Active Twin-T Notch Filter ---
_p = P13.NOTCH; _d = P13.notch()
f0_notch = _p["f0"]; Q_notch = _d["Q"]
f_notch = np.linspace(1, 200, 5000)
s_n = 1j * f_notch / f0_notch
H_notch = (s_n**2 + 1) / (s_n**2 + s_n / Q_notch + 1)
H_mag_notch = 20 * np.log10(np.abs(H_notch))
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(f_notch, H_mag_notch, "b-", linewidth=2)
ax.axvline(x=f0_notch, color="red", linestyle="--", alpha=0.6, label=f"f₀ = {f0_notch:g} Hz")
ax.axvspan(f0_notch - _d["BW"]/2, f0_notch + _d["BW"]/2, alpha=0.15, color="orange",
           label=f"BW = {_d['BW']:.1f} Hz (Q = {Q_notch:.2f})")
ax.axhline(y=-3, color="gray", linestyle=":", alpha=0.5, label="−3 dB")
ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Magnitude (dB)")
ax.set_title(f"Active Twin-T Notch Filter (f₀ = {f0_notch:g} Hz, k = {_p['k']:g})")
ax.set_ylim(-50, 5); ax.legend(loc="lower right"); ax.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch13_notch_filter.png")

# --- 13.6.2 Schmitt Trigger (Example 13.6.2: 5 V / 0 V, 3.0 V / 2.0 V) ---
_p = P13.SCHMITT; _d = P13.schmitt()
VTH, VTL, VOH, VOL = _p["VTH"], _p["VTL"], _p["VOH"], _p["VOL"]
t_sm = np.linspace(0, 4e-3, 4000); Vin_sm = 2.5 + 1.5*np.sin(2*np.pi*500*t_sm)
Vout_sm = np.zeros_like(Vin_sm); high = False
for i in range(len(Vin_sm)):
    if not high and Vin_sm[i] >= VTH: high = True
    elif high and Vin_sm[i] <= VTL: high = False
    Vout_sm[i] = VOH if high else VOL
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
ax1.plot([0, VTH], [VOL, VOL], "b-", linewidth=2.5, label=r"Input rising (output low until $V_{\mathrm{TH}}$)")
ax1.plot([VTH, VTH], [VOL, VOH], "b-", linewidth=2.5)
ax1.plot([VTH, 5.0], [VOH, VOH], "k-", linewidth=2.5)
ax1.plot([5.0, VTL], [VOH, VOH], "r-", linewidth=2.5, label=r"Input falling (output high until $V_{\mathrm{TL}}$)")
ax1.plot([VTL, VTL], [VOH, VOL], "r-", linewidth=2.5)
ax1.plot([VTL, 0], [VOL, VOL], "k-", linewidth=2.5)
ax1.annotate("", xy=(VTH, 3.4), xytext=(VTH, 1.6), arrowprops=dict(arrowstyle="-|>", color="blue", lw=2))
ax1.annotate("", xy=(VTL, 1.6), xytext=(VTL, 3.4), arrowprops=dict(arrowstyle="-|>", color="red", lw=2))
ax1.annotate("", xy=(1.6, VOL), xytext=(0.8, VOL), arrowprops=dict(arrowstyle="-|>", color="blue", lw=2))
ax1.annotate("", xy=(3.6, VOH), xytext=(4.4, VOH), arrowprops=dict(arrowstyle="-|>", color="red", lw=2))
ax1.text(VTH + 0.08, 1.0, r"$V_{\mathrm{TH}}$ = %.1f V" % VTH, color="blue", fontsize=10)
ax1.text(VTL - 0.08, 4.0, r"$V_{\mathrm{TL}}$ = %.1f V" % VTL, color="red", fontsize=10, ha="right")
ax1.set_xlabel(r"$V_{\mathrm{in}}$ (V)"); ax1.set_ylabel(r"$V_{\mathrm{out}}$ (V)")
ax1.set_title(f"Hysteresis Loop ({VOH:g} V / {VOL:g} V output, " + r"$V_{\mathrm{H}}$" + f" = {_d['VH']:.1f} V)")
ax1.set_xlim(-0.2, 5.2); ax1.set_ylim(-0.8, 7.2)
ax1.legend(loc="upper left", fontsize=9); ax1.grid(True, alpha=0.3)
ax2.plot(t_sm*1e3, Vin_sm, "b-", linewidth=1.5, label=r"$V_{\mathrm{in}}$")
ax2.plot(t_sm*1e3, Vout_sm, "r-", linewidth=1.8, alpha=0.8, label=r"$V_{\mathrm{out}}$")
ax2.axhline(y=VTH, color="blue", linestyle="--", alpha=0.5, label=r"$V_{\mathrm{TH}}$ = %.1f V" % VTH)
ax2.axhline(y=VTL, color="red", linestyle="--", alpha=0.5, label=r"$V_{\mathrm{TL}}$ = %.1f V" % VTL)
ax2.set_xlabel("Time (ms)"); ax2.set_ylabel("Voltage (V)"); ax2.set_ylim(-0.8, 7.2)
ax2.set_title("Schmitt Trigger Time Response")
ax2.legend(loc="upper center", ncol=4, fontsize=9); ax2.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch13_schmitt_trigger.png")

# --- 13.6.3 Wien network response ---
_p = P13.WIEN; _d = P13.wien()
f_w = np.logspace(np.log10(_p["f0"]) - 2, np.log10(_p["f0"]) + 2, 2000)
x_w = f_w / _p["f0"]
beta_w = 1 / (3 + 1j * (x_w - 1 / x_w))
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax1.semilogx(f_w, np.abs(beta_w), "b-", linewidth=2, label=r"$|\beta(f)| = |V_+/V_{\mathrm{out}}|$")
ax1.axhline(1/3, color="red", linestyle="--", alpha=0.6, label="1/3")
ax1.axvline(_p["f0"], color="red", linestyle=":", alpha=0.6)
ax1.plot(_p["f0"], 1/3, "ro", zorder=5)
ax1.annotate(f"f₀ = {_p['f0']/1e3:g} kHz, |β| = 1/3", xy=(_p["f0"], 1/3), xytext=(_p["f0"]*2.2, 0.36),
             fontsize=10, color="red", arrowprops=dict(arrowstyle="->", color="red"))
ax1.set_ylabel("|β| (V/V)"); ax1.set_ylim(0, 0.42)
ax1.set_title(f"Wien Network Feedback Fraction (R = {_d['R']:,.0f} Ω, C = {_p['C']*1e9:g} nF)")
ax1.legend(loc="upper left"); ax1.grid(True, alpha=0.3, which="both")
ax2.semilogx(f_w, np.degrees(np.angle(beta_w)), "r-", linewidth=2)
ax2.axhline(0, color="gray", linestyle="--", alpha=0.6); ax2.axvline(_p["f0"], color="red", linestyle=":", alpha=0.6)
ax2.text(_p["f0"]*1.15, 8, "0° at f₀: the amplifier gain of 3 closes the loop", fontsize=10)
ax2.set_xlabel("Frequency (Hz)"); ax2.set_ylabel("Phase (°)"); ax2.set_ylim(-95, 95)
ax2.set_yticks([-90, -45, 0, 45, 90]); ax2.grid(True, alpha=0.3, which="both")
fig.tight_layout()
save(fig, "ch13_wien_network.png")

# --- 13.6.4 Relaxation Oscillator ---
_p = P13.RELAXATION; _d = P13.relaxation()
R_rx = _p["R"]; C_rx = _p["C"]; beta_rx = _d["beta"]; Vsat_rx = _p["Vsat"]
tau_rx = R_rx * C_rx; VTH_rx = _d["VT"]; VTL_rx = -VTH_rx; f_rx = _d["f"]
dt_rx = 0.5e-6; t_rx = np.arange(0, 4 / f_rx, dt_rx)
v_cap_rx = np.zeros_like(t_rx); v_out_rx = np.zeros_like(t_rx)
v_cap_rx[0] = VTL_rx; v_out_rx[0] = Vsat_rx
for i in range(1, len(t_rx)):
    tgt = v_out_rx[i-1]
    v_cap_rx[i] = tgt + (v_cap_rx[i-1] - tgt) * np.exp(-dt_rx / tau_rx)
    if v_out_rx[i-1] > 0 and v_cap_rx[i] >= VTH_rx: v_out_rx[i] = -Vsat_rx
    elif v_out_rx[i-1] < 0 and v_cap_rx[i] <= VTL_rx: v_out_rx[i] = Vsat_rx
    else: v_out_rx[i] = v_out_rx[i-1]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax1.plot(t_rx*1e3, v_out_rx, "r-", linewidth=1.5, label=r"$V_{\mathrm{out}}$ (square wave)")
ax1.set_ylabel(r"$V_{\mathrm{out}}$ (V)"); ax1.set_title(f"Relaxation Oscillator (f = {f_rx:,.0f} Hz)")
ax1.set_ylim(-15, 15); ax1.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0)); ax1.grid(True, alpha=0.3)
ax2.plot(t_rx*1e3, v_cap_rx, "b-", linewidth=2, label=r"$V_C$ (exponential)")
ax2.axhline(y=VTH_rx, color="red", linestyle="--", alpha=0.6, label=r"$V_{\mathrm{TH}}$ = +%.0f V" % VTH_rx)
ax2.axhline(y=VTL_rx, color="blue", linestyle="--", alpha=0.6, label=r"$V_{\mathrm{TL}}$ = %s V" % _num(VTL_rx, ".0f"))
ax2.set_xlabel("Time (ms)"); ax2.set_ylabel(r"$V_C$ (V)"); ax2.set_ylim(-9, 9)
ax2.set_title(f"Capacitor Voltage (R = {R_rx/1e3:g} kΩ, C = {C_rx*1e9:g} nF, β = {beta_rx:g})")
ax2.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0)); ax2.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch13_relaxation_osc.png")

# --- 13.7.2 Slew Rate (100 kHz square wave, steady state at -10 V) ---
_p = P13.SLEW; _d = P13.slew()
SR = _p["SR"]; Vp = _p["Vp"]; T_sr = 1 / _p["f_square"]; t0 = 2e-6
t_sr = np.linspace(0, 2.2 * T_sr, 22001)
v_ideal = np.where(((t_sr - t0) % T_sr) < T_sr / 2, Vp, -Vp)
v_ideal[t_sr < t0] = -Vp
v_slew = np.empty_like(t_sr); v_slew[0] = -Vp; dt_sr = t_sr[1] - t_sr[0]
for i in range(1, len(t_sr)):
    dd = v_ideal[i] - v_slew[i-1]
    v_slew[i] = v_slew[i-1] + np.sign(dd) * min(abs(dd), SR * dt_sr)
t10 = t0 + 0.1 * 2 * Vp / SR; t90 = t0 + 0.9 * 2 * Vp / SR
fig, ax = plt.subplots(figsize=(10, 5.5))
ax.plot(t_sr*1e6, v_ideal, "b--", linewidth=1, alpha=0.5, label="Ideal square wave")
ax.plot(t_sr*1e6, v_slew, "r-", linewidth=2, label=f"Slew-limited output (SR = {SR/1e6:g} V/μs)")
for lv in (-0.8 * Vp, 0.8 * Vp):
    ax.axhline(lv, color="gray", linestyle=":", alpha=0.6)
ax.text((t0 + 0.8 * T_sr)*1e6, 0.8*Vp + 0.3, "90%", ha="center", va="bottom", fontsize=9, color="gray")
ax.text((t0 + 0.8 * T_sr)*1e6, -0.8*Vp + 0.3, "10%", ha="center", va="bottom", fontsize=9, color="gray")
ax.annotate("", xy=(t90*1e6, 0.8*Vp), xytext=(t10*1e6, 0.8*Vp),
            arrowprops=dict(arrowstyle="<->", color="green", lw=1.5))
ax.plot([t10*1e6, t10*1e6], [-0.8*Vp, 0.8*Vp], color="green", lw=0.8, alpha=0.6)
ax.annotate(f"10–90% rise time = {_d['t_10_90']*1e6:.3f} μs\n(full swing {_d['t_full']*1e6:.3f} μs)",
            xy=((t0 + Vp / SR)*1e6, 0), xytext=(4.2, 12.0),
            fontsize=10, color="green", arrowprops=dict(arrowstyle="->", color="green"))
ax.set_xlabel("Time (μs)"); ax.set_ylabel("Voltage (V)"); ax.set_ylim(-17, 15.5)
ax.set_title(f"Slew Rate Limiting: {_p['f_square']/1e3:g} kHz, ±{Vp:g} V, SR = {SR/1e6:g} V/μs")
ax.legend(loc="lower center", ncol=2); ax.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch13_slew_rate.png")

# --- 13.7.5 Noise vs source resistance ---
_p = P13.NOISE; _d = P13.noise()
R_n = np.logspace(1, 6, 1000)
e_th = np.sqrt(_p["four_kT"] * R_n); e_i = _p["i_n"] * R_n; e_v = np.full_like(R_n, _p["en"])
e_tot = np.sqrt(e_v**2 + e_i**2 + e_th**2)
fig, ax = plt.subplots(figsize=(10, 6))
ax.loglog(R_n, e_v*1e9, "b--", linewidth=1.8, label=r"$e_n$ = %g nV/√Hz" % (_p["en"]*1e9))
ax.loglog(R_n, e_th*1e9, "g--", linewidth=1.8, label=r"Thermal $\sqrt{4kTR_S}$")
ax.loglog(R_n, e_i*1e9, "m--", linewidth=1.8, label=r"$i_n R_S$ ($i_n$ = %g pA/√Hz)" % (_p["i_n"]*1e12))
ax.loglog(R_n, e_tot*1e9, "k-", linewidth=2.5, label="Total input-referred noise")
xs = (("A", _d["R_thermal_eq_en"], _p["en"], "thermal noise = $e_n$"),
      ("B", _d["R_in_eq_en"], _p["en"], "$i_n R_S$ = $e_n$"),
      ("C", _d["R_in_eq_thermal"], np.sqrt(_p["four_kT"] * _d["R_in_eq_thermal"]), "$i_n R_S$ = thermal noise"))
box = []
for tag, Rx, yv, what in xs:
    ax.plot(Rx, yv * 1e9, "o", color="dimgray", markersize=6, zorder=5)
    ax.annotate(tag, xy=(Rx, yv * 1e9), xytext=(6, -14), textcoords="offset points",
                fontsize=10, color="dimgray", fontweight="bold")
    rtxt = f"{Rx:,.0f} Ω" if Rx < 1e3 else (f"{Rx/1e3:.2f} kΩ" if Rx < 1e4 else f"{Rx/1e3:.1f} kΩ")
    box.append(f"{tag}: {what} at {rtxt}")
ax.text(2.2e3, 1500, "Crossovers\n" + "\n".join(box), fontsize=10, va="top", color="dimgray",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="lightgray"))
ax.plot(_p["Rs"], _d["total"]*1e9, "ro", markersize=9, zorder=6)
ax.annotate(r"Example 13.7.5: $R_S$ = 1 kΩ" + f"\ntotal = {_d['total']*1e9:.2f} nV/√Hz",
            xy=(_p["Rs"], _d["total"]*1e9), xytext=(25, 12), fontsize=10, color="red",
            arrowprops=dict(arrowstyle="->", color="red"))
ax.set_xlabel(r"Source resistance $R_S$ (Ω)"); ax.set_ylabel("Noise density (nV/√Hz)")
ax.set_title("Input-Referred Noise vs Source Resistance (bipolar-input op-amp, 300 K)")
ax.set_xlim(10, 1e6); ax.set_ylim(0.3, 3000)
ax.legend(loc="upper left", fontsize=10); ax.grid(True, alpha=0.3, which="both")
fig.tight_layout()
save(fig, "ch13_noise_vs_rs.png")

# --- Chapter 13 schematics (full-wave rectifier, current-sense placement,
#     triangle-wave generator) are drawn by scripts/generate_ch13_figures.py.
import generate_ch13_figures as _g13
_g13.main(IMG_DIR)

# ============================================================
# Chapter 16: Antenna Design
# ============================================================
print("Chapter 16: Antenna Design")

# --- 16.5.3 Phased Array Pattern ---
N_elem = 32; d_lam = 0.55; theta_scan = 45
theta_arr = np.linspace(-90, 90, 4000); theta_arr_rad = np.radians(theta_arr)
beta_arr = -2 * np.pi * d_lam * np.sin(np.radians(theta_scan))
psi_arr = 2 * np.pi * d_lam * np.sin(theta_arr_rad) + beta_arr
af_num = np.sin(N_elem * psi_arr / 2)
af_den = N_elem * np.sin(psi_arr / 2)
with np.errstate(divide="ignore", invalid="ignore"):
    AF = np.where(np.abs(af_den) < 1e-10, 1.0, af_num / af_den)
AF_dB = np.clip(20 * np.log10(np.abs(AF) + 1e-12), -40, 0)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(theta_arr, AF_dB, "b-", linewidth=1.5)
ax.axvline(x=theta_scan, color="red", linestyle="--", alpha=0.6, label=f"Main beam: θ₀ = {theta_scan}°")
ax.axhline(y=-3, color="gray", linestyle=":", alpha=0.5, label="−3 dB")
ax.annotate("Grating lobe (sin θ = −1.11)\noutside visible space",
            xy=(-90, -5), fontsize=9, color="orange",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
ax.annotate("Max GL-free scan: ±54.9°", xy=(54.9, -15), fontsize=9, color="green",
            arrowprops=dict(arrowstyle="->", color="green"))
ax.set_xlabel("Angle from Broadside (°)"); ax.set_ylabel("Array Factor (dB)")
ax.set_title(f"Phased Array Pattern: {N_elem} elements, d = {d_lam}λ, scanned to {theta_scan}°")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3); ax.set_xlim(-90, 90); ax.set_ylim(-40, 2)
fig.tight_layout()
save(fig, "ch16_phased_array.png")


# ============================================================
# Chapter 17: Radar Systems
# ============================================================
print("Chapter 17: Radar Systems")

# --- 17.2.2 FMCW Beat Frequency vs Range ---
c_r = 3e8; B_fmcw = 4e9; T_sw = 40e-6
R_rng = np.linspace(0, 100, 500)
fb_rng = 2 * R_rng * B_fmcw / (c_r * T_sw)
f_nyq = 20e6; R_max_adc = f_nyq * c_r * T_sw / (2 * B_fmcw)
R_ex_r = 50; fb_ex_r = 2 * R_ex_r * B_fmcw / (c_r * T_sw)
dR_fmcw = c_r / (2 * B_fmcw)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(R_rng, fb_rng / 1e6, "b-", linewidth=2, label="Beat frequency")
ax.axhline(y=f_nyq / 1e6, color="red", linestyle="--", alpha=0.6,
           label=f"ADC Nyquist limit = {f_nyq/1e6:.0f} MHz")
ax.axvline(x=R_max_adc, color="red", linestyle=":", alpha=0.4)
ax.plot(R_ex_r, fb_ex_r / 1e6, "go", markersize=10, zorder=5)
ax.annotate(f"R = {R_ex_r} m\nf_b = {fb_ex_r/1e6:.1f} MHz\n(exceeds ADC limit)",
            xy=(R_ex_r, fb_ex_r/1e6), xytext=(R_ex_r+8, fb_ex_r/1e6-5),
            fontsize=10, arrowprops=dict(arrowstyle="->", color="green"), color="green")
ax.annotate(f"R_max = {R_max_adc:.0f} m\n(at 40 MHz ADC)",
            xy=(R_max_adc, f_nyq/1e6), xytext=(R_max_adc+8, f_nyq/1e6+14),
            fontsize=10, arrowprops=dict(arrowstyle="->", color="red"), color="red")
ax.annotate(f"ΔR = {dR_fmcw*100:.2f} cm", xy=(9, 2.6), fontsize=11, color="purple",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
ax.set_xlabel("Range (m)"); ax.set_ylabel("Beat Frequency (MHz)")
ax.set_title("FMCW Radar: Beat Frequency vs Range (77 GHz, B = 4 GHz, T = 40 μs)")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3); ax.set_xlim(0, 100); ax.set_ylim(0, 70)
fig.tight_layout()
save(fig, "ch17_fmcw_beat.png")


# ============================================================
# Chapter 18: Optics
# ============================================================
print("Chapter 18: Optics")

# --- 18.2.4 Dielectric Mirror Reflectivity ---
# (HL)^N H stack: N high/low quarter-wave pairs plus one terminating H layer,
# on a glass substrate (n_s = 1.52), normal incidence from air (n_0 = 1).
n_H = 2.30; n_L = 1.46; n_s = 1.52; ratio_nl = n_H / n_L
N_pairs = np.arange(1, 21)
Y_mirror = ratio_nl**(2*N_pairs) * n_H**2 / n_s
R_mirror = ((1 - Y_mirror) / (1 + Y_mirror))**2
Y8 = ratio_nl**16 * n_H**2 / n_s
Y15 = ratio_nl**30 * n_H**2 / n_s
R8 = ((1 - Y8) / (1 + Y8))**2
R15 = ((1 - Y15) / (1 + Y15))**2

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(N_pairs, R_mirror * 100, "b-o", linewidth=2, markersize=6)
ax.plot(8, R8*100, "ro", markersize=12, zorder=5)
ax.annotate(f"N = 8: R = {R8*100:.3f}%", xy=(8, R8*100), xytext=(9.3, 84),
            fontsize=10, arrowprops=dict(arrowstyle="->", color="red"), color="red",
            ha="left", va="center")
ax.plot(15, R15*100, "go", markersize=12, zorder=5)
ax.annotate(f"N = 15: R = {R15*100:.5f}%", xy=(15, R15*100), xytext=(16.2, 70),
            fontsize=10, arrowprops=dict(arrowstyle="->", color="green"), color="green",
            ha="left", va="center")
ax.axhline(y=99, color="gray", linestyle=":", alpha=0.5, label="99%")
ax.axhline(y=99.9, color="gray", linestyle="--", alpha=0.5, label="99.9%")
ax.set_xlabel("Number of Layer Pairs (N)"); ax.set_ylabel("Reflectivity (%)")
ax.set_title(f"Dielectric HR Mirror Reflectivity ($\\mathrm{{(HL)^N H}}$ on glass, TiO₂/SiO₂, n_H/n_L = {ratio_nl:.3f})")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3); ax.set_xlim(0, 21); ax.set_ylim(0, 101)
fig.tight_layout()
save(fig, "ch18_mirror_reflectivity.png")


# ============================================================
# Chapter 19: Engineering Economics
# ============================================================
print("Chapter 19: Engineering Economics")

# --- 19.1.2 Compound Interest Growth ---
P_ci = 100_000; r_ci = 0.05
years_ci = np.arange(0, 21)
f_simple = P_ci * (1 + r_ci * years_ci)
f_compound = P_ci * (1 + r_ci) ** years_ci
f_continuous = P_ci * np.exp(r_ci * years_ci)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(years_ci, f_simple / 1000, "r--", linewidth=2, label="Simple Interest")
ax.plot(years_ci, f_compound / 1000, "b-", linewidth=2, label="Compound Interest (annual)")
ax.plot(years_ci, f_continuous / 1000, "g:", linewidth=2, label="Continuous Compounding")
gap_ci = f_compound[-1] - f_simple[-1]
ax.annotate(f"Gap: ${gap_ci/1000:.1f}k",
            xy=(20, f_compound[-1] / 1000), xytext=(16, f_compound[-1] / 1000 + 8),
            fontsize=10, color="blue", arrowprops=dict(arrowstyle="->", color="blue"))
ax.plot(20, f_simple[-1] / 1000, "rs", markersize=8, zorder=5)
ax.plot(20, f_compound[-1] / 1000, "bo", markersize=8, zorder=5)
ax.plot(20, f_continuous[-1] / 1000, "g^", markersize=8, zorder=5)
ax.text(20.3, f_simple[-1] / 1000, f"${f_simple[-1]/1000:.0f}k", fontsize=9, color="red", va="center")
ax.text(20.3, f_compound[-1] / 1000, f"${f_compound[-1]/1000:.0f}k", fontsize=9, color="blue", va="center")
ax.text(20.3, f_continuous[-1] / 1000 + 2, f"${f_continuous[-1]/1000:.0f}k", fontsize=9, color="green", va="center")
ax.set_xlabel("Years"); ax.set_ylabel("Future Value ($k)")
ax.set_title("Growth of $100,000 at 5% Annual Rate: Simple vs Compound vs Continuous")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3); ax.set_xlim(0, 22)
fig.tight_layout()
save(fig, "ch19_compound_interest.png")

# --- 19.8 Depreciation Methods Comparison ---
cost_dep = 120_000; salvage_dep = 10_000; life_dep = 10
years_dep = np.arange(0, life_dep + 1)
d_sl = (cost_dep - salvage_dep) / life_dep
bv_sl = np.maximum(cost_dep - d_sl * years_dep, salvage_dep)

d_rate = 2.0 / life_dep
bv_ddb = np.zeros(life_dep + 1); bv_ddb[0] = cost_dep
for yr in range(1, life_dep + 1):
    dep = d_rate * bv_ddb[yr - 1]
    rem = life_dep - yr + 1
    sl_dep = (bv_ddb[yr - 1] - salvage_dep) / rem if rem > 0 else 0
    dep = max(dep, sl_dep)
    bv_ddb[yr] = max(bv_ddb[yr - 1] - dep, salvage_dep)

macrs_pct = [10.00, 18.00, 14.40, 11.52, 9.22, 7.37, 6.55, 6.55, 6.56, 6.55, 3.28]
bv_macrs = np.zeros(life_dep + 1); bv_macrs[0] = cost_dep
for yr in range(1, life_dep + 1):
    dep = cost_dep * macrs_pct[yr - 1] / 100 if yr - 1 < len(macrs_pct) else 0
    bv_macrs[yr] = max(bv_macrs[yr - 1] - dep, 0)

total_units = 100_000
annual_units = [8000, 12000, 14000, 11000, 10000, 9000, 8000, 10000, 9000, 9000]
d_unit = (cost_dep - salvage_dep) / total_units
bv_uop = np.zeros(life_dep + 1); bv_uop[0] = cost_dep
for yr in range(1, life_dep + 1):
    dep = d_unit * annual_units[yr - 1]
    bv_uop[yr] = max(bv_uop[yr - 1] - dep, salvage_dep)

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(years_dep, bv_sl / 1000, "b-", linewidth=2, marker="o", markersize=5, label="Straight-Line")
ax.plot(years_dep, bv_ddb / 1000, "r--", linewidth=2, marker="s", markersize=5, label="200% DDB")
ax.plot(years_dep, bv_macrs / 1000, color="orange", linestyle="-.", linewidth=2, marker="^", markersize=5, label="MACRS 10-year")
ax.plot(years_dep, bv_uop / 1000, "g:", linewidth=2, marker="d", markersize=5, label="Units-of-Production")
ax.axhline(y=salvage_dep / 1000, color="gray", linestyle=":", alpha=0.5, label=f"Salvage = ${salvage_dep/1000:.0f}k")
ax.set_xlabel("Year"); ax.set_ylabel("Book Value ($k)")
ax.set_title(f"Depreciation Methods: $120,000 Asset over {life_dep}-Year Life")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3); ax.set_xlim(0, life_dep); ax.set_ylim(0, 130)
fig.tight_layout()
save(fig, "ch19_depreciation.png")

# --- 19.13.2 NPV Sensitivity ---
initial_cost_npv = 1_000_000; PA_factor = 8.5595
savings_range = np.linspace(80_000, 240_000, 300)
npv_range = -initial_cost_npv + savings_range * PA_factor
breakeven_s = initial_cost_npv / PA_factor

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(savings_range / 1000, npv_range / 1000, "b-", linewidth=2)
ax.fill_between(savings_range / 1000, npv_range / 1000, 0, where=(npv_range >= 0),
                alpha=0.1, color="green", label="NPV > 0 (viable)")
ax.fill_between(savings_range / 1000, npv_range / 1000, 0, where=(npv_range < 0),
                alpha=0.1, color="red", label="NPV < 0 (not viable)")
ax.axhline(y=0, color="black", linewidth=0.8)
ax.plot(breakeven_s / 1000, 0, "ko", markersize=10, zorder=5)
ax.annotate(f"Breakeven: ${breakeven_s/1000:.1f}k/yr",
            xy=(breakeven_s / 1000, 0), xytext=(breakeven_s / 1000 - 15, -120),
            fontsize=10, color="black", arrowprops=dict(arrowstyle="->", color="black"),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
for s, label, color in [(128_000, "\u221220%", "red"), (160_000, "Base", "blue"), (192_000, "+20%", "green")]:
    n = -initial_cost_npv + s * PA_factor
    ax.axvline(x=s / 1000, color=color, linestyle="--", alpha=0.5)
    ax.plot(s / 1000, n / 1000, "o", color=color, markersize=8, zorder=5)
    ax.annotate(f"{label}\nNPV = ${n/1000:.0f}k", xy=(s / 1000, n / 1000),
                xytext=(s / 1000 + 3, n / 1000 + 30), fontsize=9, color=color)
ax.set_xlabel("Annual Savings ($k)"); ax.set_ylabel("NPV ($k)")
ax.set_title("NPV Sensitivity: $1M Solar Carport Project (MARR = 8%, 15-year life)")
ax.legend(fontsize=9, loc="upper left"); ax.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "ch19_sensitivity.png")

# --- Chapter 19 figures added with the Chapter 19 figure PR (Figures 19.2.1
#     through 19.14.2) are drawn by scripts/ch19_figures.py, which the marimo
#     notebook scripts/19_engineering_economics.py and
#     scripts/generate_ch19_figures.py also use.
import sys as _c19sys
_c19sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_ch19_figures as _g19
_g19.main(IMG_DIR)


# ============================================================
# Appendix A: Phasors
# ============================================================
print("Appendix A: Phasors")

# --- A.3.1 Polar Form ---
Z_p = -3+4j
fig, ax = plt.subplots(figsize=(7, 7))
ax.axhline(y=0, color="k", linewidth=0.5); ax.axvline(x=0, color="k", linewidth=0.5)
ax.annotate("", xy=(Z_p.real, Z_p.imag), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="blue", lw=2.5))
ax.plot(Z_p.real, Z_p.imag, "bo", markersize=10, zorder=5)
ax.annotate(f"Z = {Z_p.real:.0f} + j{Z_p.imag:.0f}\n|Z| = {abs(Z_p):.0f}, θ = {np.degrees(np.angle(Z_p)):.1f}°",
            xy=(Z_p.real, Z_p.imag), xytext=(Z_p.real-2.5, Z_p.imag+0.5), fontsize=11, color="blue")
ax.plot([Z_p.real, Z_p.real], [0, Z_p.imag], "r--", linewidth=1, alpha=0.6)
ax.plot([0, Z_p.real], [Z_p.imag, Z_p.imag], "r--", linewidth=1, alpha=0.6)
theta_a=np.linspace(0, np.angle(Z_p), 50)
ax.plot(1.5*np.cos(theta_a), 1.5*np.sin(theta_a), "g-", linewidth=1.5)
ax.set_xlim(-6, 6); ax.set_ylim(-6, 6); ax.set_xlabel("Real"); ax.set_ylabel("Imaginary")
ax.set_title("Complex Plane: Z = −3 + j4"); ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "app_a_polar_form.png")

# --- A.4.3 Phasor Addition ---
V1=100+0j; V2=0+60j; Vt=V1+V2
fig, ax = plt.subplots(figsize=(8, 7))
ax.axhline(y=0, color="k", linewidth=0.5); ax.axvline(x=0, color="k", linewidth=0.5)
ax.annotate("", xy=(V1.real, V1.imag), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="blue", lw=2.5))
ax.annotate("V₁ = 100∠0° V", xy=(50, -8), fontsize=11, color="blue")
ax.annotate("", xy=(Vt.real, Vt.imag), xytext=(V1.real, V1.imag), arrowprops=dict(arrowstyle="-|>", color="red", lw=2.5))
ax.annotate("V₂ = 60∠90° V", xy=(V1.real+3, V1.imag+25), fontsize=11, color="red")
ax.annotate("", xy=(Vt.real, Vt.imag), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="green", lw=2.5))
ax.annotate(f"V_total = {abs(Vt):.1f}∠{np.degrees(np.angle(Vt)):.1f}° V",
            xy=(Vt.real/2-15, Vt.imag/2+5), fontsize=11, color="green", fontweight="bold")
ax.set_xlim(-20, 130); ax.set_ylim(-20, 80); ax.set_xlabel("Real (V)"); ax.set_ylabel("Imaginary (V)")
ax.set_title("Phasor Addition: V₁ + V₂ = V_total"); ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "app_a_phasor_addition.png")

# --- A.4.4 Phasor Diagram ---
I_ph=5+0j; R_pd=30; XL_pd=40
VR=I_ph*R_pd; VL=I_ph*1j*XL_pd; Vtot=VR+VL
fig, ax = plt.subplots(figsize=(8, 7))
ax.axhline(y=0, color="k", linewidth=0.5); ax.axvline(x=0, color="k", linewidth=0.5)
ax.annotate("", xy=(I_ph.real*20, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="orange", lw=2))
ax.annotate("I = 5∠0° A", xy=(I_ph.real*20/2, -18), fontsize=10, color="orange")
ax.annotate("", xy=(VR.real, VR.imag), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="blue", lw=2.5))
ax.annotate("V_R = 150∠0° V", xy=(VR.real/2+15, 8), fontsize=10, color="blue", ha="center")
ax.annotate("", xy=(Vtot.real, Vtot.imag), xytext=(VR.real, VR.imag), arrowprops=dict(arrowstyle="-|>", color="red", lw=2.5))
ax.annotate("V_L = 200∠90° V", xy=(VR.real+5, VR.imag+VL.imag/2), fontsize=10, color="red")
ax.annotate("", xy=(Vtot.real, Vtot.imag), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="green", lw=2.5))
ax.annotate(f"V_total = {abs(Vtot):.0f}∠{np.degrees(np.angle(Vtot)):.1f}° V",
            xy=(Vtot.real/2-30, Vtot.imag/2+10), fontsize=11, color="green", fontweight="bold")
ang=np.degrees(np.angle(Vtot)); theta_a=np.linspace(0, np.radians(ang), 50)
ax.plot(40*np.cos(theta_a), 40*np.sin(theta_a), "g-", linewidth=1.5)
ax.annotate(f"θ = {ang:.1f}°", xy=(45, 15), fontsize=10, color="green")
ax.set_xlim(-30, 200); ax.set_ylim(-30, 230); ax.set_xlabel("Real (V)"); ax.set_ylabel("Imaginary (V)")
ax.set_title("Phasor Diagram: Series RL Circuit"); ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "app_a_phasor_diagram.png")

# --- A.5.3 Power Triangle ---
S_m=2400; S_a=25; P=S_m*np.cos(np.radians(S_a)); Q=S_m*np.sin(np.radians(S_a))
fig, ax = plt.subplots(figsize=(8, 6))
ax.annotate("", xy=(P, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="blue", lw=2.5))
ax.annotate(f"P = {P:.0f} W", xy=(P/2, -80), fontsize=12, color="blue", ha="center")
ax.annotate("", xy=(P, Q), xytext=(P, 0), arrowprops=dict(arrowstyle="-|>", color="red", lw=2.5))
ax.annotate(f"Q = {Q:.0f} VAR", xy=(P+50, Q/2), fontsize=12, color="red")
ax.annotate("", xy=(P, Q), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="green", lw=2.5))
ax.annotate(f"S = {S_m:.0f} VA", xy=(P/2-200, Q/2+50), fontsize=12, color="green", fontweight="bold")
theta_a=np.linspace(0, np.radians(S_a), 50)
ax.plot(400*np.cos(theta_a), 400*np.sin(theta_a), "g-", linewidth=1.5)
ax.annotate(f"φ = {S_a}°\npf = {np.cos(np.radians(S_a)):.3f}", xy=(450, 80), fontsize=10, color="green")
ax.plot([P-60, P-60, P], [0, 60, 60], "k-", linewidth=1)
ax.set_xlim(-200, 2700); ax.set_ylim(-200, 1400); ax.set_xlabel("Real Power (W)")
ax.set_ylabel("Reactive Power (VAR)"); ax.set_title("Power Triangle: S = P + jQ"); ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "app_a_power_triangle.png")


# ============================================================
# Appendix B: atan vs atan2
# ============================================================
print("Appendix B: atan vs atan2")

# --- B.1.2 Quadrant Ambiguity ---
Z1q=3+4j; Z2q=-3-4j
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))
for ax in (ax1, ax2):
    ax.axhline(y=0, color="k", linewidth=0.5); ax.axvline(x=0, color="k", linewidth=0.5)
    ax.set_xlim(-6, 6); ax.set_ylim(-6, 6); ax.set_aspect("equal"); ax.grid(True, alpha=0.3)

ax1.set_title("arctan(b/a) — WRONG for Z₂")
ax1.annotate("", xy=(3, 4), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="blue", lw=2))
ax1.plot(3, 4, "bo", markersize=8); ax1.annotate("Z₁ = 3+j4\narctan = 53.1° ✓", xy=(3.5, 5), fontsize=9, color="blue")
ax1.annotate("", xy=(-3, -4), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="red", lw=2))
ax1.plot(-3, -4, "ro", markersize=8); ax1.annotate("Z₂ = −3−j4\narctan = 53.1° ✗", xy=(-5.5, -5.5), fontsize=9, color="red")
theta_w=np.linspace(0, np.radians(53.13), 30)
ax1.plot(1.5*np.cos(theta_w), 1.5*np.sin(theta_w), "r--", linewidth=1.5)
ax1.annotate("Both → 53.1°!", xy=(1.2, 1.2), fontsize=10, color="red", fontweight="bold")
ax1.set_xlabel("Real"); ax1.set_ylabel("Imaginary")

ax2.set_title("atan2(b, a) — CORRECT for both")
ax2.annotate("", xy=(3, 4), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="blue", lw=2))
ax2.plot(3, 4, "bo", markersize=8); ax2.annotate("Z₁: atan2 = 53.1° ✓", xy=(3.5, 5), fontsize=9, color="blue")
ax2.annotate("", xy=(-3, -4), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="red", lw=2))
ax2.plot(-3, -4, "ro", markersize=8); ax2.annotate("Z₂: atan2 = −126.9° ✓", xy=(-5.5, -5.5), fontsize=9, color="red")
theta_z1=np.linspace(0, np.arctan2(4, 3), 30)
ax2.plot(1.5*np.cos(theta_z1), 1.5*np.sin(theta_z1), "b-", linewidth=1.5)
theta_z2=np.linspace(0, np.arctan2(-4, -3), 30)
ax2.plot(1.5*np.cos(theta_z2), 1.5*np.sin(theta_z2), "r-", linewidth=1.5)
ax2.set_xlabel("Real"); ax2.set_ylabel("Imaginary")
fig.tight_layout()
save(fig, "app_b_quadrant_ambiguity.png")

# --- B.2.1 Four quadrants ---
pts=[(3,4,"Q-I","blue"),(-3,4,"Q-II","green"),(-3,-4,"Q-III","red"),(3,-4,"Q-IV","orange")]
fig, ax = plt.subplots(figsize=(7, 7))
ax.axhline(y=0, color="k", linewidth=0.5); ax.axvline(x=0, color="k", linewidth=0.5)
for a, b, lab, col in pts:
    ang=np.degrees(np.arctan2(b, a)); at_only=np.degrees(np.arctan(b/a))
    ax.annotate("", xy=(a, b), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=2))
    ax.plot(a, b, "o", color=col, markersize=10, zorder=5)
    ox=0.5 if a>0 else -3.5; oy=0.5 if b>0 else -1.0
    ax.annotate(f"{lab}: ({a},{b})\natan2={ang:.1f}°\narctan={at_only:.1f}°",
                xy=(a+ox, b+oy), fontsize=9, color=col)
    ta=np.linspace(0, np.radians(ang), 50)
    ax.plot(1.5*np.cos(ta), 1.5*np.sin(ta), color=col, linewidth=1.5, alpha=0.7)
ax.set_xlim(-7, 7); ax.set_ylim(-7, 7); ax.set_xlabel("Real"); ax.set_ylabel("Imaginary")
ax.set_title("atan2 Returns Correct Angles in All Four Quadrants"); ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "app_b_four_quadrants.png")

# --- B.2.3 Axis points ---
aps=[(1,0,"Pure R: 0°","blue"),(0,1,"Pure L: +90°","red"),(-1,0,"−R: ±180°","green"),(0,-1,"Pure C: −90°","orange")]
fig, ax = plt.subplots(figsize=(7, 7))
ax.axhline(y=0, color="k", linewidth=0.5); ax.axvline(x=0, color="k", linewidth=0.5)
tc=np.linspace(0, 2*np.pi, 200); ax.plot(np.cos(tc), np.sin(tc), "k-", alpha=0.15, linewidth=1)
for a, b, lab, col in aps:
    ang=np.degrees(np.arctan2(b, a))
    ax.annotate("", xy=(a, b), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=3))
    ax.plot(a, b, "o", color=col, markersize=12, zorder=5)
    if a==1: ax.annotate(f"{lab}\natan2={ang:.0f}°", xy=(a+0.1, b+0.1), fontsize=10, color=col)
    elif a==-1: ax.annotate(f"{lab}\natan2={ang:.0f}°", xy=(a-0.1, b+0.15), fontsize=10, color=col, ha="right")
    elif b==1: ax.annotate(f"{lab}\natan2={ang:.0f}°", xy=(a+0.1, b+0.1), fontsize=10, color=col)
    else: ax.annotate(f"{lab}\natan2={ang:.0f}°", xy=(a+0.1, b-0.3), fontsize=10, color=col)
ax.set_xlim(-1.8, 1.8); ax.set_ylim(-1.8, 1.8); ax.set_xlabel("Real"); ax.set_ylabel("Imaginary")
ax.set_title("atan2 Special Cases: Points on the Axes"); ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "app_b_axis_points.png")


# ============================================================
# Appendix C: Decibels
# ============================================================
print("Appendix C: Decibels")

# --- C.1.3 dB Scale ---
dBr=np.linspace(-20, 40, 500); pr=10**(dBr/10); vr=10**(dBr/20)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.semilogy(dBr, pr, "b-", linewidth=2)
for db, r in [(-20,0.01),(-10,0.1),(-3,0.5),(0,1),(3,2),(10,10),(20,100),(30,1000)]:
    ax1.plot(db, r, "ro", markersize=6, zorder=5)
    ax1.annotate(f"{db}dB→{r}×", xy=(db, r), xytext=(db+1.5, r*1.5), fontsize=8, color="red",
                 arrowprops=dict(arrowstyle="->", color="red", lw=0.5))
ax1.set_xlabel("Decibels (dB)"); ax1.set_ylabel("Power Ratio"); ax1.set_title("Power: 10^(dB/10)")
ax1.grid(True, alpha=0.3, which="both"); ax1.axhline(y=1, color="gray", linestyle=":", alpha=0.5)
ax2.semilogy(dBr, vr, "r-", linewidth=2)
for db, r in [(-20,0.1),(-6,0.5),(0,1),(6,2),(20,10),(40,100)]:
    ax2.plot(db, r, "bo", markersize=6, zorder=5)
    ax2.annotate(f"{db}dB→{r}×", xy=(db, r), xytext=(db+1.5, r*1.3), fontsize=8, color="blue",
                 arrowprops=dict(arrowstyle="->", color="blue", lw=0.5))
ax2.set_xlabel("Decibels (dB)"); ax2.set_ylabel("Voltage Ratio"); ax2.set_title("Voltage: 10^(dB/20)")
ax2.grid(True, alpha=0.3, which="both"); ax2.axhline(y=1, color="gray", linestyle=":", alpha=0.5)
fig.tight_layout()
save(fig, "app_c_db_scale.png")

# --- C.3.1 Link Budget ---
stages=["Laser\nSource","Conn\n1","Fiber\n(20 km)","Conn\n2","Received"]
gains=[3,-0.5,-6,-0.5,0]; cum=[3]
for g in gains[1:-1]: cum.append(cum[-1]+g)
cum.append(cum[-1]); sens=-28

fig, ax = plt.subplots(figsize=(10, 6))
colors_lb=["green","orange","red","orange","blue"]
ax.bar(range(len(stages)), cum, color=colors_lb, alpha=0.7, edgecolor="black", linewidth=1.2)
for i, v in enumerate(cum):
    off=1 if v>=0 else -1.5
    ax.text(i, v+off, f"{v:.1f} dBm", ha="center", fontsize=11, fontweight="bold")
ax.axhline(y=sens, color="red", linestyle="--", linewidth=2, label=f"Sensitivity: {sens} dBm")
ax.annotate("", xy=(4.4, cum[-1]), xytext=(4.4, sens), arrowprops=dict(arrowstyle="<->", color="green", lw=2))
ax.text(4.55, (cum[-1]+sens)/2, f"Margin\n{cum[-1]-sens:.0f} dB", fontsize=11, color="green", fontweight="bold")
ax.set_xticks(range(len(stages))); ax.set_xticklabels(stages)
ax.set_ylabel("Power Level (dBm)"); ax.set_title("Fiber Optic Link Budget"); ax.legend(loc="lower left")
ax.grid(True, alpha=0.3, axis="y"); ax.set_ylim(-35, 10)
fig.tight_layout()
save(fig, "app_c_link_budget.png")

# --- C.4.1 Bode plot ---
A_OL_dB=100; GBW=10e6; A_OL=10**(A_OL_dB/20); fp=GBW/A_OL
A_CL_dB=40; A_CL=10**(A_CL_dB/20); BW_CL=GBW/A_CL
fb=np.logspace(0, 8, 1000)
H_OL=A_OL/(1+1j*fb/fp); g_OL=20*np.log10(np.abs(H_OL)); g_CL=np.minimum(A_CL_dB, g_OL)

fig, ax = plt.subplots(figsize=(10, 6))
ax.semilogx(fb, g_OL, "b-", linewidth=2, label="Open-loop gain")
ax.semilogx(fb, g_CL, "r-", linewidth=2, label=f"Closed-loop (A_CL = {A_CL_dB} dB)")
ax.plot(fp, A_OL_dB-3, "go", markersize=8, label=f"Dominant pole: {fp:.0f} Hz")
ax.plot(GBW, 0, "mo", markersize=8, label=f"Unity gain: {GBW/1e6:.0f} MHz")
ax.plot(BW_CL, A_CL_dB-3, "rs", markersize=8, label=f"CL bandwidth: {BW_CL/1e3:.0f} kHz")
ax.annotate("−20 dB/decade", xy=(1e4, 60), fontsize=10, color="blue", rotation=-20)
ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Gain (dB)")
ax.set_title("Op-Amp Bode Plot"); ax.set_xlim(1, 1e8); ax.set_ylim(-10, 110)
ax.legend(loc="upper right", fontsize=9); ax.grid(True, alpha=0.3, which="both")
fig.tight_layout()
save(fig, "app_c_bode_plot.png")

# ============================================================
# Chapter 4: Control Systems
# ============================================================
print("Chapter 4: Control Systems")

# --- 4.5 Bode Plot: Second-Order System ---
wn = 10.0  # natural frequency (rad/s)
zeta_values = [0.1, 0.3, 0.5, 0.7, 1.0]
colors = ["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4", "#9467bd"]

w = np.logspace(-1, 2.5, 1000)

fig, (ax_mag, ax_phase) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

for zeta, color in zip(zeta_values, colors):
    H = wn**2 / (wn**2 - w**2 + 1j * 2 * zeta * wn * w)
    mag_db = 20 * np.log10(np.abs(H))
    phase_deg = np.degrees(np.angle(H))
    ax_mag.plot(w, mag_db, color=color, linewidth=2, label=f"ζ = {zeta}")
    ax_phase.plot(w, phase_deg, color=color, linewidth=2, label=f"ζ = {zeta}")

for zeta, color in zip([0.1, 0.3, 0.5], colors[:3]):
    if zeta < 1 / np.sqrt(2):
        w_peak = wn * np.sqrt(1 - 2 * zeta**2)
        H_peak = wn**2 / (wn**2 - w_peak**2 + 1j * 2 * zeta * wn * w_peak)
        peak_db = 20 * np.log10(np.abs(H_peak))
        ax_mag.plot(w_peak, peak_db, "o", color=color, markersize=6, zorder=5)

ax_mag.set_ylabel("Magnitude (dB)")
ax_mag.set_title(rf"Bode Plot: Second-Order System ($\omega_n$ = {wn:.0f} rad/s)")
ax_mag.axhline(y=0, color="gray", linewidth=0.5, linestyle="--")
ax_mag.axvline(x=wn, color="gray", linewidth=0.5, linestyle=":", alpha=0.5)
ax_mag.text(wn * 1.05, -55, rf"$\omega_n$ = {wn:.0f}", fontsize=9, color="gray", va="top")
ax_mag.legend(fontsize=9, loc="lower left")
ax_mag.grid(True, alpha=0.3, which="both")
ax_mag.set_ylim(-65, 25)

ax_phase.set_xlabel("Frequency (rad/s)")
ax_phase.set_ylabel("Phase (degrees)")
ax_phase.axhline(y=-90, color="gray", linewidth=0.5, linestyle="--")
ax_phase.axhline(y=-180, color="gray", linewidth=0.5, linestyle="--")
ax_phase.axvline(x=wn, color="gray", linewidth=0.5, linestyle=":", alpha=0.5)
ax_phase.set_yticks([0, -45, -90, -135, -180])
ax_phase.grid(True, alpha=0.3, which="both")

ax_mag.set_xscale("log")
ax_phase.set_xscale("log")

fig.tight_layout()
save(fig, "ch04_bode_plot.png")

# --- 4.6 Step Response: Second-Order System ---
wn_step = 10.0
zeta_step = [0.1, 0.3, 0.5, 0.7, 1.0, 2.0]
colors_step = ["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4", "#9467bd", "#8c564b"]

t = np.linspace(0, 3, 2000)

fig, ax = plt.subplots(figsize=(10, 6))

for zeta, color in zip(zeta_step, colors_step):
    if zeta < 1.0:
        wd = wn_step * np.sqrt(1 - zeta**2)
        phi = np.arctan2(np.sqrt(1 - zeta**2), zeta)
        y = 1 - (np.exp(-zeta * wn_step * t) / np.sqrt(1 - zeta**2)) * np.sin(wd * t + phi)
    elif zeta == 1.0:
        y = 1 - (1 + wn_step * t) * np.exp(-wn_step * t)
    else:
        s1 = -zeta * wn_step + wn_step * np.sqrt(zeta**2 - 1)
        s2 = -zeta * wn_step - wn_step * np.sqrt(zeta**2 - 1)
        y = 1 + (s1 * np.exp(s2 * t) - s2 * np.exp(s1 * t)) / (s2 - s1)
    ax.plot(t, y, color=color, linewidth=2, label=f"ζ = {zeta}")

ax.axhline(y=1.02, color="gray", linewidth=1, linestyle="--", alpha=0.6)
ax.axhline(y=0.98, color="gray", linewidth=1, linestyle="--", alpha=0.6)
ax.fill_between(t, 0.98, 1.02, color="gray", alpha=0.08)
ax.text(2.95, 1.075, "±2% band", fontsize=9, color="gray", ha="right", va="bottom")
ax.axhline(y=1.0, color="black", linewidth=0.5, linestyle=":")

zeta_ann = 0.3
wd_ann = wn_step * np.sqrt(1 - zeta_ann**2)
t_peak = np.pi / wd_ann
Mp = np.exp(-zeta_ann * np.pi / np.sqrt(1 - zeta_ann**2))
y_peak = 1 + Mp

ax.plot(t_peak, y_peak, "o", color="#ff7f0e", markersize=8, zorder=5)
ax.annotate(f"Overshoot = {Mp*100:.1f}%\n$t_p$ = {t_peak:.3f} s",
             xy=(t_peak, y_peak), xytext=(t_peak + 0.25, y_peak + 0.05),
             fontsize=9, color="#ff7f0e",
             arrowprops=dict(arrowstyle="->", color="#ff7f0e"),
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

t_settle = 4 / (zeta_ann * wn_step)
ax.axvline(x=t_settle, color="#ff7f0e", linewidth=1, linestyle=":", alpha=0.6)
ax.annotate(f"$t_s$ = {t_settle:.2f} s (ζ = 0.3)",
             xy=(t_settle, 0.5), xytext=(t_settle + 0.15, 0.45),
             fontsize=9, color="#ff7f0e",
             arrowprops=dict(arrowstyle="->", color="#ff7f0e"),
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

ax.set_xlabel("Time (s)")
ax.set_ylabel("Response c(t)")
ax.set_title(rf"Unit Step Response: Second-Order System ($\omega_n$ = {wn_step:.0f} rad/s)")
ax.legend(fontsize=9, loc="upper right")
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 3)
ax.set_ylim(0, 1.85)
fig.tight_layout()
save(fig, "ch04_step_response.png")

# --- 4.7 Root Locus: G(s) = K / [s(s+2)(s+5)] ---
K_values = np.linspace(0, 200, 5000)
roots_all = np.array([np.roots([1, 7, 10, K]) for K in K_values])

fig, ax = plt.subplots(figsize=(10, 8))

ax.axvspan(-12, 0, color="green", alpha=0.04)
ax.text(-5.5, 7.5, "Stable Region\n(LHP)", fontsize=11, color="green",
         ha="center", alpha=0.6, fontstyle="italic")
ax.text(2.5, 7.5, "Unstable\n(RHP)", fontsize=11, color="red",
         ha="center", alpha=0.5, fontstyle="italic")

ax.axvline(x=0, color="black", linewidth=1.0)
ax.axhline(y=0, color="black", linewidth=0.5)

for i in range(3):
    real_parts = roots_all[:, i].real
    imag_parts = roots_all[:, i].imag
    ax.plot(real_parts, imag_parts, "b.", markersize=0.5)

poles = [0, -2, -5]
for p in poles:
    ax.plot(p, 0, "kx", markersize=12, markeredgewidth=2.5, zorder=10)
ax.text(0.3, -0.5, "0", fontsize=10, color="black")
ax.text(-1.7, -0.7, "−2", fontsize=10, color="black")
ax.text(-4.7, -0.7, "−5", fontsize=10, color="black")

K_crit = 70
roots_crit = np.roots([1, 7, 10, K_crit])
for r in roots_crit:
    if abs(r.real) < 0.1:
        ax.plot(r.real, r.imag, "r*", markersize=15, zorder=10)

w_cross = np.sqrt(10)
ax.annotate(f"jω crossing at K = {K_crit}\nω = ±√10 ≈ ±{w_cross:.2f}",
             xy=(0, w_cross), xytext=(2, w_cross + 1.5),
             fontsize=9, color="red",
             arrowprops=dict(arrowstyle="->", color="red"),
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
ax.annotate("",
             xy=(0, -w_cross), xytext=(2, -w_cross - 1.5),
             arrowprops=dict(arrowstyle="->", color="red"))

s_break = (-14 + np.sqrt(196 - 120)) / 6
K_break = -(s_break**3 + 7 * s_break**2 + 10 * s_break)
ax.plot(s_break, 0, "gD", markersize=8, zorder=10)
ax.annotate(f"Breakaway\nσ = {s_break:.2f}, K = {K_break:.1f}",
             xy=(s_break, 0), xytext=(s_break - 1.5, 2.5),
             fontsize=9, color="green",
             arrowprops=dict(arrowstyle="->", color="green"),
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

ax.plot([], [], "kx", markersize=10, markeredgewidth=2.5, label="Open-loop poles")
ax.plot([], [], "r*", markersize=12, label=f"jω axis crossing (K = {K_crit})")
ax.plot([], [], "gD", markersize=8, label="Breakaway point")
ax.plot([], [], "b-", linewidth=2, label="Root locus")

ax.set_xlabel("Real Axis (σ)")
ax.set_ylabel("Imaginary Axis (jω)")
ax.set_title("Root Locus: G(s) = K / [s(s+2)(s+5)] (Example 4.7.1 plant)")
ax.legend(fontsize=9, loc="lower left")
ax.grid(True, alpha=0.3)
ax.set_xlim(-12, 6)
ax.set_ylim(-9, 9)
ax.set_aspect("equal")
fig.tight_layout()
save(fig, "ch04_root_locus.png")


# ============================================================
# Chapter 5: Embedded Systems
# ============================================================
print("Chapter 5: Embedded Systems")

# --- 5.4.2 SPI Mode 0 Timing Diagram ---
_byte_val_g = 0xA5
_bits_mosi_g = [(_byte_val_g >> (7 - i)) & 1 for i in range(8)]
_n_bits_g = 8
_t_per_bit_g = 1.0
_t_pre_g = 0.75
_t_total_g = _t_pre_g + _n_bits_g * _t_per_bit_g + 0.75
_t_g = np.linspace(0, _t_total_g, 2000)

_sclk_g = np.zeros_like(_t_g)
for _i_g in range(_n_bits_g):
    _ts_g = _t_pre_g + _i_g * _t_per_bit_g
    _tm_g = _ts_g + 0.5 * _t_per_bit_g
    _sclk_g[(_t_g >= _tm_g) & (_t_g < _ts_g + _t_per_bit_g)] = 1.0

_cs_g = np.where((_t_g >= _t_pre_g) & (_t_g < _t_pre_g + _n_bits_g * _t_per_bit_g), 0.0, 1.0)

_mosi_g = np.zeros_like(_t_g)
for _i_g, _b_g in enumerate(_bits_mosi_g):
    _ts_g = _t_pre_g + _i_g * _t_per_bit_g
    _mosi_g[(_t_g >= _ts_g) & (_t_g < _ts_g + _t_per_bit_g)] = float(_b_g)

_bits_miso_g = [(0x3C >> (7 - i)) & 1 for i in range(8)]
_miso_g = np.zeros_like(_t_g)
for _i_g, _b_g in enumerate(_bits_miso_g):
    _ts_g = _t_pre_g + _i_g * _t_per_bit_g
    _miso_g[(_t_g >= _ts_g) & (_t_g < _ts_g + _t_per_bit_g)] = float(_b_g)

_sig_colors_g = ["#2266CC", "#AA2222", "#228822", "#996600"]
_sig_labels_g = ["CS (active-low)", "SCLK", "MOSI (0xA5)", "MISO (0x3C)"]
_sig_waves_g  = [_cs_g, _sclk_g, _mosi_g, _miso_g]

fig, _axes_g = plt.subplots(4, 1, figsize=(12, 7), sharex=True)
for _ax_g, _lbl_g, _sig_g, _sc_g in zip(_axes_g, _sig_labels_g, _sig_waves_g, _sig_colors_g):
    _ax_g.plot(_t_g, _sig_g, color=_sc_g, linewidth=2)
    _ax_g.fill_between(_t_g, 0, _sig_g, alpha=0.12, color=_sc_g)
    _ax_g.set_ylabel(_lbl_g, fontsize=9, labelpad=4)
    _ax_g.set_ylim(-0.3, 1.4)
    _ax_g.set_yticks([0, 1])
    _ax_g.set_yticklabels(["Lo", "Hi"], fontsize=8)
    _ax_g.grid(True, alpha=0.2, axis="x")
    _ax_g.spines["top"].set_visible(False)
    _ax_g.spines["right"].set_visible(False)

_ax_mosi_g = _axes_g[2]
for _i_g, _b_g in enumerate(_bits_mosi_g):
    _xc_g = _t_pre_g + (_i_g + 0.5) * _t_per_bit_g
    _ax_mosi_g.text(_xc_g, 1.15, str(_b_g), ha="center", va="bottom",
                    fontsize=10, fontweight="bold", color=_sig_colors_g[2])

for _i_g in range(_n_bits_g):
    _tr_g = _t_pre_g + _i_g * _t_per_bit_g + 0.5 * _t_per_bit_g
    _axes_g[1].axvline(x=_tr_g, color="gray", linestyle=":", alpha=0.5, linewidth=0.8)
    _axes_g[2].axvline(x=_tr_g, color="gray", linestyle=":", alpha=0.5, linewidth=0.8)

_axes_g[-1].set_xlabel("Time (bit periods, 1 unit = 1 / f_SCLK)", fontsize=10)
_axes_g[0].set_title(
    "SPI Mode 0 Timing Diagram — 8-bit Transfer\n"
    "(MOSI: 0xA5 = 1010 0101, MISO: 0x3C = 0011 1100)",
    fontsize=11,
)
_axes_g[0].annotate(
    "", xy=(_t_pre_g + _n_bits_g * _t_per_bit_g, 0.5), xytext=(_t_pre_g, 0.5),
    arrowprops=dict(arrowstyle="<->", color="navy", lw=1.5),
)
_axes_g[0].text(_t_pre_g + _n_bits_g * 0.5 * _t_per_bit_g, 0.65,
                "8 clock cycles (active)", ha="center", fontsize=9, color="navy")
fig.tight_layout(h_pad=0.3)
save(fig, "ch05_spi_timing.png")

# --- 5.7.1 Sleep Mode Power Budget ---
_I_active_g = 15.0      # mA
_I_sleep_g  = 20.0      # μA
_t_active_g = 50.0      # ms
_C_mAh_g    = 1000.0
_T_wake_s_g  = np.linspace(1, 600, 1000)
_T_wake_ms_g = _T_wake_s_g * 1000
_t_sleep_ms_g = np.maximum(_T_wake_ms_g - _t_active_g, 0)
_I_avg_g = (_I_active_g * _t_active_g + (_I_sleep_g / 1000) * _t_sleep_ms_g) / _T_wake_ms_g
_life_yr_g  = (_C_mAh_g / _I_avg_g) / 8760

fig, (_ax_cur_g, _ax_life_g) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
# Current axis in μA with plain tick labels, matching the μA annotations
_ax_cur_g.semilogy(_T_wake_s_g, _I_avg_g * 1000, "b-", linewidth=2)
_ax_cur_g.axhline(y=_I_sleep_g, color="green", linestyle="--", alpha=0.6,
                  label=f"Sleep floor: {_I_sleep_g:.0f} μA")
for _Tex_g, _ccol_g, _clbl_g in [(60, "red", "60 s"), (5, "orange", "5 s")]:
    _tsl_g = _Tex_g * 1000 - _t_active_g
    _Iex_g = (_I_active_g * _t_active_g + (_I_sleep_g / 1000) * _tsl_g) / (_Tex_g * 1000)
    _ax_cur_g.plot(_Tex_g, _Iex_g * 1000, "o", color=_ccol_g, markersize=9, zorder=5)
    _ax_cur_g.annotate(
        f"T = {_Tex_g} s\nI_avg = {_Iex_g*1000:.1f} μA",
        xy=(_Tex_g, _Iex_g * 1000), xytext=(_Tex_g + 30, _Iex_g * 1000 * 2.2),
        fontsize=9, color=_ccol_g,
        arrowprops=dict(arrowstyle="->", color=_ccol_g),
    )
_ax_cur_g.set_ylabel("Average Current (μA)", fontsize=10)
_ax_cur_g.set_ylim(15, 1000)
_ax_cur_g.set_yticks([20, 50, 100, 200, 500, 1000])
_ax_cur_g.set_yticklabels(["20", "50", "100", "200", "500", "1000"])
_ax_cur_g.minorticks_off()
_ax_cur_g.set_title(
    "Battery-Powered Sensor: Average Current vs Wake Interval\n"
    f"(I_active = {_I_active_g} mA for {_t_active_g} ms, I_sleep = {_I_sleep_g} μA)",
    fontsize=11,
)
_ax_cur_g.legend(fontsize=9)
_ax_cur_g.grid(True, alpha=0.3, which="both")

_ax_life_g.plot(_T_wake_s_g, _life_yr_g, "r-", linewidth=2, label="Battery life")
for _Tex_g, _ccol_g, _clbl_g in [(60, "red", "60 s"), (5, "orange", "5 s")]:
    _tsl_g = _Tex_g * 1000 - _t_active_g
    _Iex_g = (_I_active_g * _t_active_g + (_I_sleep_g / 1000) * _tsl_g) / (_Tex_g * 1000)
    _lex_g = (_C_mAh_g / _Iex_g) / 8760
    _ax_life_g.plot(_Tex_g, _lex_g, "o", color=_ccol_g, markersize=9, zorder=5)
    _ax_life_g.annotate(
        f"T = {_Tex_g} s\n{_lex_g:.2f} yr",
        xy=(_Tex_g, _lex_g), xytext=(_Tex_g + 40, _lex_g * 0.55 + 0.2),
        fontsize=9, color=_ccol_g,
        arrowprops=dict(arrowstyle="->", color=_ccol_g),
    )
_ax_life_g.set_xlabel("Wake Interval (s)", fontsize=10)
_ax_life_g.set_ylabel("Battery Life (years)", fontsize=10)
_ax_life_g.set_title(f"Battery Life vs Wake Interval (C = {_C_mAh_g} mAh)", fontsize=11)
_ax_life_g.legend(fontsize=9)
_ax_life_g.grid(True, alpha=0.3)
_ax_life_g.set_xlim(0, 600)
_ax_life_g.set_ylim(0, 6.5)
fig.tight_layout()
save(fig, "ch05_sleep_power.png")

# --- 5.7.2 Low-Power Frequency Scaling ---
_I_high_g = 30.0    # mA at 168 MHz
_I_mid_g  =  8.0    # mA at 48 MHz
_I_stop_g =  0.020  # mA Stop mode
_f_compute_g = 0.10
_idle_frac_g = np.linspace(0, 0.90, 500)
_comm_frac_g = 1.0 - _f_compute_g - _idle_frac_g
_I_unopt_g = np.full_like(_idle_frac_g, _I_high_g)
_I_opt_g   = (_f_compute_g * _I_high_g
              + _comm_frac_g  * _I_mid_g
              + _idle_frac_g  * _I_stop_g)
_saving_g  = (_I_unopt_g - _I_opt_g) / _I_unopt_g * 100

fig, (_axc_g, _axs_g) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
_axc_g.plot(_idle_frac_g * 100, _I_unopt_g, "r-", linewidth=2,
            label="Unoptimized (always 168 MHz)")
_axc_g.plot(_idle_frac_g * 100, _I_opt_g,   "b-", linewidth=2,
            label="Optimized (freq scaling + Stop mode)")
_idle_ex_g = 0.70
_comm_ex_g = 1.0 - _f_compute_g - _idle_ex_g
_I_ex_g    = _f_compute_g * _I_high_g + _comm_ex_g * _I_mid_g + _idle_ex_g * _I_stop_g
_axc_g.plot(_idle_ex_g * 100, _I_ex_g, "bo", markersize=10, zorder=5)
_axc_g.annotate(
    f"Example 5.7.2\n70% idle → {_I_ex_g:.2f} mA\n(vs {_I_high_g:.0f} mA unoptimized)",
    xy=(_idle_ex_g * 100, _I_ex_g),
    xytext=(_idle_ex_g * 100 - 35, _I_ex_g + 6),
    fontsize=9, color="blue",
    arrowprops=dict(arrowstyle="->", color="blue"),
)
_axc_g.set_ylabel("Average Current (mA)", fontsize=10)
_axc_g.set_title(
    "IoT Device Average Current: Optimized vs Unoptimized\n"
    "(compute fixed at 10% @ 168 MHz, 30 mA; communication = 90% − idle @ 48 MHz, 8 mA; "
    "idle in Stop mode, 20 μA)",
    fontsize=10,
)
_axc_g.legend(fontsize=9)
_axc_g.grid(True, alpha=0.3)
_axc_g.set_ylim(0, 35)

_saving_ex_g = (_I_high_g - _I_ex_g) / _I_high_g * 100
_axs_g.plot(_idle_frac_g * 100, _saving_g, "g-", linewidth=2)
_axs_g.fill_between(_idle_frac_g * 100, _saving_g, alpha=0.15, color="green")
_axs_g.plot(_idle_ex_g * 100, _saving_ex_g, "go", markersize=10, zorder=5)
_axs_g.annotate(
    f"{_saving_ex_g:.1f}% saving at 70% idle",
    xy=(_idle_ex_g * 100, _saving_ex_g),
    xytext=(_idle_ex_g * 100 - 30, 68),
    fontsize=9, color="darkgreen",
    arrowprops=dict(arrowstyle="->", color="darkgreen"),
)
_axs_g.set_xlabel("Idle Fraction (%)", fontsize=10)
_axs_g.set_ylabel("Current Reduction (%)", fontsize=10)
_axs_g.set_title("Power Saving (%) from Frequency Scaling + Stop Mode", fontsize=11)
_axs_g.grid(True, alpha=0.3)
_axs_g.set_xlim(0, 90)
_axs_g.set_ylim(0, 100)
fig.tight_layout()
save(fig, "ch05_lowpower_opt.png")

# --- 5.1.3 Clock tree: HSE -> PLL (M/N/P) -> SYSCLK -> AHB/APB (Example 5.1.3) ---
fig, ax = plt.subplots(figsize=(14, 6.4))
_c1_blank(ax)
ax.set_aspect("auto")
_c5_src = dict(fc="#FFF0DD", ec="#E68A00")
_c5_pll = dict(fc="#DDEEFF", ec="#2266CC")
_c5_bus = dict(fc="#E8F5E8", ec="#33AA33")
_c5_tim = dict(fc="#F5E6F5", ec="#992299")
_c5_off = dict(fc="#F2F2F2", ec="#999999", tc="#777777")
_c5_y = 3.6
_c1_box(ax, 0.9, _c5_y, 1.5, 0.95, "HSE crystal\n8 MHz", fs=10, weight="bold", **_c5_src)
_c1_box(ax, 0.9, 1.5, 1.5, 0.8, "HSI RC\n16 MHz", fs=9, **_c5_off)
_c1_box(ax, 3.2, _c5_y, 1.2, 0.95, "÷M\nM = 8", fs=10, **_c5_pll)
_c1_box(ax, 5.5, _c5_y, 1.3, 0.95, "×N (VCO)\nN = 336", fs=10, **_c5_pll)
_c1_box(ax, 7.8, _c5_y, 1.2, 0.95, "÷P\nP = 2", fs=10, **_c5_pll)
_c1_box(ax, 7.8, 5.45, 1.2, 0.75, "÷Q\nQ = 7", fs=9, **_c5_off)
ax.add_patch(_c1p.FancyBboxPatch((2.45, 2.95), 6.1, 1.3, boxstyle="round,pad=0.05",
                                 facecolor="none", edgecolor="#2266CC",
                                 linewidth=1.2, linestyle="--"))
ax.text(4.3, 4.4, "Main PLL", ha="center", va="bottom", fontsize=10,
        color="#2266CC", fontweight="bold")
ax.add_patch(_c1p.Polygon([(9.3, 4.5), (9.8, 4.2), (9.8, 2.3), (9.3, 2.0)],
                          closed=True, facecolor="#FFFBE6", edgecolor="#996600",
                          linewidth=1.5, zorder=3))
ax.text(9.55, 3.25, "SW\nmux", ha="center", va="center", fontsize=8.5, zorder=4)
_c1_box(ax, 11.6, 3.25, 1.5, 0.95, "AHB ÷1\nHCLK", fs=10, **_c5_bus)
_c1_box(ax, 14.0, 4.95, 1.45, 0.85, "APB1 ÷4\nPCLK1", fs=10, **_c5_bus)
_c1_box(ax, 14.0, 1.55, 1.45, 0.85, "APB2 ÷2\nPCLK2", fs=10, **_c5_bus)
_c1_box(ax, 16.1, 5.95, 1.45, 0.75, "APB1 timers\n×2", fs=9, **_c5_tim)
_c1_box(ax, 16.1, 0.55, 1.45, 0.75, "APB2 timers\n×2", fs=9, **_c5_tim)
_c1_arrow(ax, (1.65, _c5_y), (2.6, _c5_y))
_c1_arrow(ax, (3.8, _c5_y), (4.85, _c5_y))
_c1_arrow(ax, (6.15, _c5_y), (7.2, _c5_y))
_c1_arrow(ax, (8.4, _c5_y), (9.3, _c5_y))
_c1_wire(ax, [(6.6, _c5_y), (6.6, 5.45)], color="#999999", lw=1.2)
_c1_arrow(ax, (6.6, 5.45), (7.2, 5.45), color="#999999", lw=1.2)
_c1_arrow(ax, (8.4, 5.45), (9.0, 5.45), color="#999999", lw=1.2)
ax.text(9.05, 5.45, " 48 MHz (USB OTG, SDIO, RNG)", ha="left", va="center",
        fontsize=8.5, color="#777777")
_c1_wire(ax, [(1.65, 1.5), (9.0, 1.5), (9.0, 2.5)], color="#999999", lw=1.2)
_c1_arrow(ax, (9.0, 2.5), (9.3, 2.5), color="#999999", lw=1.2)
_c1_arrow(ax, (9.8, 3.25), (10.85, 3.25))
_c1_wire(ax, [(12.35, 3.25), (12.85, 3.25), (12.85, 4.95)])
_c1_arrow(ax, (12.85, 4.95), (13.27, 4.95))
_c1_wire(ax, [(12.85, 3.25), (12.85, 1.55)])
_c1_arrow(ax, (12.85, 1.55), (13.27, 1.55))
_c1_wire(ax, [(14.72, 4.95), (15.0, 4.95), (15.0, 5.95)])
_c1_arrow(ax, (15.0, 5.95), (15.37, 5.95))
_c1_wire(ax, [(14.72, 1.55), (15.0, 1.55), (15.0, 0.55)])
_c1_arrow(ax, (15.0, 0.55), (15.37, 0.55))
_c5_lbl = dict(ha="center", va="bottom", fontsize=9.5, fontweight="bold")
ax.text(2.12, _c5_y + 0.1, "8 MHz", **_c5_lbl)
ax.text(4.32, _c5_y + 0.1, "1 MHz", **_c5_lbl)
ax.text(6.95, _c5_y + 0.1, "336 MHz", **_c5_lbl)
ax.text(8.85, _c5_y + 0.1, "168", **_c5_lbl)
ax.text(10.32, 3.35, "SYSCLK\n168 MHz", **_c5_lbl)
_c5_lim = dict(ha="center", va="top", fontsize=8, color="#555555")
ax.text(4.32, 2.75, "PLL input: limit 1–2 MHz ✓", **_c5_lim)
ax.text(6.95, 2.75, "VCO: limit 100–432 MHz ✓", **_c5_lim)
ax.text(10.32, 4.0, "(≤ 168 MHz ✓)", ha="center", va="bottom", fontsize=8, color="#555555")
ax.text(11.6, 2.65, "168 MHz (CPU, DMA, memory,\nAHB peripherals)", **_c5_lim)
ax.text(14.0, 4.45, "42 MHz (≤ 42 ✓)", **_c5_lim)
ax.text(14.0, 1.05, "84 MHz (≤ 84 ✓)", **_c5_lim)
ax.text(16.95, 5.95, "84 MHz", ha="left", va="center", fontsize=10,
        fontweight="bold", color="#992299")
ax.text(16.95, 0.55, "168 MHz", ha="left", va="center", fontsize=10,
        fontweight="bold", color="#992299")
ax.text(16.1, 6.45, "APB prescaler ≠ 1, so timer clock = 2 × PCLK\n(APB1 timers: 11.9 ns per tick)",
        ha="center", va="bottom", fontsize=8, color="#992299")
ax.text(0.1, 6.55, "f$_{SYSCLK}$ = (f$_{HSE}$ / M) × N / P = (8 / 8) × 336 / 2 = 168 MHz",
        ha="left", va="center", fontsize=11)
ax.text(0.9, 0.95, "(alternative SYSCLK\nsource, unused here)", ha="center",
        va="top", fontsize=8, color="#777777")
ax.set_xlim(0, 18.0)
ax.set_ylim(-0.1, 7.0)
ax.set_title("STM32F4 Clock Tree for Example 5.1.3: 8 MHz HSE → PLL → 168 MHz SYSCLK",
             fontsize=12)
fig.tight_layout()
save(fig, "ch05_clock_tree.png")

# --- 5.3.2 Timer counter sawtooth, compare value and PWM output (Example 5.3.2) ---
_c5_t = np.arange(0, 3000)                 # μs, 1 μs per tick (72 MHz / 72)
_c5_cnt = _c5_t % 1000                     # ARR = 999
_c5_pwm = (_c5_cnt < 600).astype(float)    # PWM mode 1: high while CNT < CCR
fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(12, 6.6), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.6, 1]))
ax_a.plot(_c5_t, _c5_cnt, color="#2266CC", linewidth=2, label="Counter CNT")
ax_a.axhline(999, color="#AA2222", linestyle="--", linewidth=1.3,
             label="ARR = 999 (period 1000 ticks)")
ax_a.axhline(600, color="#E68A00", linestyle="-.", linewidth=1.6,
             label="CCR = 600 (compare value)")
for _k in range(3):
    ax_a.plot(_k * 1000 + 600, 600, "o", color="#E68A00", markersize=7, zorder=5)
ax_a.set_ylabel("Counter value (ticks)")
ax_a.set_ylim(-60, 1250)
ax_a.set_yticks([0, 200, 400, 600, 800, 999])
ax_a.legend(fontsize=9, loc="upper right", ncol=3)
ax_a.grid(True, alpha=0.3)
ax_a.set_title("Timer PWM, Example 5.3.2: 72 MHz / 72 = 1 MHz tick, ARR = 999 → 1 kHz, "
               "CCR = 600 → 60% duty", fontsize=11)
ax_a.text(1300, 300, "counter resets to 0\nafter ARR (update event)",
          fontsize=9, color="#2266CC", ha="left")
ax_a.annotate("", xy=(1000, 120), xytext=(1290, 330),
              arrowprops=dict(arrowstyle="->", color="#2266CC"))
ax_b.plot(_c5_t, _c5_pwm, color="#228822", linewidth=2, drawstyle="steps-post")
ax_b.fill_between(_c5_t, 0, _c5_pwm, step="post", alpha=0.12, color="#228822")
ax_b.set_ylim(-0.35, 1.6)
ax_b.set_yticks([0, 1])
ax_b.set_yticklabels(["Low", "High"])
ax_b.set_ylabel("PWM output")
ax_b.grid(True, alpha=0.2, axis="x")
for _x0, _x1, _txt in [(0, 600, "high 600 μs\n(CNT 0–599)"),
                       (600, 1000, "low 400 μs\n(CNT 600–999)")]:
    ax_b.annotate("", xy=(_x0, 1.22), xytext=(_x1, 1.22),
                  arrowprops=dict(arrowstyle="<->", color="black", lw=1.1))
    ax_b.text((_x0 + _x1) / 2, 1.27, _txt, ha="center", va="bottom", fontsize=8.5)
ax_b.annotate("", xy=(1000, -0.2), xytext=(2000, -0.2),
              arrowprops=dict(arrowstyle="<->", color="#AA2222", lw=1.1))
ax_b.text(1500, -0.15, "period 1 ms (1 kHz)", ha="center", va="bottom",
          fontsize=9, color="#AA2222")
for _k in range(4):
    ax_a.axvline(_k * 1000, color="gray", linestyle=":", linewidth=0.8)
    ax_b.axvline(_k * 1000, color="gray", linestyle=":", linewidth=0.8)
ax_b.set_xlabel("Time (μs)")
ax_b.set_xlim(0, 3000)
fig.tight_layout()
save(fig, "ch05_timer_pwm.png")


def _c5_bitwave(ax, bits, y0=0.0, amp=1.0, color="#2266CC", lw=2.0, w=1.0,
                x0=0.0, edge=0.06):
    """Draw a digital trace from per-slot logic levels (with short slanted edges)."""
    xs, ys = [x0], [y0 + amp * bits[0]]
    for i, b in enumerate(bits):
        if i > 0 and b != bits[i - 1]:
            xs.append(x0 + i * w + edge)
            ys.append(y0 + amp * b)
        xs.append(x0 + (i + 1) * w)
        ys.append(y0 + amp * b)
    ax.plot(xs, ys, color=color, linewidth=lw, solid_joinstyle="miter")


# --- 5.4.1 UART 8N1 frame (Example 5.4.1) ---
_c5_byte = 0x41                              # 'A' = 0100 0001
_c5_data = [(_c5_byte >> i) & 1 for i in range(8)]   # LSB first on the wire
_c5_par = sum(_c5_data) % 2                  # even parity: 0 (two 1s)
_c5_tb = 1e6 / 115200                        # 8.68 μs per bit
fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(13, 6.8))
for ax, bits, names, title, eff in [
        (ax_a, [1, 1, 0] + _c5_data + [1, 1, 1],
         ["idle", "idle", "Start"] + [f"D{i}" for i in range(8)] + ["Stop", "idle", "idle"],
         "(a) 8N1: 1 start + 8 data + 1 stop = 10 bit times = 86.8 μs per byte",
         "8 data bits / 10 bit times = 80% of the baud rate"),
        (ax_b, [1, 1, 0] + _c5_data + [_c5_par, 1, 1, 1],
         ["idle", "idle", "Start"] + [f"D{i}" for i in range(8)] + ["P", "Stop", "idle", "idle"],
         "(b) 8E1: even parity adds a bit, 11 bit times = 95.5 μs per byte",
         "8 data bits / 11 bit times = 72.7% of the baud rate")]:
    _c1_blank(ax)
    ax.set_aspect("auto")
    n = len(bits)
    _c5_bitwave(ax, bits, color="#2266CC", lw=2.2)
    for i, (b, nm) in enumerate(zip(bits, names)):
        if nm == "idle":
            fc = "#F2F2F2"
        elif nm in ("Start", "Stop"):
            fc = "#FFF0DD"
        elif nm == "P":
            fc = "#F5E6F5"
        else:
            fc = "#DDEEFF"
        ax.add_patch(_c1p.Rectangle((i, -0.75), 1, 0.45, facecolor=fc,
                                    edgecolor="#999999", linewidth=0.8))
        ax.text(i + 0.5, -0.525, nm, ha="center", va="center", fontsize=8.5)
        if nm != "idle":
            ax.text(i + 0.5, 1.12, str(b), ha="center", va="bottom", fontsize=10,
                    fontweight="bold", color="#2266CC")
        ax.plot([i, i], [-0.3, 1.05], color="gray", linestyle=":", linewidth=0.6)
    ax.plot([n, n], [-0.3, 1.05], color="gray", linestyle=":", linewidth=0.6)
    fs = 2
    fe = names.index("Stop") + 1
    ax.annotate("", xy=(fs, 1.55), xytext=(fe, 1.55),
                arrowprops=dict(arrowstyle="<->", color="black", lw=1.1))
    ax.text((fs + fe) / 2, 1.62, eff, ha="center", va="bottom", fontsize=9.5)
    ax.annotate("", xy=(3, -0.95), xytext=(11, -0.95),
                arrowprops=dict(arrowstyle="<->", color="#2266CC", lw=1.0))
    ax.text(7, -1.0, "0x41 ('A') = 0100 0001, sent LSB first (D0 … D7)",
            ha="center", va="top", fontsize=9, color="#2266CC")
    ax.text(-0.15, 1.0, "1 (mark)", ha="right", va="center", fontsize=8.5)
    ax.text(-0.15, 0.0, "0 (space)", ha="right", va="center", fontsize=8.5)
    ax.set_xlim(-1.6, 17.2)
    ax.set_ylim(-1.45, 2.05)
    ax.set_title(title, fontsize=11, loc="left")
fig.suptitle(f"UART Frame at 115200 Baud (1 bit time = {_c5_tb:.2f} μs), "
             "Example 5.4.1", fontsize=12)
fig.tight_layout()
save(fig, "ch05_uart_frame.png")

# --- 5.4.3 I2C write-register-then-read-2-bytes from 0x48 (Example 5.4.3) ---
def _c5_i2c_slots(fields):
    """fields: list of (kind, bits, driver, label). Returns per-slot list."""
    slots = []
    for kind, bits, drv, lbl in fields:
        if kind in ("S", "Sr", "P"):
            slots.append((kind, None, "m", lbl))
        else:
            for b in bits:
                slots.append(("bit", b, drv, lbl))
    return slots


def _c5_byte_bits(v):
    return [(v >> (7 - i)) & 1 for i in range(8)]   # I2C sends MSB first


_c5_wr = [("S", None, "m", "START"),
          ("d", _c5_byte_bits(0x90), "m", "0x48 + W (0x90)"),
          ("d", [0], "s", "ACK"),
          ("d", _c5_byte_bits(0x00), "m", "register 0x00"),
          ("d", [0], "s", "ACK")]
_c5_rd = [("Sr", None, "m", "Sr"),
          ("d", _c5_byte_bits(0x91), "m", "0x48 + R (0x91)"),
          ("d", [0], "s", "ACK"),
          ("d", _c5_byte_bits(0x19), "s", "data MSB (0x19)"),
          ("d", [0], "m", "ACK"),
          ("d", _c5_byte_bits(0x00), "s", "data LSB (0x00)"),
          ("d", [1], "m", "NACK"),
          ("P", None, "m", "STOP")]


def _c5_draw_i2c(ax, fields, title, first_sda=1, first_scl=1):
    slots = _c5_i2c_slots(fields)
    n = len(slots)
    ys_scl, ys_sda = 2.2, 0.4
    scl_x, scl_y, sda_x, sda_y = [0], [first_scl], [0], [first_sda]
    prev = first_sda
    for i, (kind, b, drv, lbl) in enumerate(slots):
        x = float(i)
        if kind == "S":          # SDA falls while SCL is high
            scl_x += [x + 0.85, x + 0.9, x + 1.0]; scl_y += [1, 0, 0]
            sda_x += [x + 0.4, x + 0.45, x + 1.0]; sda_y += [1, 0, 0]
            prev = 0
        elif kind == "Sr":       # SDA released high during SCL low, then START
            scl_x += [x + 0.25, x + 0.3, x + 0.85, x + 0.9, x + 1.0]
            scl_y += [0, 1, 1, 0, 0]
            sda_x += [x + 0.1, x + 0.15, x + 0.55, x + 0.6, x + 1.0]
            sda_y += [prev, 1, 1, 0, 0]
            prev = 0
        elif kind == "P":        # SDA low, SCL rises, then SDA rises while SCL high
            scl_x += [x + 0.25, x + 0.3, x + 1.0]; scl_y += [0, 1, 1]
            sda_x += [x + 0.1, x + 0.15, x + 0.55, x + 0.6, x + 1.0]
            sda_y += [prev, 0, 0, 1, 1]
            prev = 1
        else:                    # data bit: SDA changes while SCL low, sampled while high
            scl_x += [x + 0.45, x + 0.5, x + 0.9, x + 0.95, x + 1.0]
            scl_y += [0, 1, 1, 0, 0]
            sda_x += [x + 0.1, x + 0.15, x + 1.0]
            sda_y += [prev, b, b]
            prev = b
            col = "#2266CC" if drv == "m" else "#AA2222"
            ax.add_patch(_c1p.Rectangle((x + 0.1, ys_sda - 0.15), 0.85, 1.3,
                                        facecolor="#DDEEFF" if drv == "m" else "#FBE0E0",
                                        edgecolor="none", alpha=0.6, zorder=0))
            ax.text(x + 0.55, ys_sda + 1.22, str(b), ha="center", va="bottom",
                    fontsize=8, color=col, fontweight="bold")
    ax.plot(scl_x, [ys_scl + v for v in scl_y], color="black", linewidth=1.8)
    ax.plot(sda_x, [ys_sda + v for v in sda_y], color="#228822", linewidth=1.8)
    ax.text(-0.3, ys_scl + 0.5, "SCL", ha="right", va="center", fontsize=10,
            fontweight="bold")
    ax.text(-0.3, ys_sda + 0.5, "SDA", ha="right", va="center", fontsize=10,
            fontweight="bold", color="#228822")
    # field brackets
    i = 0
    for kind, bits, drv, lbl in fields:
        w = 1 if bits is None else len(bits)
        col = "#2266CC" if drv == "m" else "#AA2222"
        ax.plot([i + 0.05, i + w - 0.05], [-0.15, -0.15], color=col, linewidth=2.5)
        rot = 90 if w == 1 else 0
        ax.text(i + w / 2, -0.3, lbl, ha="center", va="top", fontsize=8.5,
                rotation=rot, color=col)
        i += w
    ax.set_xlim(-1.4, n + 0.3)
    ax.set_ylim(-1.6, 3.6)
    ax.set_title(title, fontsize=11, loc="left")
    return n


fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(14, 7.6),
                                 gridspec_kw=dict(width_ratios=[1]))
for ax in (ax_a, ax_b):
    _c1_blank(ax)
    ax.set_aspect("auto")
_n_wr = _c5_draw_i2c(ax_a, _c5_wr, "(a) Write the register pointer: START + address/W + ACK + "
                     "register + ACK = 19 bit periods")
_n_rd = _c5_draw_i2c(ax_b, _c5_rd, "(b) Repeated START and read 2 bytes: Sr + address/R + ACK + "
                     "2 × (data + ACK/NACK) + STOP = 29 bit periods", first_sda=0,
                     first_scl=0)
ax_a.set_xlim(-1.4, _n_rd + 0.3)
ax_a.legend(handles=[Patch(facecolor="#DDEEFF", edgecolor="#2266CC",
                           label="driven by master (MCU)"),
                     Patch(facecolor="#FBE0E0", edgecolor="#AA2222",
                           label="driven by slave (sensor at 0x48)")],
            loc="center right", fontsize=9, frameon=True)
ax_b.text(_n_rd / 2, -1.45, f"Total = {_n_wr} + {_n_rd} = {_n_wr + _n_rd} bit periods; "
          f"at 400 kHz (2.5 μs each) = {(_n_wr + _n_rd) * 2.5:.0f} μs.  "
          "Bytes are sent MSB first; data bytes 0x19 0x00 are example values.",
          ha="center", va="center", fontsize=9.5)
fig.suptitle("I2C Register Read of a 2-Byte Value from Address 0x48 (Fast Mode, 400 kHz), "
             "Example 5.4.3", fontsize=12)
fig.tight_layout()
save(fig, "ch05_i2c_read.png")
assert (_n_wr, _n_rd) == (19, 29)

# --- 5.4.4 CAN 2.0A data frame fields and CANH/CANL levels (Example 5.4.4) ---
_c5_fields = [("SOF", 1, "#FFF0DD", "#E68A00"), ("Identifier", 11, "#DDEEFF", "#2266CC"),
              ("RTR", 1, "#DDEEFF", "#2266CC"), ("IDE", 1, "#F5E6F5", "#992299"),
              ("r0", 1, "#F5E6F5", "#992299"), ("DLC", 4, "#F5E6F5", "#992299"),
              ("Data field (8 bytes)", 64, "#E8F5E8", "#33AA33"),
              ("CRC", 15, "#FFFBE6", "#996600"), ("CRC del", 1, "#F2F2F2", "#777777"),
              ("ACK", 1, "#F2F2F2", "#777777"), ("ACK del", 1, "#F2F2F2", "#777777"),
              ("EOF", 7, "#F2F2F2", "#777777"), ("IFS", 3, "#F2F2F2", "#777777")]
assert sum(w for _, w, _, _ in _c5_fields) == 111
fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(14, 8.2),
                                 gridspec_kw=dict(height_ratios=[1.0, 1.25]))
_c1_blank(ax_a)
ax_a.set_aspect("auto")
_c5_lblpos = {"SOF": (0.5, 1.3), "RTR": (10.0, 1.3), "IDE": (14.0, 1.75),
              "r0": (17.5, 1.3), "DLC": (21.5, 1.75), "CRC del": (92.5, 1.3),
              "ACK": (97.5, 1.75), "ACK del": (102.0, 1.3), "EOF": (106.5, 1.75),
              "IFS": (110.5, 1.3)}
_x = 0
for _i, (nm, w, fc, ec) in enumerate(_c5_fields):
    ax_a.add_patch(_c1p.Rectangle((_x, 0), w, 1, facecolor=fc, edgecolor=ec,
                                  linewidth=1.2))
    if w >= 11:
        ax_a.text(_x + w / 2, 0.5, f"{nm}\n{w} bits", ha="center", va="center",
                  fontsize=9.5)
    else:
        _lx, _yl = _c5_lblpos[nm]
        ax_a.plot([_x + w / 2, _lx], [1.0, _yl - 0.03], color=ec, linewidth=0.8)
        ax_a.text(_lx, _yl, f"{nm} {w}", ha="center", va="bottom",
                  fontsize=8.5, color="black")
    _x += w
ax_a.annotate("", xy=(0, -0.35), xytext=(98, -0.35),
              arrowprops=dict(arrowstyle="<->", color="#AA2222", lw=1.2))
ax_a.text(49, -0.45, "bit-stuffed region: SOF through CRC = 1 + 11 + 1 + 6 + 64 + 15 = "
          "98 bits;  worst case ⌊(34 + 8·8 − 1)/4⌋ = 24 stuff bits",
          ha="center", va="top", fontsize=9.5, color="#AA2222")
ax_a.annotate("", xy=(98, -0.35), xytext=(111, -0.35),
              arrowprops=dict(arrowstyle="<->", color="#777777", lw=1.0))
ax_a.text(104.5, -0.45, "fixed form,\nnot stuffed", ha="center", va="top",
          fontsize=8.5, color="#777777")
ax_a.text(55.5, -1.25, "111 bits unstuffed + 24 = 135 bits worst case  →  "
          "500,000 / 135 = 3,704 frames/s × 64 data bits ≈ 237 kbps (47% of the bit rate)",
          ha="center", va="top", fontsize=10, fontweight="bold")
ax_a.text(14.0, 2.3, "control field (6 bits) = IDE + r0 + DLC", ha="left",
          va="bottom", fontsize=8.5, color="#992299")
ax_a.set_xlim(-1, 112)
ax_a.set_ylim(-1.9, 2.75)
ax_a.set_title("(a) CAN 2.0A (11-bit ID) data frame with 8 data bytes, field widths in bits",
               fontsize=11, loc="left")

# (b) bus levels for the start of a frame with ID 0x05A: SOF + four 0 ID bits = five
# dominant bits, so the transmitter inserts a recessive stuff bit.
_c5_id = [(0x05A >> (10 - i)) & 1 for i in range(11)]       # MSB first
_c5_seq = [(1, "idle"), (1, "idle"), (0, "SOF")]
_c5_run, _c5_last = 1, 0
for _k, _b in enumerate(_c5_id):
    _c5_seq.append((_b, f"ID{10 - _k}"))
    _c5_run = _c5_run + 1 if _b == _c5_last else 1
    _c5_last = _b
    if _c5_run == 5:
        _c5_seq.append((1 - _b, "stuff"))
        _c5_last, _c5_run = 1 - _b, 1
_c5_seq.append((0, "RTR"))
_c5_lv = [b for b, _ in _c5_seq]
_c5_canh = [2.5 if b else 3.5 for b in _c5_lv]
_c5_canl = [2.5 if b else 1.5 for b in _c5_lv]
_c5_x = np.arange(len(_c5_lv) + 1) * 2.0                       # 2 μs per bit at 500 kbps
ax_b.step(_c5_x, _c5_canh + [_c5_canh[-1]], where="post", color="#AA2222",
          linewidth=2, label="CANH")
ax_b.step(_c5_x, _c5_canl + [_c5_canl[-1]], where="post", color="#2266CC",
          linewidth=2, label="CANL")
for _k, (_b, _nm) in enumerate(_c5_seq):
    _xc = _c5_x[_k] + 1.0
    ax_b.text(_xc, 4.05, "rec" if _b else "dom", ha="center", va="bottom",
              fontsize=7.5, color="#555555")
    _col = "#AA2222" if _nm == "stuff" else "black"
    ax_b.text(_xc, 0.95, _nm, ha="center", va="top", fontsize=8, color=_col,
              rotation=90, fontweight="bold" if _nm == "stuff" else "normal")
    if _nm == "stuff":
        ax_b.axvspan(_c5_x[_k], _c5_x[_k + 1], color="#FBE0E0", alpha=0.8, zorder=0)
    ax_b.axvline(_c5_x[_k], color="gray", linestyle=":", linewidth=0.6)
ax_b.text(_c5_x[-1] + 0.6, 3.5, "dominant (0):\nCANH 3.5 V, CANL 1.5 V\nV$_{diff}$ = 2 V",
          ha="left", va="center", fontsize=9)
ax_b.text(_c5_x[-1] + 0.6, 2.5, "recessive (1):\nCANH = CANL = 2.5 V\nV$_{diff}$ = 0 V",
          ha="left", va="center", fontsize=9)
ax_b.set_xlim(0, _c5_x[-1] + 9)
ax_b.set_ylim(-0.05, 4.5)
ax_b.set_yticks([1.5, 2.5, 3.5])
ax_b.set_ylabel("Bus voltage (V)")
ax_b.set_xlabel("Time (μs), 2 μs per bit at 500 kbps")
ax_b.legend(loc="lower right", fontsize=9)
ax_b.spines["top"].set_visible(False)
ax_b.spines["right"].set_visible(False)
ax_b.set_title("(b) CANH/CANL at the start of a frame with ID 0x05A: SOF plus four 0 bits "
               "make five dominant bits, so a recessive stuff bit follows",
               fontsize=11, loc="left")
fig.suptitle("CAN Standard Frame and Differential Bus Levels, Example 5.4.4", fontsize=12)
fig.tight_layout()
save(fig, "ch05_can_frame.png")

# --- 5.5 NVIC preemption and tail-chaining timeline (Problem 5.5.1 scenario) ---
_c5_lvls = {"Thread (main)": 0, "SPI (pri 3)": 1, "ADC (pri 2)": 2,
            "UART (pri 1)": 3, "Timer (pri 0)": 4}
_c5_cols = {0: "#999999", 1: "#996600", 2: "#33AA33", 3: "#2266CC", 4: "#AA2222"}
# (level, start, length, kind, label); kind: run / ovh
_c5_seg = []
_t = 0
for lvl, n, kind, lbl in [(4, 12, "ovh", "stack\n12"), (4, 50, "run", "Timer ISR 50"),
                          (3, 6, "ovh", "tail\n6"), (3, 80, "run", "UART ISR 80"),
                          (2, 6, "ovh", "tail\n6"), (2, 120, "run", "ADC ISR 120"),
                          (1, 12, "ovh", "unstack\n12"), (1, 40, "run", "SPI rest 40"),
                          (0, 12, "ovh", "unstack\n12")]:
    _c5_seg.append((lvl, _t, n, kind, lbl))
    _t += n
assert _t == 338
fig, ax = plt.subplots(figsize=(13, 5.6))
ax.barh(0, 28, left=-40, height=0.55, color="#DDDDDD", edgecolor="#999999")
ax.text(-26, 0, "main", ha="center", va="center", fontsize=8.5)
ax.barh(1, 12, left=-12, height=0.55, color="#FFF0DD", edgecolor="#996600")
ax.text(-6, 1.4, "SPI ISR entered;\npreempted at its\nfirst instruction\n(worst case)", ha="center",
        va="bottom", fontsize=8)
for lvl, s, n, kind, lbl in _c5_seg:
    c = _c5_cols[lvl]
    if kind == "run":
        ax.barh(lvl, n, left=s, height=0.55, color=c, alpha=0.85, edgecolor="black",
                linewidth=0.8)
        ax.text(s + n / 2, lvl, lbl, ha="center", va="center", fontsize=9,
                color="white", fontweight="bold")
    else:
        ax.barh(lvl, n, left=s, height=0.55, color="white", edgecolor=c,
                hatch="////", linewidth=1.0)
        ax.text(s + n / 2, lvl + 0.36, lbl, ha="center", va="bottom", fontsize=7.5,
                color=c)
ax.barh(0, 30, left=338, height=0.55, color="#DDDDDD", edgecolor="#999999")
ax.text(353, 0, "main", ha="center", va="center", fontsize=8.5)
ax.axvline(0, color="black", linestyle="--", linewidth=1.0)
ax.text(2, 4.95, "Timer, UART and ADC requests arrive together", ha="left",
        va="bottom", fontsize=8.5)
ax.axvline(338, color="black", linestyle="--", linewidth=1.0)
ax.text(336, 4.6, "all done: 338 cycles\n= 4.69 μs at 72 MHz", ha="right",
        va="bottom", fontsize=8.5)
ax.set_yticks(list(_c5_lvls.values()))
ax.set_yticklabels(list(_c5_lvls.keys()))
ax.set_ylim(-0.6, 5.5)
ax.set_xlim(-45, 375)
ax.set_xlabel("CPU cycles from the simultaneous interrupt requests")
ax.set_ylabel("Execution priority (higher = more urgent)")
ax.grid(True, alpha=0.25, axis="x")
ax.legend(handles=[Patch(facecolor="white", edgecolor="black", hatch="////",
                         label="hardware stacking / tail-chain / unstacking"),
                   Patch(facecolor="#777777", label="ISR code")],
          loc="upper center", fontsize=8.5, ncol=2, bbox_to_anchor=(0.5, -0.17))
ax.set_title("Cortex-M NVIC Preemption and Tail-Chaining: SPI ISR (lowest) Preempted by "
             "Timer → UART → ADC", fontsize=11)
fig.tight_layout()
save(fig, "ch05_nvic_preemption.png")


# --- 5.6 RTOS fixed-priority schedule (Example 5.6) and priority inversion ---
def _c5_schedule(tasks, t_end, dt):
    """Preemptive fixed-priority schedule; tasks = [(name, prio, period, wcet)]."""
    rem = {n: 0.0 for n, *_ in tasks}
    out = []
    n_steps = int(round(t_end / dt))
    for k in range(n_steps):
        t = k * dt
        for n, p, T, C in tasks:
            if abs((t / T) - round(t / T)) < 1e-9:
                rem[n] += C
        ready = [(p, n) for n, p, T, C in tasks if rem[n] > 1e-9]
        if ready:
            p, n = max(ready)
            rem[n] -= dt
            out.append((t, n))
        else:
            out.append((t, "Idle"))
    return out


_c5_tasks = [("Control loop", 3, 1.0, 0.2), ("Sensor read", 2, 10.0, 0.5),
             ("Display update", 1, 100.0, 5.0)]
_c5_sched = _c5_schedule(_c5_tasks, 20.0, 0.01)
_c5_rows = {"Control loop": 3, "Sensor read": 2, "Display update": 1, "Idle": 0}
_c5_tcol = {"Control loop": "#AA2222", "Sensor read": "#2266CC",
            "Display update": "#33AA33", "Idle": "#CCCCCC"}
fig = plt.figure(figsize=(13, 9.4))
_gs = fig.add_gridspec(3, 1, height_ratios=[1.6, 1, 1], hspace=0.7, top=0.91)
ax_a = fig.add_subplot(_gs[0])
_runs = []
for t, n in _c5_sched:
    if _runs and _runs[-1][0] == n and abs(_runs[-1][1] + _runs[-1][2] - t) < 1e-6:
        _runs[-1][2] += 0.01
    else:
        _runs.append([n, t, 0.01])
for n, s, w in _runs:
    ax_a.barh(_c5_rows[n], w, left=s, height=0.6, color=_c5_tcol[n],
              edgecolor="black" if n != "Idle" else "none", linewidth=0.5)
_c5_done = max(s + w for n, s, w in _runs if n == "Display update")
for _k in range(21):
    ax_a.plot([_k, _k], [3.35, 3.55], color="#AA2222", linewidth=1)
for _k in (0, 10, 20):
    ax_a.annotate("", xy=(_k, 2.33), xytext=(_k, 2.65),
                  arrowprops=dict(arrowstyle="->", color="#2266CC", lw=1.2))
ax_a.annotate(f"display finishes at {_c5_done:.1f} ms after being preempted every 1 ms",
              xy=(_c5_done, 1.0), xytext=(_c5_done + 0.8, 1.0), fontsize=8.5, va="center",
              color="#33AA33", arrowprops=dict(arrowstyle="->", color="#33AA33"))
ax_a.set_yticks(list(_c5_rows.values()))
ax_a.set_yticklabels([f"{k} (pri {v})" if k != "Idle" else "Idle task"
                      for k, v in _c5_rows.items()], fontsize=9)
ax_a.set_xlim(0, 20)
ax_a.set_ylim(-0.6, 3.9)
ax_a.set_xticks(range(0, 21, 1))
ax_a.set_xlabel("Time (ms)")
ax_a.grid(True, alpha=0.25, axis="x")
ax_a.set_title("(a) Example 5.6, first 20 ms with all tasks released at t = 0: control 200 μs every 1 ms, "
               "sensor 500 μs every 10 ms,\ndisplay 5 ms every 100 ms;  U = 20% + 5% + 5% = 30%",
               fontsize=10, loc="left")


def _c5_inv_panel(ax, segs, title, note):
    rows = {"Task A (pri 3)": 2, "Task B (pri 2)": 1, "Task C (pri 1)": 0}
    cols = {"Task A (pri 3)": "#AA2222", "Task B (pri 2)": "#2266CC",
            "Task C (pri 1)": "#996600"}
    for task, s, w, txt, hatch in segs:
        ax.barh(rows[task], w, left=s, height=0.6, color=cols[task] if not hatch else "white",
                edgecolor=cols[task], hatch=hatch, linewidth=1.0, alpha=0.9)
        if txt:
            ax.text(s + w / 2, rows[task], txt, ha="center", va="center", fontsize=8.5,
                    color="white" if not hatch else cols[task], fontweight="bold",
                    bbox=None if not hatch else dict(facecolor="white", edgecolor="none",
                                                     pad=1.5))
    ax.set_yticks(list(rows.values()))
    ax.set_yticklabels(list(rows.keys()), fontsize=9)
    ax.set_xlim(-0.5, 15.5)
    ax.set_ylim(-0.6, 2.7)
    ax.grid(True, alpha=0.25, axis="x")
    ax.set_xlabel("Time (ms)")
    ax.set_title(title, fontsize=10, loc="left")
    ax.text(15.3, 2.45, note, ha="right", va="center", fontsize=9, fontweight="bold")


ax_b = fig.add_subplot(_gs[1])
_c5_inv_panel(ax_b, [("Task C (pri 1)", -0.5, 0.5, "", None),
                     ("Task A (pri 3)", 0.0, 12.0, "blocked on mutex held by C", "///"),
                     ("Task B (pri 2)", 0.0, 10.0, "B runs 10 ms (does not use the mutex)", None),
                     ("Task C (pri 1)", 10.0, 2.0, "CS 2 ms", None),
                     ("Task A (pri 3)", 12.0, 1.0, "A", None)],
              "(b) Priority inversion (Problem 5.6.2): C holds the mutex, A blocks, "
              "B preempts C", "A waits 10 + 2 = 12 ms")
ax_b.text(-0.25, 0.42, "C locks", ha="center", va="bottom", fontsize=7.5)
ax_c = fig.add_subplot(_gs[2])
_c5_inv_panel(ax_c, [("Task C (pri 1)", -0.5, 0.5, "", None),
                     ("Task A (pri 3)", 0.0, 2.0, "blocked", "///"),
                     ("Task C (pri 1)", 0.0, 2.0, "CS at pri 3", None),
                     ("Task A (pri 3)", 2.0, 1.0, "A", None),
                     ("Task B (pri 2)", 3.0, 10.0, "B runs 10 ms", None)],
              "(c) Priority inheritance: C runs its critical section at A's priority, "
              "so B cannot preempt it", "A waits only 2 ms")
ax_c.text(-0.25, 0.42, "C locks", ha="center", va="bottom", fontsize=7.5)
fig.suptitle("RTOS Fixed-Priority Preemptive Scheduling and Priority Inversion",
             fontsize=12, y=0.975)
save(fig, "ch05_rtos_gantt.png")

# --- 5.8.2 Bootloader flash memory map (Example 5.8.2) ---
_c5_map = [(0x0800_0000, 32, "Bootloader", "#FFF0DD", "#E68A00"),
           (0x0800_8000, 240, "Slot A (application image)", "#DDEEFF", "#2266CC"),
           (0x0804_4000, 240, "Slot B (update image)", "#E8F5E8", "#33AA33")]
assert 0x0800_0000 + 32 * 1024 == 0x0800_8000
assert 0x0800_8000 + 240 * 1024 == 0x0804_4000
assert 0x0804_4000 + 240 * 1024 == 0x0808_0000
fig, ax = plt.subplots(figsize=(11, 8.4))
_c1_blank(ax)
ax.set_aspect("auto")
_y = 0
for addr, kb, name, fc, ec in _c5_map:
    ax.add_patch(_c1p.Rectangle((0, _y), 3.2, kb, facecolor=fc, edgecolor=ec,
                                linewidth=1.6))
    end = addr + kb * 1024 - 1
    _rng = f"0x{addr >> 16:04X}_{addr & 0xFFFF:04X} – 0x{end >> 16:04X}_{end & 0xFFFF:04X}"
    ax.text(1.6, _y + kb / 2, f"{name}, {kb} KB\n{_rng}" if kb < 100 else f"{name}\n{kb} KB\n{_rng}",
            ha="center", va="center", fontsize=10.5 if kb > 100 else 9)
    ax.text(-0.15, _y, f"0x{addr >> 16:04X}_{addr & 0xFFFF:04X}", ha="right",
            va="center", fontsize=10, family="monospace")
    ax.plot([-0.1, 0], [_y, _y], color="black", linewidth=1)
    if kb > 100:
        ax.add_patch(_c1p.Rectangle((0, _y), 3.2, 9, facecolor="white",
                                    edgecolor=ec, linewidth=1.0, alpha=0.9))
        ax.text(1.6, _y + 4.5, "vector table (initial SP, reset vector)", ha="center",
                va="center", fontsize=8.5, color=ec)
    _y += kb
ax.text(-0.15, _y, "0x0808_0000", ha="right", va="center", fontsize=10,
        family="monospace")
ax.plot([-0.1, 0], [_y, _y], color="black", linewidth=1)
ax.text(-0.15, _y + 12, "(end of 512 KB flash)", ha="right", va="center", fontsize=8.5,
        color="#555555")
ax.annotate("", xy=(3.55, 0), xytext=(3.55, 512),
            arrowprops=dict(arrowstyle="<->", color="black", lw=1.1))
ax.text(3.7, 256, "32 + 240 + 240 = 512 KB", ha="left", va="center", fontsize=10,
        rotation=90)
_c5_notes = [
    (16, "① Reset: the core fetches SP and PC from 0x0800_0000\n"
         "    (aliased at 0x0000_0000 when booting from main flash)"),
    (60, "② Bootloader checks the slot headers and CRCs,\n"
         "    sets VTOR to the chosen slot and jumps to it"),
    (150, "③ The application runs from Slot A (max 240 KB);\n"
          "    Example 5.8.2: a 200 KB image fits"),
    (390, "④ An update is received into the inactive slot\n"
          "    (200 KB at 11,520 B/s = 17.78 s), erased (2 s),\n"
          "    programmed (4 s) and verified before switching,\n"
          "    so a failed update never bricks the device"),
]
for yv, txt in _c5_notes:
    ax.text(4.5, yv, txt, ha="left", va="center", fontsize=9.5)
ax.set_xlim(-2.6, 10.2)
ax.set_ylim(530, -20)
ax.set_title("Bootloader with A/B Firmware Slots in 512 KB of Flash, Example 5.8.2\n"
             "(heights to scale; addresses increase downward)", fontsize=12)
fig.tight_layout()
save(fig, "ch05_bootloader_map.png")


# ============================================================
# Chapter 6: Digital Logic
# ============================================================
print("Chapter 6: Digital Logic")

# --- 6.1 Number System Conversions ---
fig, ax = plt.subplots(figsize=(10, 8))

n_values = 16
col_labels = ["Decimal", "Bit 3\n(8)", "Bit 2\n(4)", "Bit 1\n(2)", "Bit 0\n(1)", "Hex", "Octal"]
n_cols = len(col_labels)

color_grid = np.zeros((n_values, n_cols))
text_grid = []

for i in range(n_values):
    row_text = []
    row_text.append(str(i))
    color_grid[i, 0] = i / 15.0
    bits = [(i >> b) & 1 for b in [3, 2, 1, 0]]
    for j, b in enumerate(bits):
        row_text.append(str(b))
        color_grid[i, 1 + j] = b
    row_text.append(f"{i:X}")
    color_grid[i, 5] = i / 15.0
    row_text.append(f"{i:o}")
    color_grid[i, 6] = i / 15.0
    text_grid.append(row_text)

cmap = plt.cm.YlOrRd

ax.imshow(color_grid, cmap=cmap, aspect="auto", alpha=0.55)

for i in range(n_values):
    for j in range(n_cols):
        ax.text(j, i, text_grid[i][j], ha="center", va="center",
                 fontsize=11, fontweight="bold", color="black")

ax.set_xticks(range(n_cols))
ax.set_xticklabels(col_labels, fontsize=10, fontweight="bold")
ax.xaxis.set_ticks_position("top")
ax.xaxis.set_label_position("top")

# No y tick labels: the Decimal column already numbers the rows.
ax.set_yticks([])

for i in range(n_values + 1):
    ax.axhline(i - 0.5, color="gray", linewidth=0.5, alpha=0.5)
for j in range(n_cols + 1):
    ax.axvline(j - 0.5, color="gray", linewidth=0.5, alpha=0.5)

ax.axvline(0.5, color="black", linewidth=1.5)
ax.axvline(4.5, color="black", linewidth=1.5)

ax.set_title("Number System Conversion Table: Decimal, Binary, Hexadecimal, Octal (0–15)",
              fontsize=12, pad=35)
fig.tight_layout()
save(fig, "ch06_number_systems.png")

# --- 6.2 Boolean Logic Gate Truth Tables ---
gates = {
    "AND":  lambda a, b: a & b,
    "OR":   lambda a, b: a | b,
    "NAND": lambda a, b: 1 - (a & b),
    "NOR":  lambda a, b: 1 - (a | b),
    "XOR":  lambda a, b: a ^ b,
    "XNOR": lambda a, b: 1 - (a ^ b),
}

fig, axes = plt.subplots(2, 3, figsize=(12, 7))
axes_flat = axes.flatten()

inputs = [0, 1]

for idx, (name, func) in enumerate(gates.items()):
    ax = axes_flat[idx]
    grid = np.array([[func(a, b) for b in inputs] for a in inputs])
    colors_gate = np.zeros((*grid.shape, 3))
    for i in range(2):
        for j in range(2):
            if grid[i, j] == 1:
                colors_gate[i, j] = [0.2, 0.7, 0.3]
            else:
                colors_gate[i, j] = [0.85, 0.25, 0.25]
    ax.imshow(colors_gate, aspect="equal")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(grid[i, j]), ha="center", va="center",
                    fontsize=22, fontweight="bold", color="white")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["B=0", "B=1"], fontsize=10)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["A=0", "A=1"], fontsize=10)
    ax.set_title(f"{name} Gate", fontsize=13, fontweight="bold", pad=8)
    ax.axhline(0.5, color="white", linewidth=2)
    ax.axvline(0.5, color="white", linewidth=2)

fig.suptitle("2-Input Logic Gate Truth Tables (Green = 1, Red = 0)",
              fontsize=13, fontweight="bold", y=1.02)
fig.tight_layout()
save(fig, "ch06_logic_gates.png")

# --- 6.5.5 State Machine Timing — 3-Bit Binary Counter ---
n_cycles = 16
t_clk = []
clk = []
for i in range(n_cycles):
    t_clk.extend([i, i + 0.5, i + 0.5, i + 1.0])
    clk.extend([1, 1, 0, 0])
t_clk = np.array(t_clk)
clk = np.array(clk)

t_cnt = np.arange(0, n_cycles + 1)
counter_vals = [i % 8 for i in range(n_cycles + 1)]
q0_vals = [(v >> 0) & 1 for v in counter_vals]
q1_vals = [(v >> 1) & 1 for v in counter_vals]
q2_vals = [(v >> 2) & 1 for v in counter_vals]

signals = [
    ("CLK", t_clk, clk, "C0"),
    ("Q0 (LSB)", t_cnt, q0_vals, "C1"),
    ("Q1", t_cnt, q1_vals, "C2"),
    ("Q2 (MSB)", t_cnt, q2_vals, "C3"),
]

fig, axes = plt.subplots(4, 1, figsize=(14, 6), sharex=True)

for idx, (label, t_sig, sig, color) in enumerate(signals):
    ax = axes[idx]
    if label == "CLK":
        ax.plot(t_sig, np.array(sig), color=color, linewidth=2)
        ax.set_ylim(-0.2, 1.75)
    else:
        ax.step(t_sig, sig, where="post", color=color, linewidth=2)
        ax.set_ylim(-0.2, 1.4)
    ax.set_ylabel(label, fontsize=11, fontweight="bold", rotation=0,
                   labelpad=60, va="center")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["0", "1"], fontsize=9)
    ax.grid(True, axis="x", alpha=0.3, linestyle="--")
    ax.fill_between(t_sig if label == "CLK" else t_cnt,
                     sig, 0, alpha=0.15, color=color, step=None if label == "CLK" else "post")

# Count state (Q2 Q1 Q0) for each clock cycle, on the CLK row above the
# waveform so it stays readable at print size.
for i in range(n_cycles):
    val = i % 8
    axes[0].text(i + 0.5, 1.22, f"{val:03b}", ha="center", va="bottom",
                 fontsize=10, color="black")

axes[3].set_xlabel("Clock Cycle", fontsize=11)
axes[3].set_xlim(0, n_cycles)
axes[3].set_xticks(range(n_cycles + 1))

axes[0].set_title("3-Bit Binary Counter Timing Diagram (16 Clock Cycles; "
                  "count Q2 Q1 Q0 shown above CLK)", fontsize=13, fontweight="bold")
fig.tight_layout()
save(fig, "ch06_counter_timing.png")

# ============================================================
# Chapter 11: Instrumentation and Measurement
# ============================================================
print("Chapter 11: Instrumentation and Measurement")

# --- 11.1.1 Accuracy and Precision ---
fig, axes = plt.subplots(2, 2, figsize=(10, 10))

rng = np.random.default_rng(42)

scenarios = [
    ("High Accuracy\nHigh Precision", 0.0, 0.0, 0.08),
    ("High Accuracy\nLow Precision", 0.0, 0.0, 0.35),
    ("Low Accuracy\nHigh Precision", 0.5, 0.4, 0.08),
    ("Low Accuracy\nLow Precision", 0.45, -0.35, 0.35),
]

for idx, (title, cx, cy, spread) in enumerate(scenarios):
    ax = axes[idx // 2][idx % 2]
    for r in [0.2, 0.4, 0.6, 0.8, 1.0]:
        circle = plt.Circle((0, 0), r, fill=False, color="gray",
                             linewidth=1, linestyle="-", alpha=0.5)
        ax.add_patch(circle)
    ring_colors = ["#FFD700", "#FFA500", "#FF6347", "#CD5C5C", "#DCDCDC"]
    for i, r in enumerate([0.2, 0.4, 0.6, 0.8, 1.0]):
        ring = plt.Circle((0, 0), r, fill=True, color=ring_colors[i],
                           alpha=0.15, zorder=0)
        ax.add_patch(ring)
    ax.plot(0, 0, "k+", markersize=15, markeredgewidth=2, zorder=3)
    n_pts = 20
    x_pts = rng.normal(cx, spread, n_pts)
    y_pts = rng.normal(cy, spread, n_pts)
    ax.scatter(x_pts, y_pts, c="blue", s=50, edgecolors="navy",
                linewidths=0.8, alpha=0.85, zorder=4)
    ax.plot(np.mean(x_pts), np.mean(y_pts), "r^", markersize=12,
             markeredgecolor="darkred", markeredgewidth=1.5, zorder=5,
             label="Mean")
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xticks([])
    ax.set_yticks([])
    if idx == 0:
        ax.legend(loc="upper right", fontsize=9)

fig.suptitle("Accuracy vs Precision: Target Analogy",
              fontsize=14, fontweight="bold", y=0.98)
fig.tight_layout(rect=[0, 0, 1, 0.96])
save(fig, "ch11_accuracy_precision.png")

# --- 11.1.5 Wheatstone Bridge ---
R_nom = 350.0
V_ex = 10.0

dr_ratio = np.linspace(-0.10, 0.10, 500)

R_active = R_nom * (1 + dr_ratio)
v_exact = V_ex * (R_active / (R_active + R_nom) - 0.5)
v_linear = V_ex * dr_ratio / 4.0
v_error = (v_exact - v_linear) * 1000

fig, (ax_main, ax_err) = plt.subplots(2, 1, figsize=(10, 8),
                                        gridspec_kw={"height_ratios": [3, 1]})

ax_main.plot(dr_ratio * 100, v_exact * 1000, "b-", linewidth=2.5,
              label="Exact (nonlinear)")
ax_main.plot(dr_ratio * 100, v_linear * 1000, "r--", linewidth=2,
              label="Linear approximation")
ax_main.fill_between(dr_ratio * 100, v_exact * 1000, v_linear * 1000,
                      alpha=0.2, color="orange", label="Nonlinearity error")

for pct in [-10, -5, 5, 10]:
    idx_pct = np.argmin(np.abs(dr_ratio * 100 - pct))
    err_mv = v_error[idx_pct]
    ax_main.annotate(f"{err_mv:+.2f} mV".replace("-", "\u2212"),
                      xy=(pct, v_exact[idx_pct] * 1000),
                      xytext=(pct + (2 if pct > 0 else -2), v_exact[idx_pct] * 1000 + 8),
                      fontsize=8, color="darkorange",
                      arrowprops=dict(arrowstyle="->", color="darkorange", lw=0.8))

ax_main.set_ylabel("Output Voltage (mV)", fontsize=11)
ax_main.set_title(f"Wheatstone Bridge: Exact vs Linear Response (R = {R_nom:.0f} Ω, "
                   f"$V_\\mathrm{{ex}}$ = {V_ex:.0f} V)", fontsize=12, fontweight="bold")
ax_main.legend(fontsize=10, loc="upper left")
ax_main.grid(True, alpha=0.3)
ax_main.axhline(0, color="black", linewidth=0.5)
ax_main.axvline(0, color="black", linewidth=0.5)

ax_err.plot(dr_ratio * 100, v_error, "darkorange", linewidth=2)
ax_err.fill_between(dr_ratio * 100, v_error, 0, alpha=0.2, color="orange")
ax_err.set_xlabel("ΔR/R (%)", fontsize=11)
ax_err.set_ylabel("Error (mV)", fontsize=11)
ax_err.set_title("Nonlinearity Error (Exact − Linear)", fontsize=11)
ax_err.grid(True, alpha=0.3)
ax_err.axhline(0, color="black", linewidth=0.5)

fig.tight_layout()
save(fig, "ch11_wheatstone_bridge.png")

# --- 11.2.1 Thermocouple Response ---
# NIST ITS-90 thermocouple reference functions (NIST SRD 60), 0°C reference
# junction: E (mV) = sum(c_i * t**i) for t in °C, evaluated over each NIST
# temperature range, plus the exponential term NIST specifies for Type K.
tc_data = {
    "J": {
        "max_temp": 760,
        "color": "#1f77b4",
        # Type J (iron-constantan): one range, -210 to 760°C
        "ranges": [(760.0, [0.0, 5.0381187815e-02, 3.0475836930e-05,
                            -8.5681065720e-08, 1.3228195295e-10,
                            -1.7052958337e-13, 2.0948090697e-16,
                            -1.2538395336e-19, 1.5631725697e-23])],
    },
    "K": {
        "max_temp": 1372,
        "color": "#ff7f0e",
        # Type K (chromel-alumel): 0 to 1372°C polynomial plus the NIST
        # exponential term a0*exp(a1*(t - a2)**2) (up to 0.119 mV near 127°C)
        "ranges": [(1372.0, [-1.7600413686e-02, 3.8921204975e-02,
                             1.8558770032e-05, -9.9457592874e-08,
                             3.1840945719e-10, -5.6072844889e-13,
                             5.6075059059e-16, -3.2020720003e-19,
                             9.7151147152e-23, -1.2104721275e-26])],
        "exp_term": (1.185976e-01, -1.183432e-04, 126.9686),
    },
    "T": {
        "max_temp": 400,
        "color": "#2ca02c",
        # Type T (copper-constantan): 0 to 400°C
        "ranges": [(400.0, [0.0, 3.8748106364e-02, 3.3292227880e-05,
                            2.0618243404e-07, -2.1882256846e-09,
                            1.0996880928e-11, -3.0815758772e-14,
                            4.5479135290e-17, -2.7512901673e-20])],
    },
    "E": {
        "max_temp": 1000,
        "color": "#d62728",
        # Type E (chromel-constantan): 0 to 1000°C
        "ranges": [(1000.0, [0.0, 5.86655087100e-02, 4.50322755820e-05,
                             2.89084072120e-08, -3.30568966520e-10,
                             6.50244032700e-13, -1.91974955040e-16,
                             -1.25366004970e-18, 2.14892175690e-21,
                             -1.43880417820e-24, 3.59608994810e-28])],
    },
    "S": {
        "max_temp": 1768,
        "color": "#9467bd",
        # Type S (platinum-rhodium/platinum): three NIST ranges,
        # -50 to 1064.18°C, 1064.18 to 1664.5°C, and 1664.5 to 1768.1°C
        "ranges": [
            (1064.18, [0.0, 5.40313308631e-03, 1.25934289740e-05,
                       -2.32477968689e-08, 3.22028823036e-11,
                       -3.31465196389e-14, 2.55744251786e-17,
                       -1.25068871393e-20, 2.71443176145e-24]),
            (1664.5, [1.32900444085e+00, 3.34509311344e-03,
                      6.54805192818e-06, -1.64856259209e-09,
                      1.29989605174e-14]),
            (1768.1, [1.46628232636e+02, -2.58430516752e-01,
                      1.63693574641e-04, -3.30439046987e-08,
                      -9.43223690612e-15]),
        ],
    },
}


def _c11_tc_emf(data, t):
    """EMF in mV at temperature t (°C) from the NIST piecewise reference function."""
    t = np.asarray(t, dtype=float)
    v = np.zeros_like(t)
    t_lo = -np.inf
    for t_hi, coeffs in data["ranges"]:
        mask = (t > t_lo) & (t <= t_hi)
        v[mask] = np.polynomial.polynomial.polyval(t[mask], coeffs)
        t_lo = t_hi
    if "exp_term" in data:
        a0, a1, a2 = data["exp_term"]
        v = v + a0 * np.exp(a1 * (t - a2) ** 2)
    return v


fig, ax = plt.subplots(figsize=(12, 7))

for tc_type, data in tc_data.items():
    temp = np.linspace(0, data["max_temp"], 500)
    voltage = _c11_tc_emf(data, temp)
    ax.plot(temp, voltage, color=data["color"], linewidth=2.5,
             label=f"Type {tc_type}")
    # Label at the end of each curve
    ax.annotate(f"  {tc_type}", xy=(temp[-1], voltage[-1]),
                 fontsize=12, fontweight="bold", color=data["color"],
                 va="center")

ax.set_xlabel("Temperature (°C)", fontsize=12)
ax.set_ylabel("Thermocouple Voltage (mV)", fontsize=12)
ax.set_title("Thermocouple Voltage vs Temperature (Reference Junction at 0°C)",
              fontsize=13, fontweight="bold")
ax.legend(fontsize=11, loc="upper left")
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 1850)
ax.set_ylim(-2, 82)

# Seebeck coefficients at 25°C from the NIST functions, placed clear of
# the curve-end labels (E ends at 76.4 mV, K at 54.9 mV)
sensitivities = [("E", "~61 μV/°C"), ("J", "~52 μV/°C"), ("K", "~41 μV/°C"),
                  ("T", "~41 μV/°C"), ("S", "~6 μV/°C")]
ax.text(1440, 79, "Sensitivity (at 25°C):", fontsize=9, fontweight="bold",
         color="black", va="top")
for i, (tc, sens) in enumerate(sensitivities):
    ax.text(1440, 75 - i * 3.3, f"  Type {tc}: {sens}", fontsize=8.5,
             color=tc_data[tc]["color"], va="top")

fig.tight_layout()
save(fig, "ch11_thermocouple.png")


# ============================================================
# Chapter 15: Networking
# ============================================================
print("Chapter 15: Networking")

# --- 15.5.1 Ethernet Frame Efficiency vs Payload Size ---
_overhead_g = 8 + 14 + 4 + 12   # 38 B fixed on-wire overhead
_payload_g  = np.arange(46, 9001, 1)
_eff_g      = _payload_g / (_payload_g + _overhead_g) * 100

fig, _ax_eth_g = plt.subplots(figsize=(10, 6))
_ax_eth_g.plot(_payload_g, _eff_g, "b-", linewidth=2)
_mask_std_g = _payload_g <= 1500
_ax_eth_g.fill_between(_payload_g[_mask_std_g],  _eff_g[_mask_std_g],  alpha=0.12, color="blue",
                        label="Standard Ethernet (46–1500 B)")
_ax_eth_g.fill_between(_payload_g[~_mask_std_g], _eff_g[~_mask_std_g], alpha=0.12, color="orange",
                        label="Jumbo frames (> 1500 B)")
for _p_g, _lbl_g, _c_g in [
    (46,   "Min frame\n46 B payload",     "red"),
    (1500, "Max standard\n1500 B payload", "green"),
    (9000, "Jumbo frame\n9000 B payload",  "darkorange"),
]:
    _e_g = _p_g / (_p_g + _overhead_g) * 100
    _ax_eth_g.plot(_p_g, _e_g, "o", color=_c_g, markersize=9, zorder=5)
    _dx_g = 200 if _p_g < 500 else (-1200 if _p_g == 9000 else 300)
    _dy_g = -4  if _p_g < 500 else 2
    # The 1500 B point sits at 97.5%, so its label goes below the curve
    # to keep it clear of the title and subtitle.
    if _p_g == 1500:
        _dy_g = -5
    _ax_eth_g.annotate(
        f"{_lbl_g}\n{_e_g:.1f}%",
        xy=(_p_g, _e_g), xytext=(_p_g + _dx_g, _e_g + _dy_g),
        fontsize=9, color=_c_g,
        va="top" if _p_g == 1500 else "baseline",
        arrowprops=dict(arrowstyle="->", color=_c_g),
    )
_ax_eth_g.axvline(x=1500, color="gray", linestyle="--", alpha=0.6, linewidth=1)
_ax_eth_g.set_xlabel("Ethernet Payload Size (bytes)", fontsize=10)
_ax_eth_g.set_ylabel("Protocol Efficiency (%)", fontsize=10)
_ax_eth_g.set_title(
    "Ethernet Frame Efficiency vs Payload Size\n"
    f"(Fixed overhead = {_overhead_g} B: 8 preamble + 14 header + 4 FCS + 12 IFG)",
    fontsize=11,
)
_ax_eth_g.legend(fontsize=9, loc="lower right")
_ax_eth_g.grid(True, alpha=0.3)
_ax_eth_g.set_xlim(0, 9000)
_ax_eth_g.set_ylim(40, 102)
fig.tight_layout()
save(fig, "ch15_ethernet_efficiency.png")

# --- 15.3.5 Fiber Optic Link Budget vs Distance ---
_P_tx_g      =  3.0     # dBm
_P_rx_g      = -28.0    # dBm
_budget_g    = _P_tx_g - _P_rx_g   # 31 dB
_conn_loss_g = 2 * 0.5  # 1.0 dB
_spl_loss_g  = 4 * 0.1  # 0.4 dB
_fixed_g     = _conn_loss_g + _spl_loss_g   # 1.4 dB
_sys_margin_g = 3.0
_avail_g     = _budget_g - _fixed_g - _sys_margin_g   # 26.6 dB
_dist_km_g   = np.linspace(0, 120, 600)

_scenarios_g = [
    ("0.20 dB/km (standard G.652)", 0.20, "blue"),
    ("0.25 dB/km (older SMF)",      0.25, "green"),
    ("0.35 dB/km (1310 nm)",        0.35, "red"),
]

fig, _ax_fib_g = plt.subplots(figsize=(10, 6))
for _slbl_g, _alpha_g, _sc_g in _scenarios_g:
    _margin_arr_g = _avail_g - _alpha_g * _dist_km_g
    _ax_fib_g.plot(_dist_km_g, _margin_arr_g, color=_sc_g, linewidth=2, label=_slbl_g)
    _d_max_g = _avail_g / _alpha_g
    if _d_max_g <= 120:
        _ax_fib_g.plot(_d_max_g, 0, "x", color=_sc_g, markersize=10, markeredgewidth=2, zorder=5)
        _ax_fib_g.annotate(f"{_d_max_g:.0f} km", xy=(_d_max_g, 0.5),
                           ha="center", fontsize=8, color=_sc_g)
_d_ex_g     = 40.0
_margin_ex_g = _avail_g - 0.25 * _d_ex_g
_ax_fib_g.plot(_d_ex_g, _margin_ex_g, "go", markersize=11, zorder=6)
_ax_fib_g.annotate(
    f"§15.3.5 example\n40 km @ 0.25 dB/km\nMargin = {_margin_ex_g:.1f} dB",
    xy=(_d_ex_g, _margin_ex_g), xytext=(_d_ex_g + 10, _margin_ex_g - 4),
    fontsize=9, color="darkgreen",
    arrowprops=dict(arrowstyle="->", color="darkgreen"),
)
_ax_fib_g.axhline(y=0, color="black", linewidth=1.2)
_ax_fib_g.fill_between(_dist_km_g, 0, -15, alpha=0.08, color="red", label="Link fails (margin < 0)")
_ax_fib_g.set_xlabel("Fiber Length (km)", fontsize=10)
_ax_fib_g.set_ylabel(f"Margin After {_sys_margin_g:.0f} dB System Margin (dB)", fontsize=10)
_ax_fib_g.set_title(
    f"SMF Link Budget: Margin vs Distance\n"
    f"(Budget = {_budget_g} dB; fixed losses = {_fixed_g} dB; system margin = {_sys_margin_g} dB)",
    fontsize=11,
)
_ax_fib_g.legend(fontsize=9)
_ax_fib_g.grid(True, alpha=0.3)
_ax_fib_g.set_xlim(0, 120)
_ax_fib_g.set_ylim(-15, 30)
fig.tight_layout()
save(fig, "ch15_fiber_link_budget.png")

# --- 15.10.5 QoS Priority Queuing ---
_link_Mbps_g = 100.0
_ef_Mbps_g   = 0.10 * _link_Mbps_g
_af21_Mbps_g = 0.50 * _link_Mbps_g
_be_Mbps_g   = 0.40 * _link_Mbps_g
_n_calls_g   = 50
_bw_call_g   = 87.2e-3   # Mbps
_voip_Mbps_g = _n_calls_g * _bw_call_g
_ef_headroom_g = _ef_Mbps_g - _voip_Mbps_g
_ser_us_g = 1500 * 8 / (_link_Mbps_g * 1e6) * 1e6
_delay_noqos_g = 3 * _ser_us_g
_delay_llq_g   = _ser_us_g

fig, (_ax_bw_g, _ax_dly_g) = plt.subplots(1, 2, figsize=(12, 6))
_cls_labels_g = ["EF (VoIP)\nDSCP 46", "AF21 (Business)\nDSCP 18", "BE (Default)\nDSCP 0"]
_cls_bws_g    = [_ef_Mbps_g, _af21_Mbps_g, _be_Mbps_g]
_cls_colors_g = ["#CC3333", "#3366CC", "#888888"]
_bars_bw_g = _ax_bw_g.bar(_cls_labels_g, _cls_bws_g, color=_cls_colors_g,
                           edgecolor="white", linewidth=0.8, width=0.55)
for _bar_g, _bw_g in zip(_bars_bw_g, _cls_bws_g):
    _ax_bw_g.text(_bar_g.get_x() + _bar_g.get_width() / 2,
                  _bar_g.get_height() + 0.8,
                  f"{_bw_g:.0f} Mbps\n({_bw_g/_link_Mbps_g*100:.0f}%)",
                  ha="center", fontsize=10, fontweight="bold")
_ax_bw_g.axhline(y=_voip_Mbps_g, color="darkred", linestyle="--", alpha=0.7,
                 linewidth=1.5, label=f"VoIP demand: {_voip_Mbps_g:.2f} Mbps")
_ax_bw_g.annotate(
    f"{_n_calls_g} calls × {_bw_call_g*1000:.1f} kbps\n= {_voip_Mbps_g:.2f} Mbps\n"
    f"({_ef_headroom_g:.2f} Mbps headroom)",
    xy=(0, _voip_Mbps_g), xytext=(0.55, _voip_Mbps_g + 4),
    fontsize=8.5, color="darkred",
    arrowprops=dict(arrowstyle="->", color="darkred"),
)
_ax_bw_g.set_ylabel("Allocated Bandwidth (Mbps)", fontsize=10)
_ax_bw_g.set_title(f"LLQ Bandwidth Allocation\n(100 Mbps WAN link)", fontsize=11)
_ax_bw_g.legend(fontsize=9)
_ax_bw_g.grid(True, alpha=0.3, axis="y")
_ax_bw_g.set_ylim(0, 65)

_dly_labels_g = ["Without QoS\n(3 × 1500 B ahead)", "With LLQ\n(strict priority)"]
_dly_vals_g   = [_delay_noqos_g, _delay_llq_g]
_dly_colors_g = ["#CC3333", "#228833"]
_bars_dly_g = _ax_dly_g.bar(_dly_labels_g, _dly_vals_g, color=_dly_colors_g,
                             edgecolor="white", linewidth=0.8, width=0.45)
for _bar_g, _d_g in zip(_bars_dly_g, _dly_vals_g):
    _ax_dly_g.text(_bar_g.get_x() + _bar_g.get_width() / 2,
                   _d_g + 5, f"{_d_g:.0f} μs",
                   ha="center", fontsize=13, fontweight="bold")
_ratio_g = _delay_noqos_g / _delay_llq_g
_ax_dly_g.annotate(
    f"{_ratio_g:.0f}× improvement with LLQ",
    xy=(1, _delay_llq_g), xytext=(0.78, _delay_noqos_g * 0.6),
    fontsize=10, color="darkgreen", fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="darkgreen"),
)
_ax_dly_g.text(
    0.5, 385,
    "VoIP latency budget: 150 ms = 150,000 μs\n(both cases well within budget)",
    ha="center", fontsize=8.5, color="gray",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.7),
)
_ax_dly_g.set_ylabel("Voice Packet Queuing Delay (μs)", fontsize=10)
_ax_dly_g.set_title("Voice Packet Queuing Delay\nWithout vs. With LLQ (100 Mbps link)", fontsize=11)
_ax_dly_g.grid(True, alpha=0.3, axis="y")
_ax_dly_g.set_ylim(0, 450)
fig.tight_layout()
save(fig, "ch15_qos_llq.png")


print("\nDone! All images saved to", IMG_DIR)
