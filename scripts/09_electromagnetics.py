import marimo

__generated_with = "0.19.4"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    return mo, np, plt


@app.cell
def _(mo):
    mo.md(
        """
        # Chapter 9: Electromagnetics — Example Visualizations

        Interactive graphs for selected example problems from Chapter 9,
        covering magnetic hysteresis, skin effect, transmission line transients,
        and electromagnetic shielding.
        """
    )
    return


# --- 9.2.5 B-H Hysteresis Curve ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 9.2.5 Magnetic Materials and Hysteresis — B-H Curve

        Ferromagnetic materials exhibit a nonlinear B-H relationship with hysteresis.
        The loop shows saturation (B_sat), remanence (B_r — flux remaining at H = 0),
        and coercivity (H_c — field needed to demagnetize). Soft magnetic materials
        (silicon steel) have narrow loops; hard materials (NdFeB) have wide loops.

        The plotted loop is an arctangent model (B_sat = 1.8 T asymptote, B_r = 1.2 T,
        H_c = 50 A/m). The descending branch (from +saturation) passes through +B_r at
        H = 0 and crosses B = 0 at −H_c; the ascending branch mirrors it.
        """
    )
    return


@app.cell
def _(np, plt):
    # Same code as the Chapter 9 block of scripts/generate_images.py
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

    fig1 = _c9_fig_hysteresis(np, plt)
    fig1
    return


# --- 9.4.4 Skin Effect: Skin Depth vs Frequency ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 9.4.4 Skin Effect — Skin Depth vs Frequency

        The skin depth δ = 1/√(πfμ₀σ) decreases with frequency, confining AC current
        to a thin surface layer. At 60 Hz copper has δ ≈ 8.53 mm; at 1 MHz, δ ≈ 66.1 μm;
        at 10 GHz, δ ≈ 0.661 μm. The R_AC/R_DC ratio increases as the current is
        squeezed into a thinner annulus.
        """
    )
    return


@app.cell
def _(np, plt):
    # Same code as the Chapter 9 block of scripts/generate_images.py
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

    fig2 = _c9_fig_skin_depth(np, plt)
    fig2
    return


# --- 9.5.6 Transmission Line Transients and TDR ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 9.5.6 TDR — Transmission Line Lattice Diagram

        A 1 V step from a 50 Ω source drives a 50 Ω cable (3 m, v = 2×10⁸ m/s)
        terminated in 150 Ω. The source is matched (Γ_S = 0) so only one reflection
        occurs at the load (Γ_L = 0.5). The load voltage steps from 0 → 0.75 V at
        t = 15 ns and stays there.
        """
    )
    return


@app.cell
def _(np, plt):
    # Same code as the Chapter 9 block of scripts/generate_images.py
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

    fig3 = _c9_fig_tdr(np, plt)
    fig3
    return


# --- 9.7.1 Shielding Effectiveness ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 9.7.1 Shielding Effectiveness vs Frequency

        Shielding effectiveness of a conductive enclosure has two components:
        absorption loss (increases with frequency as skin depth shrinks) and
        reflection loss (decreases with frequency). For aluminum at 1.5 mm thickness,
        the total SE is dominated by absorption above ~1 MHz. At 100 MHz (Example 9.7.1)
        A ≈ 1531 dB and A + R ≈ 1617 dB: theoretical values only, so the axis is clipped
        at 300 dB. Real enclosure SE is limited by apertures and seams.
        """
    )
    return


@app.cell
def _(np, plt):
    # Same code as the Chapter 9 block of scripts/generate_images.py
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

    fig4 = _c9_fig_shielding(np, plt)
    fig4
    return


# --- 9.5.5 Microstrip Characteristic Impedance vs W/h ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 9.5.5 Microstrip — Characteristic Impedance vs Trace Width

        Microstrip Z₀ depends on the ratio W/h (trace width / substrate height)
        and the substrate dielectric constant εᵣ.  For W/h < 1 the formula uses
        a narrow-strip approximation; for W/h ≥ 1 a wide-strip form applies.
        The effective dielectric constant εₑff < εᵣ because part of the field
        travels in the air above the trace.

        Z₀ uses the Hammerstad formulas with the copper-thickness width correction
        for t = 35 μm on h = 0.254 mm (t/h = 0.138); the dashed curve is FR-4 with t = 0.
        The example point marks the 50 Ω design on FR-4 (εᵣ = 4.3, h = 0.254 mm,
        W/h = 1.81) from §9.5.5: 50.0 Ω with the 35 μm copper (52.4 Ω if t = 0).
        """
    )
    return


@app.cell
def _(np, plt):
    # Same code as the Chapter 9 block of scripts/generate_images.py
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

    fig5 = _c9_fig_microstrip(np, plt)
    fig5
    return (fig5,)


if __name__ == "__main__":
    app.run()
