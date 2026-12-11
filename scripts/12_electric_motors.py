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
        # Chapter 12: Electric Motors — Example Visualizations

        Interactive graphs for selected example problems from Chapter 12,
        covering stepper motor torque curves, FOC vector diagrams,
        and motor thermal modeling.
        """
    )
    return


# --- 12.3.4 Stepper Motor Torque Curves ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 12.3.4 Stepper Motor — Pull-In and Pull-Out Torque Curves

        A NEMA 23 stepper motor with 1.9 N·m holding torque exhibits
        speed-dependent torque rolloff. The pull-out torque is always higher
        than pull-in torque. The low-frequency (natural) resonance near
        219 full steps/s (Example 12.3.4) causes a torque dip that should be
        ramped through quickly (about 190–250 steps/s); mid-band resonance is a
        separate effect at higher step rates. Pull-out torque at 1,000 steps/s
        is 0.8 N·m.
        """
    )
    return


@app.cell
def _(np, plt):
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

    _fig, _ax = plt.subplots(figsize=(10, 5))
    _ax.plot(st_steps, st_pullout, "b-", linewidth=2, label="Pull-out torque")
    _ax.plot(st_steps, st_pullin, "r--", linewidth=2, label="Pull-in torque")
    _ax.fill_between(st_steps, st_pullin, st_pullout, alpha=0.1, color="blue", label="Slew range (run only)")
    _ax.fill_between(st_steps, 0, st_pullin, alpha=0.1, color="green", label="Start/stop range")
    _ax.axvline(x=st_f_res, color="orange", linestyle=":", alpha=0.7)
    st_i_res = int(np.argmin(np.abs(st_steps - st_f_res)))
    _ax.annotate(f"Low-frequency resonance\n(≈{st_f_res} steps/s)",
                xy=(st_f_res, st_pullout[st_i_res]), xytext=(st_f_res + 160, 1.62), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="darkorange"), color="darkorange")
    st_i_1k = int(np.argmin(np.abs(st_steps - 1000)))
    _ax.plot(1000, st_pullout[st_i_1k], "go", markersize=8, zorder=5)
    _ax.annotate(f"1,000 steps/s\nPull-out ≈ {st_pullout[st_i_1k]:.2f} N·m",
                xy=(1000, st_pullout[st_i_1k]), xytext=(1120, st_pullout[st_i_1k] + 0.35), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="green"), color="green")
    _ax.set_xlabel("Step Rate (full steps/s)"); _ax.set_ylabel("Torque (N·m)")
    _ax.set_title("Stepper Motor Torque vs Speed (NEMA 23, 1.9 N·m holding)")
    _ax.legend(fontsize=9); _ax.grid(True, alpha=0.3); _ax.set_xlim(0, 2000); _ax.set_ylim(0, 2.2)
    _fig.tight_layout()
    _fig
    return


# --- 12.4.5 FOC Vector Diagram ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 12.4.5 Field-Oriented Control — dq-Frame Vector Diagram

        A PMSM under FOC with I_d = 0 control has the stator current
        entirely on the q-axis (torque-producing). The stator voltage vector
        includes the back-EMF (ω_e × λ_m on q-axis) and the inductive
        voltage drops, resulting in a voltage vector that leads the current.
        """
    )
    return


@app.cell
def _(np, plt):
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
    _m = "\u2212"  # true minus sign for labels

    _fig, _ax = plt.subplots(figsize=(8, 8.6))
    _ax.axhline(y=0, color="gray", linewidth=0.6); _ax.axvline(x=0, color="gray", linewidth=0.6)
    _ax.annotate("", xy=(foc_Vd, foc_Vq), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="red", lw=2.5))
    _ax.text(foc_Vd - 28, foc_Vq + 8,
            f"Vs = {foc_Vs:.1f} V\n(Vd = {foc_Vd:.1f} V, Vq = {foc_Vq:.1f} V)".replace("-", _m),
            fontsize=11, color="red")
    _ax.annotate("", xy=(0, foc_emf), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="green", lw=2, linestyle="--"))
    _ax.text(foc_off + 4, foc_emf - 14, f"Back-EMF ωeλm = {foc_emf:.1f} V", fontsize=10, color="green")
    _ax.annotate("", xy=(foc_off + foc_Id * foc_kI, foc_Iq * foc_kI), xytext=(foc_off, 0),
                arrowprops=dict(arrowstyle="-|>", color="blue", lw=2.5))
    _ax.text(foc_off + 4, foc_Iq * foc_kI - 12, f"Is = Iq = {foc_Is:.1f} A\n(Id = 0)",
            fontsize=11, color="blue")
    _ax.annotate("", xy=(foc_lam * foc_kL, 0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="purple", lw=2, linestyle="--"))
    _ax.text(foc_lam * foc_kL - 26, 6, f"λm = {foc_lam:.2f} Wb", fontsize=10, color="purple")
    _ax.text(0.98, 0.02, "Voltages to scale in volts; Is drawn at 10 V/A\n(offset beside the q-axis); λm drawn at 150 V/Wb",
            transform=_ax.transAxes, ha="right", va="bottom", fontsize=8.5, color="dimgray",
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="lightgray"))
    _ax.set_xlim(-70, 110); _ax.set_ylim(-30, 195); _ax.set_aspect("equal")
    _ax.set_xlabel("d-axis (V)"); _ax.set_ylabel("q-axis (V)")
    _ax.set_title("FOC Vector Diagram: PMSM with Id = 0 at 1500 RPM"); _ax.grid(True, alpha=0.3)
    _fig.tight_layout()
    _fig
    return


# --- 12.5.6 Motor Thermal / Insulation Life ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 12.5.6 Motor Insulation Life vs Temperature

        The Arrhenius/10-degree rule: insulation life halves for every 10°C
        above the rated temperature. A Class F motor rated for 20,000 hours
        at 155°C sees dramatic life reduction with even modest overtemperature.
        """
    )
    return


@app.cell
def _(np, plt):
    # Ex 12.5.6: 45°C ambient + 1.21 × 105°C rise + 10°C hot-spot allowance = 182.1°C
    ins_T_rated = 155; ins_L_rated = 20000  # Class F: 20,000 h at 155°C
    ins_T = np.linspace(130, 200, 200)
    ins_L = ins_L_rated * 2**((ins_T_rated - ins_T) / 10)
    ins_T_ex = 182.1  # → about 3,057 h
    ins_L_ex = ins_L_rated * 2**((ins_T_rated - ins_T_ex) / 10)
    ins_red = 100 * (1 - ins_L_ex / ins_L_rated)  # ≈ 85% reduction

    _fig, _ax = plt.subplots(figsize=(10, 5))
    _ax.semilogy(ins_T, ins_L, "b-", linewidth=2, label="Class F insulation life (halves per 10°C)")
    _ax.plot(ins_T_rated, ins_L_rated, "go", markersize=10, zorder=5)
    _ax.annotate(f"Rated: {ins_T_rated}°C, {ins_L_rated:,} hrs",
                xy=(ins_T_rated, ins_L_rated), xytext=(ins_T_rated - 19, ins_L_rated * 0.3),
                fontsize=10, arrowprops=dict(arrowstyle="->", color="green"), color="green")
    _ax.plot(ins_T_ex, ins_L_ex, "ro", markersize=10, zorder=5)
    _ax.annotate(f"Example 12.5.6: {ins_T_ex}°C\n{ins_L_ex:,.0f} hrs ({ins_red:.0f}% reduction)",
                xy=(ins_T_ex, ins_L_ex), xytext=(ins_T_ex - 24, ins_L_ex * 0.33),
                fontsize=10, arrowprops=dict(arrowstyle="->", color="red"), color="red")
    for temp, cls in [(130, "Class B"), (155, "Class F"), (180, "Class H")]:
        _ax.axvline(x=temp, color="gray", linestyle=":", alpha=0.5)
        _ax.text(temp + 1.0, 800, cls, fontsize=8, color="gray", rotation=90)
    _ax.set_xlabel("Hot-Spot Temperature (°C)"); _ax.set_ylabel("Insulation Life (hours)")
    _ax.set_title("Motor Insulation Life vs Temperature (Arrhenius / 10°C Rule)")
    _ax.legend(); _ax.grid(True, alpha=0.3, which="both"); _ax.set_xlim(130, 200)
    _fig.tight_layout()
    _fig
    return


if __name__ == "__main__":
    app.run()
