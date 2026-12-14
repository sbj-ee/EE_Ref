import marimo

__generated_with = "0.19.4"
app = marimo.App()


@app.cell
def _():
    import os
    import sys
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt

    # Shared Chapter 13 figure parameters (scripts/ch13_params.py), the same
    # source used by scripts/generate_images.py and the parity test. The
    # notebook may be run as "python scripts/13_op_amps.py", through
    # "marimo export html", or from another working directory, so put this
    # file's own directory on sys.path rather than relying on the cwd.
    try:
        _nb_dir = str(mo.notebook_dir() or "")
    except Exception:
        _nb_dir = ""
    if not _nb_dir:
        _nb_dir = os.path.dirname(os.path.abspath(__file__))
    if _nb_dir not in sys.path:
        sys.path.insert(0, _nb_dir)
    import ch13_params as P13
    return P13, mo, np, plt


@app.cell
def _(mo):
    mo.md(
        """
        # Chapter 13: Operational Amplifiers — Example Visualizations

        Interactive graphs for selected example problems from Chapter 13,
        covering integrator/differentiator circuits, active filters,
        Schmitt trigger hysteresis, oscillators, and slew rate limiting.
        Every value comes from scripts/ch13_params.py, the same source the
        book's static figures use.
        """
    )
    return


# --- 13.2.3 Integrator: Ramp output ---

@app.cell
def _(P13, mo):
    _p = P13.INTEGRATOR
    _d = P13.integrator()
    _sr = P13.SLEW["SR"]
    _vin = f"{_p['Vin']:.1f}".replace("-", "\u2212")
    mo.md(
        f"""
        ## 13.2.3 Integrator — Ramp Output from Step Input

        An integrator with R = {_p['R']/1e3:g} kΩ and C = {_p['C']*1e9:g} nF produces a linear ramp
        when driven by a constant {_vin} V input.
        The output ramps from 0 V to {_p['Vrail']:g} V in
        t = RC × ΔV / |V_in| = {_d['t_rail']*1e3:g} ms, a ramp rate of {_d['rate']/1e3:.1f} V/ms set by the
        RC time constant. This is the integrating slope, not the op-amp's own
        slew-rate limit — see §13.7 for that ({_sr/1e6:g} V/μs, about {_sr/_d['rate']:,.0f} times
        faster, or 3.8 orders of magnitude).
        """
    )
    return


@app.cell
def _(P13, np, plt):
    _p = P13.INTEGRATOR
    _d = P13.integrator()
    _t = np.linspace(0, 8e-3, 1000)
    _vout = np.minimum(_d["rate"] * _t, _p["Vrail"])

    fig1, (_a, _b) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    _a.plot(_t * 1e3, np.full_like(_t, _p["Vin"]), "b-", linewidth=2)
    _a.set_ylabel(r"$V_{\mathrm{in}}$ (V)")
    _a.set_title("Integrator: Input Step")
    _a.set_ylim(-3, 1)
    _a.grid(True, alpha=0.3)
    _tr = _d["t_rail"] * 1e3
    _b.plot(_t * 1e3, _vout, "r-", linewidth=2, label=r"$V_{\mathrm{out}}(t)$")
    _b.axhline(y=_p["Vrail"], color="gray", linestyle="--", alpha=0.5, label="12 V rail")
    _b.plot(_tr, _p["Vrail"], "go", markersize=10, zorder=5)
    _b.annotate(r"$t$ = %g ms, $V_{\mathrm{out}}$ = %g V" % (_tr, _p["Vrail"]), xy=(_tr, _p["Vrail"]),
                xytext=(_tr + 0.3, _p["Vrail"] - 3), fontsize=10,
                arrowprops=dict(arrowstyle="->", color="green"), color="green")
    _b.set_xlabel("Time (ms)")
    _b.set_ylabel(r"$V_{\mathrm{out}}$ (V)")
    _b.set_title(f"Integrator Output Ramp (R = {_p['R']/1e3:g} kΩ, C = {_p['C']*1e9:g} nF, {_d['rate']/1e3:g} V/ms)")
    _b.legend(loc="lower right")
    _b.grid(True, alpha=0.3)
    fig1.tight_layout()
    fig1
    return


# --- 13.2.4 Differentiator: Triangular to square ---

@app.cell
def _(P13, mo):
    _p = P13.DIFFERENTIATOR
    _d = P13.differentiator()
    mo.md(
        f"""
        ## 13.2.4 Differentiator — Triangular to Square Wave

        A differentiator with R_f = {_p['Rf']/1e3:g} kΩ and C = {_p['C']*1e9:g} nF converts a
        {_d['f']:g} Hz triangular wave ({_p['Vpp']:g} V peak-to-peak, period {_p['period']*1e3:g} ms) into a
        ±{_d['Vout']:g} V square wave. The output is V_out = −R_f C × dV_in/dt.
        """
    )
    return


@app.cell
def _(P13, np, plt):
    _p = P13.DIFFERENTIATOR
    _d = P13.differentiator()
    _per = _p["period"]
    _vpp = _p["Vpp"]
    _t = np.linspace(0, 3 * _per, 6001)
    _tri = (2 * _vpp / _per) * (_per / 2 - np.abs(_t % _per - _per / 2)) - _vpp / 2
    _vout = -_p["Rf"] * _p["C"] * np.gradient(_tri, _t)

    fig2, (_a, _b) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    _a.plot(_t * 1e3, _tri, "b-", linewidth=2, label=r"$V_{\mathrm{in}}$ (triangular)")
    _a.set_ylabel(r"$V_{\mathrm{in}}$ (V)")
    _a.set_ylim(-3, 3)
    _a.set_title(f"Differentiator Input: {_d['f']:g} Hz Triangular Wave, {_vpp:g} V" + r"$_{\mathrm{pp}}$")
    _a.legend(loc="upper right")
    _a.grid(True, alpha=0.3)
    _b.plot(_t * 1e3, _vout, "r-", linewidth=2, label=r"$V_{\mathrm{out}} = -R_{\mathrm{f}}C\,dV_{\mathrm{in}}/dt$")
    _b.axhline(y=_d["Vout"], color="gray", linestyle=":", alpha=0.6, label=f"±{_d['Vout']:.1f} V")
    _b.axhline(y=-_d["Vout"], color="gray", linestyle=":", alpha=0.6)
    _b.set_xlabel("Time (ms)")
    _b.set_ylabel(r"$V_{\mathrm{out}}$ (V)")
    _b.set_ylim(-6.5, 6.5)
    _b.set_title("Differentiator Output: Square Wave")
    _b.legend(loc="upper right", ncol=2)
    _b.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2
    return


# --- 13.5.2 Sallen-Key: Second-order Butterworth ---

@app.cell
def _(P13, mo):
    _p = P13.SALLEN_KEY
    _d = P13.sallen_key()
    mo.md(
        f"""
        ## 13.5.2 Sallen-Key Filter — 2nd-Order Butterworth Response

        A unity-gain Sallen-Key lowpass with f_c = {_p['fc']:,.0f} Hz and Q = {_d['Q']:.3f} (Butterworth,
        C₁ = 2C₂ = {_d['C1']*1e9:g} nF) produces a maximally flat passband with −40 dB/decade
        roll-off in the stopband. The −3 dB point falls at f_c.
        """
    )
    return


@app.cell
def _(P13, np, plt):
    _fc = P13.SALLEN_KEY["fc"]
    _q = P13.sallen_key()["Q"]
    _f = np.logspace(1, 5, 1000)
    _s = 1j * _f / _fc
    _h = 1 / (1 + _s / _q + _s**2)

    fig3, (_a, _b) = plt.subplots(2, 1, figsize=(10, 7))
    _a.semilogx(_f, 20 * np.log10(np.abs(_h)), "b-", linewidth=2)
    _a.axhline(y=-3, color="red", linestyle="--", alpha=0.6, label="−3 dB")
    _a.axvline(x=_fc, color="red", linestyle=":", alpha=0.6, label=r"$f_c$ = %s Hz" % f"{_fc:,.0f}")
    _fs = np.array([5000, 50000])
    _a.plot(_fs, -40 * np.log10(_fs / _fc) - 3, "g--", linewidth=1.5, alpha=0.7, label="−40 dB/decade")
    _a.set_ylabel("Magnitude (dB)")
    _a.set_title(r"Sallen-Key 2nd-Order Butterworth Lowpass ($f_c$ = 1 kHz, Q = 0.707)")
    _a.set_ylim(-80, 5)
    _a.legend(loc="lower left")
    _a.grid(True, alpha=0.3, which="both")
    _b.semilogx(_f, np.degrees(np.angle(_h)), "r-", linewidth=2)
    _b.axhline(y=-90, color="gray", linestyle=":", alpha=0.5)
    _b.axvline(x=_fc, color="red", linestyle=":", alpha=0.6)
    _b.set_xlabel("Frequency (Hz)")
    _b.set_ylabel("Phase (°)")
    _b.set_ylim(-180, 0)
    _b.grid(True, alpha=0.3, which="both")
    fig3.tight_layout()
    fig3
    return


# --- 13.6.2 Schmitt Trigger: Hysteresis ---

@app.cell
def _(P13, mo):
    _p = P13.SCHMITT
    _d = P13.schmitt()
    mo.md(
        f"""
        ## 13.6.2 Schmitt Trigger — Hysteresis Transfer Characteristic

        The non-inverting Schmitt trigger of Example 13.6.2 (V_OH = {_p['VOH']:g} V, V_OL = {_p['VOL']:g} V,
        R₁/R₂ = {_d['R1_over_R2']:g}, V_ref = {_d['Vref']:g} V) has V_TH = {_p['VTH']:.1f} V and V_TL = {_p['VTL']:.1f} V,
        a {_d['VH']:.1f} V hysteresis band that prevents output chatter on a noisy input.
        The output stays low until V_in rises past V_TH, then stays high until
        V_in falls below V_TL.
        """
    )
    return


@app.cell
def _(P13, np, plt):
    _p = P13.SCHMITT
    _vth, _vtl, _voh, _vol = _p["VTH"], _p["VTL"], _p["VOH"], _p["VOL"]
    _t = np.linspace(0, 4e-3, 4000)
    _vin = 2.5 + 1.5 * np.sin(2 * np.pi * 500 * _t)
    _vout = np.zeros_like(_vin)
    _high = False
    for _i in range(len(_vin)):
        if not _high and _vin[_i] >= _vth:
            _high = True
        elif _high and _vin[_i] <= _vtl:
            _high = False
        _vout[_i] = _voh if _high else _vol

    fig4, (_a, _b) = plt.subplots(1, 2, figsize=(13, 5.5))
    _a.plot([0, _vth], [_vol, _vol], "b-", linewidth=2.5, label=r"Input rising (low until $V_{\mathrm{TH}}$)")
    _a.plot([_vth, _vth], [_vol, _voh], "b-", linewidth=2.5)
    _a.plot([_vth, 5.0], [_voh, _voh], "k-", linewidth=2.5)
    _a.plot([5.0, _vtl], [_voh, _voh], "r-", linewidth=2.5, label=r"Input falling (high until $V_{\mathrm{TL}}$)")
    _a.plot([_vtl, _vtl], [_voh, _vol], "r-", linewidth=2.5)
    _a.plot([_vtl, 0], [_vol, _vol], "k-", linewidth=2.5)
    _a.annotate("", xy=(_vth, 3.4), xytext=(_vth, 1.6), arrowprops=dict(arrowstyle="-|>", color="blue", lw=2))
    _a.annotate("", xy=(_vtl, 1.6), xytext=(_vtl, 3.4), arrowprops=dict(arrowstyle="-|>", color="red", lw=2))
    _a.set_xlabel(r"$V_{\mathrm{in}}$ (V)")
    _a.set_ylabel(r"$V_{\mathrm{out}}$ (V)")
    _a.set_title("Hysteresis Loop")
    _a.set_xlim(-0.2, 5.2)
    _a.set_ylim(-0.8, 7.2)
    _a.legend(loc="upper left", fontsize=9)
    _a.grid(True, alpha=0.3)
    _b.plot(_t * 1e3, _vin, "b-", linewidth=1.5, label=r"$V_{\mathrm{in}}$")
    _b.plot(_t * 1e3, _vout, "r-", linewidth=1.8, alpha=0.8, label=r"$V_{\mathrm{out}}$")
    _b.axhline(y=_vth, color="blue", linestyle="--", alpha=0.5, label=r"$V_{\mathrm{TH}}$")
    _b.axhline(y=_vtl, color="red", linestyle="--", alpha=0.5, label=r"$V_{\mathrm{TL}}$")
    _b.set_xlabel("Time (ms)")
    _b.set_ylabel("Voltage (V)")
    _b.set_ylim(-0.8, 7.2)
    _b.set_title("Schmitt Trigger Time Response")
    _b.legend(loc="upper center", ncol=4, fontsize=9)
    _b.grid(True, alpha=0.3)
    fig4.tight_layout()
    fig4
    return


# --- 13.7.2 Slew Rate Limiting ---

@app.cell
def _(P13, mo):
    _p = P13.SLEW
    _d = P13.slew()
    mo.md(
        f"""
        ## 13.7.2 Slew Rate — Limited Square Wave Response

        An op-amp with a slew rate of {_p['SR']/1e6:g} V/μs cannot track the instantaneous edges
        of a {_p['f_square']/1e3:g} kHz, ±{_p['Vp']:g} V square wave. The output ramps linearly at the slew rate,
        taking {_d['t_full']*1e6:.3f} μs for the full {2*_p['Vp']:g} V swing; the 10–90% rise time is
        {_d['t_10_90']*1e6:.3f} μs, within the {_d['half_period']*1e6:g} μs half-period. At higher frequencies
        the output degrades toward a triangle wave.
        """
    )
    return


@app.cell
def _(P13, np, plt):
    _p = P13.SLEW
    _d = P13.slew()
    _sr, _vp = _p["SR"], _p["Vp"]
    _T = 1 / _p["f_square"]
    _t0 = 2e-6
    _t = np.linspace(0, 2.2 * _T, 22001)
    _ideal = np.where(((_t - _t0) % _T) < _T / 2, _vp, -_vp)
    _ideal[_t < _t0] = -_vp           # start in steady state at -10 V
    _out = np.empty_like(_t)
    _out[0] = -_vp
    _dt = _t[1] - _t[0]
    for _i in range(1, len(_t)):
        _dd = _ideal[_i] - _out[_i - 1]
        _out[_i] = _out[_i - 1] + np.sign(_dd) * min(abs(_dd), _sr * _dt)

    fig5, _ax = plt.subplots(figsize=(10, 5.5))
    _ax.plot(_t * 1e6, _ideal, "b--", linewidth=1, alpha=0.5, label="Ideal square wave")
    _ax.plot(_t * 1e6, _out, "r-", linewidth=2, label=f"Slew-limited output (SR = {_sr/1e6:g} V/μs)")
    for _lv in (-0.8 * _vp, 0.8 * _vp):
        _ax.axhline(_lv, color="gray", linestyle=":", alpha=0.6)
    _t10 = _t0 + 0.1 * 2 * _vp / _sr
    _t90 = _t0 + 0.9 * 2 * _vp / _sr
    _ax.annotate("", xy=(_t90 * 1e6, 0.8 * _vp), xytext=(_t10 * 1e6, 0.8 * _vp),
                 arrowprops=dict(arrowstyle="<->", color="green", lw=1.5))
    _ax.annotate(f"10–90% rise time = {_d['t_10_90']*1e6:.3f} μs", xy=((_t0 + _vp / _sr) * 1e6, 0),
                 xytext=(4.2, 12.0), fontsize=10, color="green",
                 arrowprops=dict(arrowstyle="->", color="green"))
    _ax.set_xlabel("Time (μs)")
    _ax.set_ylabel("Voltage (V)")
    _ax.set_ylim(-17, 15.5)
    _ax.set_title(f"Slew Rate Limiting: {_p['f_square']/1e3:g} kHz, ±{_vp:g} V, SR = {_sr/1e6:g} V/μs")
    _ax.legend(loc="lower center", ncol=2)
    _ax.grid(True, alpha=0.3)
    fig5.tight_layout()
    fig5
    return


# --- 13.2.5 Log Amplifier Transfer Curve ---

@app.cell
def _(P13, mo):
    _p = P13.LOG_AMP
    _d = P13.log_amp()
    mo.md(
        f"""
        ## 13.2.5 Log Amplifier — Logarithmic Transfer Curve

        A log amplifier with a BJT feedback element (I_S = 10⁻¹⁴ A, R_in = {_p['Rin']/1e3:g} kΩ)
        produces V_out = −(kT/q) × ln(V_in / (I_S × R_in)), with kT/q = {_p['kT_q']*1e3:.2f} mV at 25 °C.
        The output changes by {abs(_d['per_decade'])*1e3:.1f} mV per decade of input (falling as the input
        rises), compressing a 3-decade input range into
        {abs(_d['Vout'][-1] - _d['Vout'][0])*1e3:.0f} mV of output swing.
        """
    )
    return


@app.cell
def _(P13, np, plt):
    _p = P13.LOG_AMP
    _d = P13.log_amp()
    _vin = np.logspace(-2, 1, 500)
    _vout = -_p["kT_q"] * np.log(_vin / _p["Rin"] / _p["IS"])

    fig_log, _ax = plt.subplots(figsize=(10, 5.5))
    _ax.semilogx(_vin, _vout * 1000, "b-", linewidth=2,
                 label=r"$V_{\mathrm{out}} = -(kT/q)\,\ln(V_{\mathrm{in}}/(I_S R_{\mathrm{in}}))$")
    for _i, (_v, _vo) in enumerate(zip(_p["Vin"], _d["Vout"])):
        _last = _i == len(_p["Vin"]) - 1
        _ax.plot(_v, _vo * 1000, "ro", markersize=8, zorder=5)
        _ax.annotate(f"{_vo*1000:.0f} mV".replace("-", "\u2212"), xy=(_v, _vo * 1000),
                     xytext=((-12, -4) if _last else (10, 6)), textcoords="offset points",
                     ha=("right" if _last else "left"), va=("top" if _last else "bottom"),
                     fontsize=10, color="red")
    _ax.text(0.012, -640, f"\u2212{abs(_d['per_decade'])*1e3:.1f} mV/decade", fontsize=11, color="green",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.9))
    _ax.set_xlabel(r"$V_{\mathrm{in}}$ (V)")
    _ax.set_ylabel(r"$V_{\mathrm{out}}$ (mV)")
    _ax.set_ylim(-680, -440)
    _ax.set_title(r"Log Amplifier Transfer Curve ($I_S$ = 10$^{-14}$ A, $R_{\mathrm{in}}$ = 10 kΩ, T = 25 °C)")
    _ax.legend(loc="upper right")
    _ax.grid(True, alpha=0.3, which="both")
    fig_log.tight_layout()
    fig_log
    return


# --- 13.5.4 MFB Bandpass Filter Frequency Response ---

@app.cell
def _(P13, mo):
    _p = P13.MFB
    _d = P13.mfb()
    mo.md(
        f"""
        ## 13.5.4 Multiple Feedback (MFB) Bandpass Filter

        The MFB bandpass of Example 13.5.4 — f₀ = {_p['f0']/1e3:g} kHz, Q = {_p['Q']:g}, midband gain |A₀| = {_p['A0']:g}
        (C = {_p['C']*1e9:g} nF, R₁ = {_d['R1']/1e3:.2f} kΩ, R₂ = {_d['R2']/1e3:.1f} kΩ, R₃ = {_d['R3']:.0f} Ω) — peaks at
        {_d['peak_dB']:.0f} dB with BW = f₀/Q = {_d['BW']:.0f} Hz; the exact −3 dB points are
        {_d['fL']:,.0f} Hz and {_d['fH']:,.0f} Hz. The curve below is computed from those parts.
        """
    )
    return


@app.cell
def _(P13, np, plt):
    _p = P13.MFB
    _d = P13.mfb()
    _f = np.logspace(np.log10(200), np.log10(20000), 2000)
    _h = np.array([P13.mfb_response(_d["R1"], _d["R2"], _d["R3"], _p["C"], _x) for _x in _f])
    _lvl = _d["peak_dB"] - 3

    fig_mfb, _ax = plt.subplots(figsize=(10, 5.5))
    _ax.semilogx(_f, 20 * np.log10(np.abs(_h)), "b-", linewidth=2, label=f"MFB bandpass (Q = {_p['Q']:g})")
    _ax.plot(_p["f0"], _d["peak_dB"], "ro", markersize=8, zorder=5)
    _ax.annotate(f"f₀ = {_p['f0']/1e3:g} kHz, |A₀| = {_p['A0']:g} ({_d['peak_dB']:.0f} dB)",
                 xy=(_p["f0"], _d["peak_dB"]), xytext=(_p["f0"] * 1.35, _d["peak_dB"] + 2.2),
                 fontsize=10, color="red", arrowprops=dict(arrowstyle="->", color="red"))
    _ax.axhline(y=_lvl, color="green", linestyle=":", alpha=0.7, label=f"−3 dB level ({_lvl:.0f} dB)")
    for _fx in (_d["fL"], _d["fH"]):
        _ax.axvline(x=_fx, color="green", linestyle=":", alpha=0.5)
    _ax.annotate("", xy=(_d["fH"], _lvl), xytext=(_d["fL"], _lvl),
                 arrowprops=dict(arrowstyle="<->", color="green", lw=1.5))
    _ax.text(_d["fL"] * 0.95, _lvl + 0.6, f"BW = {_d['BW']:.0f} Hz\n{_d['fL']:,.0f}–{_d['fH']:,.0f} Hz",
             ha="right", va="bottom", fontsize=10, color="green")
    _ax.set_xlabel("Frequency (Hz)")
    _ax.set_ylabel("Magnitude (dB)")
    _ax.set_title(f"MFB Bandpass Filter (f₀ = {_p['f0']/1e3:g} kHz, Q = {_p['Q']:g}, |A₀| = {_p['A0']:g})")
    _ax.set_ylim(-18, 27)
    _ax.legend(loc="center right")
    _ax.grid(True, alpha=0.3, which="both")
    fig_mfb.tight_layout()
    fig_mfb
    return


# --- 13.5.5 Notch Filter Frequency Response ---

@app.cell
def _(P13, mo):
    _p = P13.NOTCH
    _d = P13.notch()
    mo.md(
        f"""
        ## 13.5.5 Active Twin-T Notch Filter — 60 Hz Rejection

        An active Twin-T notch filter with f₀ = {_p['f0']:g} Hz and bootstrap fraction
        k = {_p['k']:g} achieves Q = {_d['Q']:.2f} and BW = {_d['BW']:.1f} Hz. The deep notch at {_p['f0']:g} Hz
        rejects power-line hum while preserving adjacent frequencies; the notch depth
        itself is set by how well the Twin-T parts match.
        """
    )
    return


@app.cell
def _(P13, np, plt):
    _p = P13.NOTCH
    _d = P13.notch()
    _f0 = _p["f0"]
    _f = np.linspace(1, 200, 5000)
    _s = 1j * _f / _f0
    _h = (_s**2 + 1) / (_s**2 + _s / _d["Q"] + 1)

    fig_notch, _ax = plt.subplots(figsize=(10, 5))
    _ax.plot(_f, 20 * np.log10(np.abs(_h)), "b-", linewidth=2)
    _ax.axvline(x=_f0, color="red", linestyle="--", alpha=0.6, label=f"f₀ = {_f0:g} Hz")
    _ax.axvspan(_f0 - _d["BW"] / 2, _f0 + _d["BW"] / 2, alpha=0.15, color="orange",
                label=f"BW = {_d['BW']:.1f} Hz (Q = {_d['Q']:.2f})")
    _ax.axhline(y=-3, color="gray", linestyle=":", alpha=0.5, label="−3 dB")
    _ax.set_xlabel("Frequency (Hz)")
    _ax.set_ylabel("Magnitude (dB)")
    _ax.set_title(f"Active Twin-T Notch Filter (f₀ = {_f0:g} Hz, k = {_p['k']:g})")
    _ax.set_ylim(-50, 5)
    _ax.legend(loc="lower right")
    _ax.grid(True, alpha=0.3)
    fig_notch.tight_layout()
    fig_notch
    return


# --- 13.6.4 Relaxation Oscillator Waveforms ---

@app.cell
def _(P13, mo):
    _p = P13.RELAXATION
    _d = P13.relaxation()
    mo.md(
        f"""
        ## 13.6.4 Relaxation Oscillator — Capacitor and Output Waveforms

        An astable multivibrator with R = {_p['R']/1e3:g} kΩ, C = {_p['C']*1e9:g} nF, and β = {_d['beta']:g} (R₁ = R₂)
        oscillates at f = 1/(2RC ln(3)) = {_d['f']:,.0f} Hz. The capacitor charges
        exponentially between ±{_d['VT']:g} V thresholds while the output is a ±{_p['Vsat']:g} V square wave.
        """
    )
    return


@app.cell
def _(P13, np, plt):
    _p = P13.RELAXATION
    _d = P13.relaxation()
    _tau = _p["R"] * _p["C"]
    _vth, _vtl = _d["VT"], -_d["VT"]
    _vs = _p["Vsat"]
    _dt = 0.5e-6
    _t = np.arange(0, 4 / _d["f"], _dt)
    _vc = np.zeros_like(_t)
    _vo = np.zeros_like(_t)
    _vc[0] = _vtl
    _vo[0] = _vs
    for _i in range(1, len(_t)):
        _tg = _vo[_i - 1]
        _vc[_i] = _tg + (_vc[_i - 1] - _tg) * np.exp(-_dt / _tau)
        if _vo[_i - 1] > 0 and _vc[_i] >= _vth:
            _vo[_i] = -_vs
        elif _vo[_i - 1] < 0 and _vc[_i] <= _vtl:
            _vo[_i] = _vs
        else:
            _vo[_i] = _vo[_i - 1]

    fig_relax, (_a, _b) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    _a.plot(_t * 1e3, _vo, "r-", linewidth=1.5, label=r"$V_{\mathrm{out}}$ (square wave)")
    _a.set_ylabel(r"$V_{\mathrm{out}}$ (V)")
    _a.set_title(f"Relaxation Oscillator Output (f = {_d['f']:,.0f} Hz)")
    _a.set_ylim(-15, 15)
    _a.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    _a.grid(True, alpha=0.3)
    _b.plot(_t * 1e3, _vc, "b-", linewidth=2, label=r"$V_C$ (exponential)")
    _b.axhline(y=_vth, color="red", linestyle="--", alpha=0.6, label=r"$V_{\mathrm{TH}}$ = +%.0f V" % _vth)
    _b.axhline(y=_vtl, color="blue", linestyle="--", alpha=0.6, label=r"$V_{\mathrm{TL}}$ = −%.0f V" % _vth)
    _b.set_xlabel("Time (ms)")
    _b.set_ylabel(r"$V_C$ (V)")
    _b.set_ylim(-9, 9)
    _b.set_title(f"Capacitor Voltage (R = {_p['R']/1e3:g} kΩ, C = {_p['C']*1e9:g} nF, β = {_d['beta']:g})")
    _b.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    _b.grid(True, alpha=0.3)
    fig_relax.tight_layout()
    fig_relax
    return


if __name__ == "__main__":
    app.run()
