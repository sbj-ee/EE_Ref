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
        # Chapter 8: Signal Processing — Example Visualizations

        Interactive graphs for selected example problems from Chapter 8,
        covering Fourier analysis, digital filters, and spectral analysis.
        """
    )
    return


# --- 8.2.1 Fourier Series: Square wave harmonics ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 8.2.1 Fourier Series — Square Wave Harmonics

        A ±5 V square wave (amplitude A = 5 V) at 500 Hz is decomposed into its first three
        non-zero harmonics (1st, 3rd, 5th). Each harmonic is a sine wave with amplitude
        4A/(nπ): 6.366 V, 2.122 V and 1.273 V. The composite of three harmonics begins to approximate the square wave.
        """
    )
    return


@app.cell
def _(np, plt):
    # Same code as scripts/generate_images.py, so the notebook and book figure agree.
    def _make():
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
        return fig

    fig1 = _make()
    fig1
    return


# --- 8.2.2 Fourier Transform: Rectangular pulse and sinc spectrum ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 8.2.2 Fourier Transform — Rectangular Pulse Spectrum

        A rectangular pulse x(t) = 1 for |t| ≤ 0.5 ms has a Fourier Transform
        that is a sinc function. The first null (zero crossing) occurs at f = 1 kHz,
        equal to 1/pulse_width.
        """
    )
    return


@app.cell
def _(np, plt):
    # Time domain: rectangular pulse
    t_pulse = np.linspace(-2e-3, 2e-3, 1000)
    pulse_width = 1e-3  # total width = 1 ms (±0.5 ms)
    x_pulse = np.where(np.abs(t_pulse) <= pulse_width / 2, 1.0, 0.0)

    # Frequency domain: sinc spectrum
    f_spec = np.linspace(-5000, 5000, 2000)
    # X(f) = pulse_width * sinc(f * pulse_width)
    X_spec = pulse_width * np.sinc(f_spec * pulse_width)

    fig2, (ax2a, ax2b) = plt.subplots(2, 1, figsize=(10, 7))

    ax2a.plot(t_pulse * 1e3, x_pulse, "b-", linewidth=2)
    ax2a.fill_between(t_pulse * 1e3, x_pulse, alpha=0.2)
    ax2a.set_xlabel("Time (ms)")
    ax2a.set_ylabel("Amplitude")
    ax2a.set_title("Rectangular Pulse (width = 1 ms)")
    ax2a.set_ylim(-0.2, 1.3)
    ax2a.grid(True, alpha=0.3)

    ax2b.plot(f_spec / 1e3, np.abs(X_spec) * 1e3, "r-", linewidth=2)
    ax2b.axvline(x=1, color="green", linestyle="--", alpha=0.7, label="First null at 1 kHz")
    ax2b.axvline(x=-1, color="green", linestyle="--", alpha=0.7)
    ax2b.set_xlabel("Frequency (kHz)")
    ax2b.set_ylabel("|X(f)| (mV·s → mV at 1 kHz)")
    ax2b.set_title("Magnitude Spectrum |X(f)| = τ|sinc(fτ)|")
    ax2b.legend()
    ax2b.grid(True, alpha=0.3)

    fig2.tight_layout()
    fig2
    return


# --- 8.2.3 DFT: Discrete frequency bins ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 8.2.3 Discrete Fourier Transform — Frequency Bins

        A 256-point DFT at f_s = 8 kHz has frequency resolution Δf = 31.25 Hz.
        A 1500 Hz tone appears at bin k = 48 (= 1500 / 31.25). The stem plot shows
        the discrete nature of the DFT spectrum.
        """
    )
    return


@app.cell
def _(np, plt):
    # Same code as scripts/generate_images.py, so the notebook and book figure agree.
    def _make():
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
        return fig

    fig3 = _make()
    fig3
    return


# --- 8.5.1 FIR Filter: Lowpass magnitude response ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 8.5.1 FIR Filter — 4-Tap Moving Average

        The 4-tap moving average y[n] = 0.25(x[n] + x[n−1] + x[n−2] + x[n−3]) from
        Example 8.5.1 is a simple FIR lowpass filter. Its magnitude response is
        −3 dB at about 0.114f_s and has nulls at f_s/4 and f_s/2.
        """
    )
    return


@app.cell
def _(np, plt):
    # Same code as scripts/generate_images.py, so the notebook and book figure agree.
    def _make():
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
        return fig

    fig4 = _make()
    fig4
    return


# --- 8.5.2 IIR Filter: First-order lowpass ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 8.5.2 IIR Filter — First-Order Lowpass

        A first-order IIR lowpass filter H(z) = 0.1 / (1 − 0.9z⁻¹) has a pole at
        z = 0.9. The magnitude response rolls off from unity at DC to strong attenuation
        at the Nyquist frequency.
        """
    )
    return


@app.cell
def _(np, plt):
    # Same code as scripts/generate_images.py, so the notebook and book figure agree.
    def _make():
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
        return fig

    fig5 = _make()
    fig5
    return


# --- 8.6.1 PSD: White noise power spectral density ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 8.6.1 Power Spectral Density — White Noise

        White noise with PSD = 2 × 10⁻⁶ V²/Hz over a 10 kHz bandwidth produces
        total noise power of 0.02 V² (RMS voltage = 141 mV). Reducing the measurement
        bandwidth to 1 kHz cuts the total noise power to 0.002 V² (RMS = 44.7 mV).
        """
    )
    return


@app.cell
def _(np, plt):
    # Same code as scripts/generate_images.py, so the notebook and book figure agree.
    def _make():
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
        return fig

    fig6 = _make()
    fig6
    return


# --- 8.1.5 Sampling Theorem and Aliasing ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 8.1.5 Sampling Theorem and Aliasing

        An audio signal sampled at f_s = 44.1 kHz (CD standard) has a Nyquist frequency
        of 22.05 kHz. A 25 kHz ultrasonic tone that leaks past the anti-aliasing filter
        aliases to f_alias = 44,100 − 25,000 = 19,100 Hz — an audible artifact
        indistinguishable from a genuine 19.1 kHz tone. The samples lie on a
        phase-inverted 19.1 kHz sinusoid, because a tone above f_s/2 folds back with
        its phase reversed.
        """
    )
    return


@app.cell
def _(np, plt):
    # Same code as scripts/generate_images.py, so the notebook and book figure agree.
    def _make():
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
        return fig

    fig7 = _make()
    fig7
    return


# --- 8.2.6 Hilbert Transform and Analytic Signals ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 8.2.6 Hilbert Transform — Envelope Extraction

        An amplitude-modulated vibration signal x(t) = (1 + 0.5 cos(2π·8t)) × cos(2π·200t)
        has a 200 Hz carrier modulated at 8 Hz. The analytic signal z(t) = x(t) + jx̂(t)
        recovers the envelope A(t) = |z(t)| = 1 + 0.5 cos(2π·8t) cleanly. As in
        Example 8.2.6, N = 1024 samples at f_s = 2048 Hz are used.
        """
    )
    return


@app.cell
def _(np, plt):
    # Same code as scripts/generate_images.py, so the notebook and book figure agree.
    def _make():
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
        return fig

    fig8 = _make()
    fig8
    return


# --- 8.4.4 Bilinear Transform ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 8.4.4 Bilinear Transform — Analog vs Digital Filter

        A first-order analog lowpass prototype with cutoff at 2 kHz is digitized using the
        bilinear transform at f_s = 10 kHz. Pre-warping places the −3 dB point exactly at
        2 kHz in the digital domain. The frequency warping compresses the infinite analog
        axis into [0, f_s/2].
        """
    )
    return


@app.cell
def _(np, plt):
    # Same code as scripts/generate_images.py, so the notebook and book figure agree.
    def _make():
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
        return fig

    fig9 = _make()
    fig9
    return


# --- 8.5.7 Allpass Filter — Group Delay Equalization ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 8.5.7 Allpass Filter — Group Delay Equalization

        An allpass filter has unity magnitude at all frequencies (|H(e^jω)| = 1)
        but reshapes the phase response. As in Example 8.5.7, two second-order
        sections, (a₁, a₂) = (−1.34, 0.49) and (−0.89, 0.52), flatten the passband
        group delay of a 4th-order 0.5 dB Chebyshev I lowpass (edge 0.4π) from
        1.86–7.06 samples to about 10.7 ± 0.5 samples.
        """
    )
    return


@app.cell
def _(np, plt):
    # Same code as scripts/generate_images.py, so the notebook and book figure agree.
    def _make():
        def _gd_poly(c, w):
            """Group delay (samples) contributed by polynomial c[0] + c[1]z^-1 + ..."""
            c=np.asarray(c, dtype=float); k=np.arange(len(c))
            E=np.exp(-1j*np.outer(w, k))
            return np.real((E@(k*c))/(E@c))

        def grp_delay(b, a, w):
            """Group delay of H(z) = B(z)/A(z) in samples, evaluated analytically."""
            return _gd_poly(b, w)-_gd_poly(a, w)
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
        return fig

    fig10 = _make()
    fig10
    return


# --- 8.6.6 Wavelet Transform — Multi-Level DWT Decomposition ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 8.6.6 Wavelet Transform — db4 Decomposition and Denoising

        A 3-level discrete wavelet transform decomposes a signal (f_s = 8 kHz) into
        frequency bands by iteratively splitting the approximation coefficients.
        Each level halves the bandwidth: Level 1 detail = 2–4 kHz,
        Level 2 = 1–2 kHz, Level 3 = 0.5–1 kHz, Level 3 approx = 0–0.5 kHz.
        As in Example 8.6.6, a db4 wavelet is used on a noisy signal (σ = 0.5), and
        the details are soft-thresholded at λ = σ√(2 ln N) = 1.862 to denoise it.
        """
    )
    return


@app.cell
def _(np, plt):
    # Same code as scripts/generate_images.py, so the notebook and book figure agree.
    def _make():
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
        return fig

    fig11 = _make()
    fig11
    return


if __name__ == "__main__":
    app.run()
