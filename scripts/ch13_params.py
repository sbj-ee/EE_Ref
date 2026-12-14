"""Single source of truth for the Chapter 13 figure parameters.

Every Chapter 13 plot that illustrates a worked example takes its numbers from
here: scripts/generate_images.py (static PNGs), scripts/13_op_amps.py (marimo
notebook) and tests/check_ch13_figure_params.py (parity test against the
example text in Chapter-13.md).  Change a value here and the parity test will
fail until the example text, the figure and the notebook agree again.

Pure Python (no numpy) so the parity test runs under the plain system python3.
Units are SI (ohms, farads, hertz, volts, seconds) unless the name says otherwise.
"""
import math

# Boltzmann constant / electron charge at 25 C (298.15 K), V
KT_Q_25C = 1.380649e-23 * 298.15 / 1.602176634e-19      # 0.025693 V

# Example 13.1.2 -- open-loop vs closed-loop gain (GBW Bode, Figure 13.1.2)
GBW_BODE = dict(example='13.1.2', A_OL=200_000, GBW=5e6, gains=(100, 10))

# Example 13.2.3 -- integrator step response (Figure 13.2.3)
INTEGRATOR = dict(example='13.2.3', R=10e3, C=100e-9, Vin=-2.0, Vrail=12.0)

# Example 13.2.4 -- differentiator with a triangle input (Figure 13.2.4)
DIFFERENTIATOR = dict(example='13.2.4', Rf=100e3, C=10e-9, Vpp=4.0, period=2e-3)

# Example 13.2.5 -- log amplifier transfer curve (Figure 13.2.5)
LOG_AMP = dict(example='13.2.5', IS=1e-14, Rin=10e3, kT_q=round(KT_Q_25C, 6),
               Vin=(0.01, 0.1, 1.0, 10.0))

# Example 13.3.3 -- photodiode TIA compensation (Figure 13.3.3)
# A_OL0 (DC open-loop gain) is not given in the example; 1e5 (100 dB) is
# assumed for the plot only and does not affect any number in the text.
TIA = dict(example='13.3.3', Cin=25e-12, Rf=100e3, GBW=10e6, Cf=2.0e-12, A_OL0=1e5)

# Example 13.4.3 -- high-side current sense (Figure 13.4.3)
CURRENT_SENSE = dict(example='13.4.3', Vbus=48.0, Rshunt=0.010, gain=20, I=20.0)

# Example 13.5.2 -- unity-gain Sallen-Key Butterworth lowpass (Figure 13.5.2)
SALLEN_KEY = dict(example='13.5.2', fc=1000.0, C2=10e-9)

# Example 13.5.4 -- MFB bandpass (Figures 13.5.4a/13.5.4)
MFB = dict(example='13.5.4', f0=2000.0, Q=5.0, A0=10.0, C=10e-9)

# Example 13.5.5 -- active Twin-T notch (Figure 13.5.5)
NOTCH = dict(example='13.5.5', f0=60.0, C=100e-9, k=0.96)

# Example 13.6.2 -- non-inverting Schmitt trigger (Figure 13.6.2)
SCHMITT = dict(example='13.6.2', VOH=5.0, VOL=0.0, VTH=3.0, VTL=2.0, R2=10e3)

# Example 13.6.3 -- Wien network (Figure 13.6.3)
WIEN = dict(example='13.6.3', f0=10e3, C=1.5e-9)

# Example 13.6.4 -- astable multivibrator (Figure 13.6.4)
RELAXATION = dict(example='13.6.4', R=22e3, C=10e-9, R1=10e3, R2=10e3, Vsat=12.0)

# Problem 13.6.6 -- Schmitt + integrator triangle generator (Figure 13.6.4b notes)
TRIANGLE = dict(problem='13.6.6', R=47e3, C=10e-9, R1=10e3, R2=20e3, Vsat=12.0)

# Example 13.7.2 -- slew-rate-limited square wave (Figure 13.7.2)
SLEW = dict(example='13.7.2', SR=13e6, Vp=10.0, f_square=100e3)

# Example 13.7.5 -- input-referred noise vs source resistance (Figure 13.7.5)
NOISE = dict(example='13.7.5', en=4e-9, i_n=1.2e-12, Rs=1e3, four_kT=1.66e-20,
             gain=100, bw=10e3)


# ---------------------------------------------------------------- derived values
def gbw_bode():
    p = GBW_BODE
    return dict(fp=p['GBW'] / p['A_OL'],
                f3dB=tuple(p['GBW'] / g for g in p['gains']),
                A_OL_dB=20 * math.log10(p['A_OL']))


def integrator():
    p = INTEGRATOR
    rate = -p['Vin'] / (p['R'] * p['C'])            # V/s
    return dict(tau=p['R'] * p['C'], rate=rate, t_rail=p['Vrail'] / rate)


def differentiator():
    p = DIFFERENTIATOR
    slope = p['Vpp'] / (p['period'] / 2)
    return dict(f=1 / p['period'], slope=slope, Vout=p['Rf'] * p['C'] * slope)


def log_amp():
    p = LOG_AMP
    vout = tuple(-p['kT_q'] * math.log(v / (p['Rin'] * p['IS'])) for v in p['Vin'])
    return dict(Vout=vout, per_decade=-p['kT_q'] * math.log(10))


def tia():
    p = TIA
    Rf, Cin, Cf, GBW = p['Rf'], p['Cin'], p['Cf'], p['GBW']
    return dict(Cf_opt=math.sqrt(Cin / (2 * math.pi * Rf * GBW)),
                f3dB=1 / (2 * math.pi * Rf * Cf),
                fp=math.sqrt(GBW / (2 * math.pi * Rf * Cin)),
                fz_noCf=1 / (2 * math.pi * Rf * Cin),
                fz=1 / (2 * math.pi * Rf * (Cin + Cf)),
                hf_noise_gain=1 + Cin / Cf)


def tia_phase_margin(with_cf=True):
    """Phase margin of the TIA loop (single-pole op amp), found numerically."""
    p = TIA
    Rf, Cin, GBW, A0 = p['Rf'], p['Cin'], p['GBW'], p['A_OL0']
    Cf = p['Cf'] if with_cf else 0.0
    fpa = GBW / A0

    def loop(f):
        s = 2j * math.pi * f
        a = A0 / (1 + s / (2 * math.pi * fpa))
        beta = (1 + s * Rf * Cf) / (1 + s * Rf * (Cin + Cf))
        return a * beta
    lo, hi = 1e3, 1e9                               # |T| = 1 by bisection (log f)
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if abs(loop(mid)) > 1:
            lo = mid
        else:
            hi = mid
    t = loop(lo)
    import cmath
    return dict(fc=lo, pm=180 + math.degrees(cmath.phase(t)))


def current_sense():
    p = CURRENT_SENSE
    vs = p['I'] * p['Rshunt']
    return dict(Vshunt=vs, Vout=vs * p['gain'])


def sallen_key():
    p = SALLEN_KEY
    C1 = 2 * p['C2']
    R = 1 / (2 * math.pi * p['fc'] * math.sqrt(C1 * p['C2']))
    return dict(C1=C1, R=R, Q=math.sqrt(C1 / p['C2']) / 2)


def mfb():
    p = MFB
    f0, Q, A0, C = p['f0'], p['Q'], p['A0'], p['C']
    R2 = Q / (math.pi * f0 * C)
    R1 = R2 / (2 * A0)
    R13 = R2 / (4 * Q * Q)
    R3 = 1 / (1 / R13 - 1 / R1)
    k = math.sqrt(1 + 1 / (4 * Q * Q))
    return dict(R1=R1, R2=R2, R3=R3, BW=f0 / Q,
                fL=f0 * (k - 1 / (2 * Q)), fH=f0 * (k + 1 / (2 * Q)),
                peak_dB=20 * math.log10(A0))


def mfb_response(R1, R2, R3, C, f):
    """|H| and phase of the MFB bandpass for parts R1, R2, R3, C (equal C)."""
    s = 2j * math.pi * f
    num = -s / (R1 * C)
    den = s * s + s * 2 / (R2 * C) + (R1 + R3) / (R1 * R2 * R3 * C * C)
    return num / den


def notch():
    p = NOTCH
    return dict(R=1 / (2 * math.pi * p['f0'] * p['C']), Q=1 / (4 * (1 - p['k'])),
                BW=p['f0'] * 4 * (1 - p['k']))


def schmitt():
    p = SCHMITT
    ratio = (p['VTH'] - p['VTL']) / (p['VOH'] - p['VOL'])
    vref = (p['VTH'] * p['VOH'] - p['VTL'] * p['VOL']) / (
        p['VOH'] - p['VOL'] + p['VTH'] - p['VTL'])
    return dict(R1_over_R2=ratio, Vref=vref, R1=ratio * p['R2'],
                VH=p['VTH'] - p['VTL'])


def wien():
    p = WIEN
    return dict(R=1 / (2 * math.pi * p['f0'] * p['C']), beta0=1 / 3)


def relaxation():
    p = RELAXATION
    beta = p['R2'] / (p['R1'] + p['R2'])
    f = 1 / (2 * p['R'] * p['C'] * math.log((1 + beta) / (1 - beta)))
    return dict(beta=beta, f=f, VT=beta * p['Vsat'])


def triangle():
    p = TRIANGLE
    return dict(f=p['R2'] / (4 * p['R'] * p['C'] * p['R1']),
                Vpp=2 * p['Vsat'] * p['R1'] / p['R2'])


def slew():
    p = SLEW
    dv = 2 * p['Vp']
    return dict(f_fp=p['SR'] / (2 * math.pi * p['Vp']), t_full=dv / p['SR'],
                t_10_90=0.8 * dv / p['SR'], half_period=0.5 / p['f_square'])


def noise():
    p = NOISE
    en, i_n, R, k4 = p['en'], p['i_n'], p['Rs'], p['four_kT']
    total = math.sqrt(en ** 2 + (i_n * R) ** 2 + k4 * R)
    return dict(eR=math.sqrt(k4 * R), ein=i_n * R, total=total,
                R_thermal_eq_en=en ** 2 / k4,          # sqrt(4kTR) = e_n
                R_in_eq_en=en / i_n,                   # i_n R = e_n
                R_in_eq_thermal=k4 / i_n ** 2)         # i_n R = sqrt(4kTR)
