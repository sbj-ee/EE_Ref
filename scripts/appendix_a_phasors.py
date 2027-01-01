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

    # Shared Appendix A figure code (scripts/appa_figures.py), the same source
    # used by scripts/generate_appa_figures.py and scripts/generate_images.py.
    # The notebook may be run as "python scripts/appendix_a_phasors.py",
    # through "marimo export html", or from another working directory, so put
    # this file's own directory on sys.path rather than relying on the cwd.
    try:
        _nb_dir = str(mo.notebook_dir() or "")
    except Exception:
        _nb_dir = ""
    if not _nb_dir:
        _nb_dir = os.path.dirname(os.path.abspath(__file__))
    if _nb_dir not in sys.path:
        sys.path.insert(0, _nb_dir)
    import appa_figures as appa
    return appa, mo, np, plt


@app.cell
def _(mo):
    mo.md(
        """
        # Appendix A: Imaginary Numbers and Phasors — Visualizations

        Graphs for the examples and a problem from Appendix A,
        showing complex plane plots, phasor diagrams, and power triangles.
        These are the same figures as in the book.
        """
    )
    return


# --- A.1.2 Powers of j as Counterclockwise 90° Rotations ---

@app.cell
def _(mo):
    mo.md(
        """
        ## Figure A.1.2: Powers of j as Counterclockwise 90° Rotations

        Figure A.1.2 shows the powers of j on the complex plane: each multiplication by j rotates the number 90° counterclockwise, and four such rotations return to the starting point.
        """
    )
    return


@app.cell
def _(appa):
    fig_a_1_2 = appa.fig_a_1_2()
    fig_a_1_2
    return


# --- A.2.2 Complex Addition and Multiplication (Example A.2.2) ---

@app.cell
def _(mo):
    mo.md(
        """
        ## Figure A.2.2: Complex Addition and Multiplication (Example A.2.2)

        Figure A.2.2 shows these operations geometrically. In panel (a), Z₂ is placed at the tip of Z₁ to give the sum 9 + j2. In panel (b), multiplying Z₁ by Z₂ scales its magnitude by |Z₂| and rotates it clockwise by 18.43°, giving 26 + j18.
        """
    )
    return


@app.cell
def _(appa):
    fig_a_2_2 = appa.fig_a_2_2()
    fig_a_2_2
    return


# --- A.2.3 Complex Conjugate as Reflection Across the Real Axis (Example A.2.3) ---

@app.cell
def _(mo):
    mo.md(
        r"""
        ## Figure A.2.3: Complex Conjugate as Reflection Across the Real Axis (Example A.2.3)

        Figure A.2.3 shows Z = 5 + j12 and its conjugate Z\* = 5 − j12 as mirror images across the real axis.
        """
    )
    return


@app.cell
def _(appa):
    fig_a_2_3 = appa.fig_a_2_3()
    fig_a_2_3
    return


# --- A.3.1 Complex Plane: Polar Form ---

@app.cell
def _(mo):
    mo.md(
        """
        ## Figure A.3.1: Complex Plane: Polar Form

        Therefore Z = 5∠126.87°. Figure A.3.1 shows this complex number and its angle on the complex plane.
        """
    )
    return


@app.cell
def _(appa):
    fig_a_3_1 = appa.fig_a_3_1()
    fig_a_3_1
    return


# --- A.4.1 Rotating Phasor and Its Real-Part Projection (Example A.4.1) ---

@app.cell
def _(mo):
    mo.md(
        """
        ## Figure A.4.1: Rotating Phasor and Its Real-Part Projection (Example A.4.1)

        Figure A.4.1 shows the phasor of Example A.4.1, of length V(m) = 170 V, rotating counterclockwise at angular frequency ω. At t = 0 its angle is φ = 30°, and its projection onto the real axis traces the cosine waveform v(t) = V(m) cos(ωt + φ) as time advances.
        """
    )
    return


@app.cell
def _(appa):
    fig_a_4_1 = appa.fig_a_4_1()
    fig_a_4_1
    return


# --- A.4.2 Peak and RMS Values of the Same Sinusoid (Example A.4.2) ---

@app.cell
def _(mo):
    mo.md(
        """
        ## Figure A.4.2: Peak and RMS Values of the Same Sinusoid (Example A.4.2)

        Figure A.4.2 compares the peak and RMS representations of the first signal in Example A.4.2. Both phasors have the same angle, −45°; the RMS phasor is shorter by a factor of √2. The RMS phasor is drawn slightly offset from the peak phasor so that both are visible.
        """
    )
    return


@app.cell
def _(appa):
    fig_a_4_2 = appa.fig_a_4_2()
    fig_a_4_2
    return


# --- A.4.3 Phasor Addition ---

@app.cell
def _(mo):
    mo.md(
        """
        ## Figure A.4.3: Phasor Addition

        Note that the combined voltage (116.6 V) is less than the arithmetic sum (100 + 60 = 160 V) because the sources are 90° out of phase. Figure A.4.3 shows the head-to-tail addition of V₁ and V₂ and their resultant.
        """
    )
    return


@app.cell
def _(appa):
    fig_a_4_3 = appa.fig_a_4_3()
    fig_a_4_3
    return


# --- A.4.4 Series RL Phasor Diagram ---

@app.cell
def _(mo):
    mo.md(
        """
        ## Figure A.4.4: Series RL Phasor Diagram

        On the phasor diagram, the current phasor (reference) points along the positive real axis. V(R) is aligned with the current, V(L) points straight up (90° ahead), and V(total) is the diagonal of the rectangle formed by V(R) and V(L), at 53.13° above the real axis. Figure A.4.4 shows these phasors; the current is drawn below the real axis, at a separate scale, so that it remains visible.
        """
    )
    return


@app.cell
def _(appa):
    fig_a_4_4 = appa.fig_a_4_4()
    fig_a_4_4
    return


# --- A.5.1 Impedance Triangle for a Series RLC Circuit (Example A.5.1) ---

@app.cell
def _(mo):
    mo.md(
        """
        ## Figure A.5.1: Impedance Triangle for a Series RLC Circuit (Example A.5.1)

        Figure A.5.1 shows the impedance triangle: the resistance R = 100 Ω and the net reactance X = X(L) − X(C) = 59.65 Ω form the sides, and the impedance magnitude |Z| = 116.4 Ω is the hypotenuse.
        """
    )
    return


@app.cell
def _(appa):
    fig_a_5_1 = appa.fig_a_5_1()
    fig_a_5_1
    return


# --- A.5.2 Series RC Phasor Diagram (Example A.5.2) ---

@app.cell
def _(mo):
    mo.md(
        """
        ## Figure A.5.2: Series RC Phasor Diagram (Example A.5.2)

        Figure A.5.2 is the capacitive counterpart of the series RL diagram in Figure A.4.4. With the source voltage V(s) = 120∠0° V(rms) as the reference, the current leads the source voltage by 52.98°. The resistor voltage is in phase with the current: V(R) = I × R = 72.24∠52.98° V(rms), and V(R) + V(C) = V(s).
        """
    )
    return


@app.cell
def _(appa):
    fig_a_5_2 = appa.fig_a_5_2()
    fig_a_5_2
    return


# --- A.5.3 Power Triangle ---

@app.cell
def _(mo):
    mo.md(
        """
        ## Figure A.5.3: Power Triangle

        The load consumes 2175 W of real power while exchanging 1014 VAR of reactive power with the source. Figure A.5.3 shows the power triangle for this inductive load.
        """
    )
    return


@app.cell
def _(appa):
    fig_a_5_3 = appa.fig_a_5_3()
    fig_a_5_3
    return


# --- A.5.3a Leading Power Triangle: Q < 0 (Illustrative Case) ---

@app.cell
def _(mo):
    mo.md(
        """
        ## Figure A.5.3a: Leading Power Triangle: Q < 0 (Illustrative Case)

        Figure A.5.3a shows the corresponding triangle for an illustrative capacitive load. Keeping the same source voltage and current magnitude as in Example A.5.3 but reversing the current angle to I = 10∠+25° A(rms) gives S = 2400∠−25° VA = 2175 W − j1014 VAR. The reactive power Q is negative, so the triangle lies below the real axis, and the power factor is 0.906 leading.
        """
    )
    return


@app.cell
def _(appa):
    fig_a_5_3a = appa.fig_a_5_3a()
    fig_a_5_3a
    return


# --- A.5.3b Power-Factor Correction Before and After Adding a Capacitor Bank (Problem A.5.7) ---

@app.cell
def _(mo):
    mo.md(
        """
        ## Figure A.5.3b: Power-Factor Correction Before and After Adding a Capacitor Bank (Problem A.5.7)

        Adding a capacitor bank in parallel with an inductive load reduces the reactive power while leaving the real power unchanged. Figure A.5.3b shows the power triangles before and after correction for Problem A.5.7, where a capacitor supplying 1247 VAR reduces Q from 4226 VAR to 2979 VAR and raises the power factor from 0.906 lagging to 0.95 lagging.
        """
    )
    return


@app.cell
def _(appa):
    fig_a_5_3b = appa.fig_a_5_3b()
    fig_a_5_3b
    return


if __name__ == "__main__":
    app.run()
