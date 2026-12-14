"""Chapter 13 schematic drawings added in the Chapter 13 figure pass.

Draws, in the house schematic style of the Chapter 13 circuit figures
(schemdraw on matplotlib, ink #1b2733, 1.3 pt lines, DejaVu Sans, open-circle
terminals, title above and design notes below, 300 dpi RGB on white, trimmed
with a 45 px margin):

    images/ch13_fullwave_rect.png    Figure 13.2.6b  full-wave precision rectifier
    images/ch13_current_sense.png    Figure 13.4.3   low-side vs high-side sensing
    images/ch13_triangle_gen.png     Figure 13.6.4b  triangle-wave generator

Called from scripts/generate_images.py; also runs on its own:
    python scripts/generate_ch13_figures.py
Example values in the notes come from scripts/ch13_params.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import schemdraw
import schemdraw.elements as elm
from PIL import Image, ImageChops

import ch13_params as P13

INK = "#1b2733"
FS, FS_TITLE, FS_NOTE = 11, 14, 11
PAD = 45                     # px at 300 dpi = 0.15 in
IMG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")


def sub(base, s):
    return r"$%s_{\mathrm{%s}}$" % (base, s)


VIN, VOUT = sub("V", "in"), sub("V", "out")


def trim_png(path):
    im = Image.open(path).convert("RGB")
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    x0, y0, x1, y1 = bbox
    W, H = im.size
    im.crop((max(0, x0 - PAD), max(0, y0 - PAD), min(W, x1 + PAD), min(H, y1 + PAD))).save(
        path, dpi=(300, 300))


class Sch:
    """Absolute-coordinate helpers over a schemdraw Drawing."""

    def __init__(self):
        self.d = schemdraw.Drawing(show=False)

    def add(self, e):
        return self.d.add(e)

    def wire(self, *pts):
        for a, b in zip(pts[:-1], pts[1:]):
            if a != b:
                self.add(elm.Line().at(a).to(b))

    def dot(self, *pts):
        for p in pts:
            self.add(elm.Dot(radius=0.09).at(p))

    def text(self, p, s, ha="center", va="center", fs=FS):
        self.add(elm.Label().at(p).label(s, halign=ha, valign=va, fontsize=fs, color=INK))

    def term(self, p, label=None, side="left", ofs=0.25):
        self.add(elm.Dot(open=True, radius=0.11).at(p))
        if label:
            x, y = p
            pos = {"left": ((x - ofs, y), "right", "center"), "right": ((x + ofs, y), "left", "center"),
                   "top": ((x, y + ofs), "center", "bottom"), "bottom": ((x, y - ofs), "center", "top")}[side]
            self.text(pos[0], label, ha=pos[1], va=pos[2])

    def gnd(self, p, lead=0.0):
        x, y = p
        if lead:
            self.wire(p, (x, y - lead))
        self.add(elm.Ground(lead=False).theta(0).at((x, y - lead)))

    def _two(self, cls, a, b, label=None, loc="top", ofs=0.5, **kw):
        e = self.add(cls(**kw).at(a).to(b))
        if label:
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            if abs(a[0] - b[0]) < 1e-6:
                if loc in ("left", "bottom"):
                    self.text((mx - ofs, my), label, ha="right")
                else:
                    self.text((mx + ofs, my), label, ha="left")
            else:
                if loc in ("bottom", "right"):
                    self.text((mx, my - ofs), label, va="top")
                else:
                    self.text((mx, my + ofs), label, va="bottom")
        return e

    def R(self, a, b, label=None, loc="top", **kw):
        return self._two(elm.Resistor, a, b, label, loc, **kw)

    def C(self, a, b, label=None, loc="top", **kw):
        return self._two(elm.Capacitor, a, b, label, loc, **kw)

    def D(self, a, b, label=None, loc="top", **kw):
        """Diode, anode at a, cathode at b."""
        return self._two(elm.Diode, a, b, label, loc, ofs=0.68, **kw)

    def opamp(self, inv, label=None, plus_top=False):
        e = elm.Opamp(leads=False).right()
        if plus_top:
            e = e.flip()
        e = self.add(e.anchor("in1").at(inv))
        if label:
            c = e.center
            self.text((c[0] + 0.15, c[1]), label, fs=10)
        return e

    def loop(self, a, b, y, part="R", label=None, loc="top"):
        self.wire(a, (a[0], y))
        getattr(self, part)((a[0], y), (b[0], y), label, loc)
        self.wire((b[0], y), b)
        self.dot(a, b)

    def finish(self, path, title, notes=()):
        bb = self.d.get_bbox()
        cx = (bb.xmin + bb.xmax) / 2
        self.text((cx, bb.ymax + 0.9), title, fs=FS_TITLE, va="bottom")
        y = bb.ymin - 1.0
        for n in notes:
            tall = r"\frac" in n
            if tall:
                y -= 0.35
            self.text((cx, y), n, fs=FS_NOTE)
            y -= 1.15 if tall else 0.75
        self.d.draw(show=False)
        fig = self.d.fig.getfig()
        fig.set_facecolor("white")
        self.d.fig.ax.set_facecolor("white")
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.3, facecolor="white",
                    transparent=False,
                    bbox_extra_artists=self.d.fig.ax.get_default_bbox_extra_artists())
        trim_png(path)
        print(f"  Saved {os.path.basename(path)}")


def X(p, dx=0.0, dy=0.0):
    return (p[0] + dx, p[1] + dy)


def out_term(s, o, dx=1.6, label=VOUT, jx=0.6):
    j = X(o, jx)
    s.wire(o, X(o, dx))
    s.term(X(o, dx), label, "right")
    s.dot(j)
    return j


# ------------------------------------------------------------------ 13.2.6b
def fullwave(path):
    s = Sch()
    x0, y0 = 0.0, 0.0
    u = s.opamp((x0 + 4.0, y0), "U1"); n, p, o = u.in1, u.in2, u.out
    jA = (x0 + 2.6, y0); jn = (x0 + 3.3, y0)
    T = (x0 - 0.2, y0)
    s.R(T, (x0 + 2.0, y0), sub("R", "in")); s.wire((x0 + 2.0, y0), n)
    O = (x0 + 7.2, o[1]); H = (x0 + 7.2, y0 + 2.0)
    s.wire(o, O); s.D(H, O, "D1", loc="right")
    s.wire(jn, (jn[0], H[1])); s.R((jn[0], H[1]), H, sub("R", "in"))
    yb = y0 - 3.0
    s.D(O, (O[0], yb), "D2", loc="right"); s.wire((O[0], yb), (jA[0], yb), jA)
    s.wire(p, X(p, -0.6)); s.gnd(X(p, -0.6), lead=0.5)
    s.dot(jA, jn, O, H)
    s.text((H[0] + 0.35, H[1] + 0.35), "H", ha="left", va="bottom")
    s.term((-1.0, 0), VIN); s.wire((-1.0, 0), T); s.dot(T)
    u2 = s.opamp((12.0, H[1]), "U2"); n2, p2, o2 = u2.in1, u2.in2, u2.out
    S = (10.6, H[1]); jf = (11.3, H[1])
    s.R(H, (9.8, H[1]), r"$R_{\mathrm{in}}/2$", loc="bottom"); s.wire((9.8, H[1]), n2)
    yb2 = -4.4
    s.wire(T, (T[0], yb2)); s.R((3.0, yb2), (6.0, yb2), sub("R", "in"), loc="bottom")
    s.wire((T[0], yb2), (3.0, yb2))
    s.wire((6.0, yb2), (S[0], yb2), S)
    s.wire(p2, X(p2, -0.5)); s.gnd(X(p2, -0.5), lead=0.5)
    jo = out_term(s, o2, dx=2.0, jx=0.7)
    s.loop(jf, jo, H[1] + 1.7, "R", sub("R", "f"))
    s.dot(S)
    s.finish(path, "Full-Wave Precision Rectifier (Absolute-Value Circuit)", [
        r"$V_{\mathrm{out}} = \dfrac{R_{\mathrm{f}}}{R_{\mathrm{in}}}\,|V_{\mathrm{in}}|$",
        r"U1 is the inverting half-wave stage: node H $= -V_{\mathrm{in}}$ for $V_{\mathrm{in}} > 0$ and 0 V for $V_{\mathrm{in}} < 0$",
        r"U2 adds $V_{\mathrm{in}}$ (through $R_{\mathrm{in}}$) and H at twice the weight (through $R_{\mathrm{in}}/2$)",
        r"D2 keeps U1 out of negative-going saturation, shortening the recovery time at each zero crossing",
    ])


# ------------------------------------------------------------------ 13.4.3
def current_sense(path):
    p = P13.CURRENT_SENSE; d = P13.current_sense()
    s = Sch()
    gain = f"×{p['gain']}"
    rs = r"$R_S$"

    # low-side: source, load on top, shunt at the bottom of the load
    s.add(elm.SourceV().at((0, 0)).to((0, 5)))
    s.text((-0.8, 2.5), f"{p['Vbus']:g} V", ha="right")
    s.wire((0, 5), (4, 5))
    s.R((4, 5), (4, 2.6), "Load", loc="left")
    s.R((4, 2.6), (4, 0), rs, loc="left")
    s.wire((4, 0), (0, 0)); s.gnd((2, 0), lead=0.5); s.dot((2, 0))
    u = s.opamp((7.2, 0.8), gain, plus_top=True); n, pp, o = u.in1, u.in2, u.out
    s.wire((4, 2.6), (5.6, 2.6), (5.6, pp[1]), pp); s.dot((4, 2.6))
    s.wire((4, 0), (5.6, 0), (5.6, n[1]), n); s.dot((4, 0))
    s.wire(o, X(o, 1.2)); s.term(X(o, 1.2), VOUT, "right")
    s.text((5.8, 3.4), r"$V_{\mathrm{CM}} \approx 0$ V", ha="left")
    s.text((4.6, 6.4), "Low-side", fs=12)

    # high-side: shunt between the bus and the load
    dx = 14.0
    s.add(elm.SourceV().at((dx, 0)).to((dx, 5)))
    s.text((dx - 0.8, 2.5), f"{p['Vbus']:g} V", ha="right")
    s.wire((dx, 5), (dx + 1.0, 5))
    s.R((dx + 1.0, 5), (dx + 3.6, 5), rs, loc="bottom")
    s.wire((dx + 3.6, 5), (dx + 5.0, 5))
    s.R((dx + 5.0, 5), (dx + 5.0, 0), "Load", loc="right")
    s.wire((dx + 5.0, 0), (dx, 0)); s.gnd((dx + 2.5, 0), lead=0.5); s.dot((dx + 2.5, 0))
    u = s.opamp((dx + 6.8, 6.6), gain, plus_top=True); n, pp, o = u.in1, u.in2, u.out
    s.wire((dx + 1.0, 5), (dx + 1.0, pp[1]), pp); s.dot((dx + 1.0, 5))
    s.wire((dx + 3.6, 5), (dx + 3.6, n[1]), n); s.dot((dx + 3.6, 5))
    s.wire(o, X(o, 1.2)); s.term(X(o, 1.2), VOUT, "right")
    s.text((dx + 5.3, 4.3), r"$V_{\mathrm{CM}} \approx %g$ V" % p["Vbus"], ha="left")
    s.text((dx + 3.0, 9.0), "High-side", fs=12)

    s.finish(path, "Current-Sense Amplifier Placement", [
        r"Low-side: shunt between load and ground; $V_{\mathrm{CM}} \approx 0$ V, but the load floats "
        r"$I R_S$ above ground and a load short to ground is not seen",
        r"High-side: shunt between bus and load; the amplifier must reject the full bus voltage "
        r"(INA240: $-4$ V to 80 V), but the load stays grounded",
        r"Example 13.4.3: %g A × %g mΩ = %g mV;  × %d = %.1f V at the output"
        % (p["I"], p["Rshunt"] * 1e3, d["Vshunt"] * 1e3, p["gain"], d["Vout"]),
    ])


# ------------------------------------------------------------------ 13.6.4b
def triangle(path):
    p = P13.TRIANGLE; d = P13.triangle()
    s = Sch()
    u1 = s.opamp((5.5, 0), "U1"); n1, p1, o1 = u1.in1, u1.in2, u1.out
    j1 = X(n1, -0.7)
    a = (1.2, n1[1])
    s.R(a, (3.6, n1[1]), "$R$"); s.wire((3.6, n1[1]), n1)
    jo1 = (o1[0] + 0.6, o1[1])
    s.wire((j1[0], n1[1]), (j1[0], 1.8)); s.C((j1[0], 1.8), (jo1[0], 1.8), "$C$"); s.wire((jo1[0], 1.8), jo1)
    s.dot(j1, jo1)
    s.wire((jo1[0], 1.8), (jo1[0], 3.0)); s.term((jo1[0], 3.0), "Triangle", "top"); s.dot((jo1[0], 1.8))
    q = X(p1, -0.7); s.wire(p1, q); s.gnd(q, lead=0.5)
    x2 = jo1[0] + 3.6
    u2 = s.opamp((x2, o1[1] - 1.25), "U2", plus_top=True); n2, p2, o2 = u2.in1, u2.in2, u2.out
    jp2 = X(p2, -0.7)
    s.wire(o1, jo1); s.R(jo1, jp2, sub("R", "1"), loc="bottom"); s.wire(jp2, p2); s.dot(jp2)
    s.wire(n2, X(n2, -0.6)); s.gnd(X(n2, -0.6), lead=0.4)
    jo2 = (o2[0] + 0.6, o2[1])
    yt = p2[1] + 2.0
    s.wire(jp2, (jp2[0], yt)); s.R((jp2[0], yt), (jo2[0], yt), sub("R", "2"))
    s.wire((jo2[0], yt), jo2); s.dot(jo2)
    s.wire(o2, (jo2[0] + 1.4, o2[1])); s.term((jo2[0] + 1.4, o2[1]), "Square", "right")
    yb = o2[1] - 2.6
    k = (jo2[0] + 0.7, o2[1]); s.dot(k)
    s.wire(k, (k[0], yb), (a[0], yb), a)
    s.finish(path, "Triangle-Wave Generator (Integrator + Schmitt Trigger)", [
        r"Triangle peaks $= \pm V_{\mathrm{sat}}\,\dfrac{R_1}{R_2}$        $f = \dfrac{1}{4RC}\,\dfrac{R_2}{R_1}$",
        "U1 integrates the square wave into linear ramps; U2 (non-inverting Schmitt) flips at each threshold",
        r"Problem 13.6.6: $R$ = %g kΩ, $C$ = %g nF, $R_1$ = %g kΩ, $R_2$ = %g kΩ, ±%g V  →  f = %s Hz, %g V$_{\mathrm{pp}}$"
        % (p["R"] / 1e3, p["C"] * 1e9, p["R1"] / 1e3, p["R2"] / 1e3, p["Vsat"],
           f"{d['f']:,.0f}", d["Vpp"]),
    ])


def main(img_dir=IMG_DIR):
    import matplotlib as mpl
    with mpl.rc_context({"mathtext.fontset": "dejavusans", "font.family": "DejaVu Sans",
                         "axes.unicode_minus": True}):
        schemdraw.config(lw=1.3, fontsize=FS, color=INK, font="DejaVu Sans", unit=2.5,
                         inches_per_unit=0.5, margin=0.3)
        schemdraw.use("matplotlib")
        fullwave(os.path.join(img_dir, "ch13_fullwave_rect.png"))
        current_sense(os.path.join(img_dir, "ch13_current_sense.png"))
        triangle(os.path.join(img_dir, "ch13_triangle_gen.png"))


if __name__ == "__main__":
    main()
