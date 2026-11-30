"""Generate the Chapter 7 circuit schematics in the Chapter 13 / Appendix G style.

Figures added with the Chapter 7 sanity fixes:
  7.4.1  series circuit for Example 7.4.1
  7.4.2  parallel circuit for Example 7.4.2
  7.4.3  series-parallel circuit for Example 7.4.3
  7.5.1  labeled nodal-analysis circuit for Example 7.5.1
  7.5.2  labeled mesh-analysis circuit for Example 7.5.2
  7.6.1  Thévenin equivalent conversion for Example 7.6.1
  7.6.2  Norton equivalent conversion for Example 7.6.2

The house style is copied from the generator of the public CC BY 4.0
sbj-ee/OpAmp-Circuits set (gen/lib.py, gen/trim.py), which drew the
Appendix G schematics and the Chapter 13 / Chapter 6 circuits: schemdraw
on the matplotlib backend, ink #1b2733, 1.3 pt lines, DejaVu Sans with
mathtext in dejavusans, 11 pt labels, 14 pt regular title above the
drawing, 11 pt notes below it, open-circle terminals, PNG at 300 dpi,
RGB on white, trimmed to the drawing plus a 0.15 in margin.

Usage:  python scripts/generate_ch07_figures.py
Needs:  schemdraw (0.23), matplotlib, pillow (see requirements.txt).
"""
import os
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["mathtext.fontset"] = "dejavusans"
import matplotlib.pyplot as plt
from PIL import Image, ImageChops
import schemdraw
import schemdraw.elements as elm

IMG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")

INK = "#1b2733"
LW = 1.3
FS, FS_TITLE, FS_NOTE = 11, 14, 11
FONT = "DejaVu Sans"
DPI, PAD = 300, 45  # 45 px at 300 dpi = 0.15 in margin
BG = (255, 255, 255)

matplotlib.rcParams["font.family"] = FONT
elm.style(elm.STYLE_IEEE)
schemdraw.config(lw=LW, fontsize=FS, color=INK, font=FONT, unit=2.5,
                 inches_per_unit=0.5, margin=0.3)
schemdraw.use("matplotlib")


def trim_png(path):
    """Trim to the drawing plus PAD, flatten to RGB on white, 300 dpi."""
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        flat = Image.new("RGBA", im.size, BG + (255,))
        flat.alpha_composite(im)
        im = flat.convert("RGB")
    else:
        im = im.convert("RGB")
    W, H = im.size
    x0, y0, x1, y1 = ImageChops.difference(im, Image.new("RGB", im.size, BG)).getbbox()
    im.crop((max(0, x0 - PAD), max(0, y0 - PAD), min(W, x1 + PAD), min(H, y1 + PAD))).save(
        path, dpi=(DPI, DPI))


def save_fig(fig, name):
    path = os.path.join(IMG_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.05, facecolor="white",
                transparent=False)
    plt.close(fig)
    trim_png(path)
    print(f"  Saved {name}")


def label(d, p, s, ha="center", va="center", fs=FS):
    d.add(elm.Label().at(p).label(s, halign=ha, valign=va, fontsize=fs, color=INK))


def mid(p, q):
    return ((p.x + q.x) / 2, (p.y + q.y) / 2)


def side_label(d, element, text, side="left", dist=0.95):
    """Place a label to the left/right of a vertical element's midpoint."""
    x, y = mid(element.start, element.end)
    if side == "left":
        label(d, (x - dist, y), text, ha="right")
    else:
        label(d, (x + dist, y), text, ha="left")


def finish_drawing(d, name, title=None, notes=(), title_gap=1.0, note_gap=1.15):
    bb = d.get_bbox()
    cx = (bb.xmin + bb.xmax) / 2
    if title:
        label(d, (cx, bb.ymax + title_gap), title, va="bottom", fs=FS_TITLE)
    y = bb.ymin - note_gap
    for n in notes:
        label(d, (cx, y), n, fs=FS_NOTE)
        y -= 0.7
    d.draw(show=False)
    fig = d.fig.getfig()
    fig.set_facecolor("white")
    d.fig.ax.set_facecolor("white")
    save_fig(fig, name)


# ------------------------------------------------------------------
# Fig 7.4.1  Series circuit (Ex 7.4.1)
# ------------------------------------------------------------------
def fig_741():
    d = schemdraw.Drawing(show=False)
    src = d.add(elm.SourceV().up())
    side_label(d, src, r"$12\,\mathrm{V}$", "left", 0.85)
    lead = d.add(elm.Line().right().length(1.6))
    d.add(elm.CurrentLabel(ofst=0.35, length=1.1).at(lead).label(r"$I$"))
    d.add(elm.Resistor().right().label(r"$R_1 = 220\,\Omega$"))
    d.add(elm.Resistor().right().label(r"$R_2 = 330\,\Omega$"))
    d.add(elm.Resistor().right().label(r"$R_3 = 150\,\Omega$"))
    d.add(elm.Line().down())
    d.add(elm.Line().left().tox(src.start))
    d.add(elm.Line().to(src.start))
    finish_drawing(d, "ch07_series_ex741.png",
                   "Series Circuit for Example 7.4.1",
                   [r"$R_\mathrm{total} = 700\,\Omega$;  $I = 17.14\,\mathrm{mA}$;  $V_2 = 5.66\,\mathrm{V}$"])


# ------------------------------------------------------------------
# Fig 7.4.2  Parallel circuit (Ex 7.4.2)
# ------------------------------------------------------------------

def fig_742():
    d = schemdraw.Drawing(show=False)
    src = d.add(elm.SourceV().up())
    side_label(d, src, r"$10\,\mathrm{V}$", "left", 0.85)
    feed = d.add(elm.Line().right().length(2.2))
    d.add(elm.CurrentLabel(ofst=0.4, length=1.15).at(feed).label(r"$I_\mathrm{total}$"))
    d.add(elm.Dot())
    d.push()
    r1 = d.add(elm.Resistor().down())
    d.add(elm.CurrentLabel(ofst=0.75, length=1.05).at(r1).label(r"$I_1$"))
    d.add(elm.Dot())
    # R1 label sits below the bottom rail so it cannot collide with the source
    cx1, _ = mid(r1.start, r1.end)
    label(d, (cx1, r1.end.y - 0.45), r"$R_1 = 1\,\mathrm{k}\Omega$", va="top")
    d.pop()
    d.add(elm.Line().right().length(3.8))
    d.add(elm.Dot())
    r2 = d.add(elm.Resistor().down())
    side_label(d, r2, r"$R_2 = 2.2\,\mathrm{k}\Omega$", "right", 1.15)
    d.add(elm.CurrentLabel(ofst=-1.55, length=1.05).at(r2).label(r"$I_2$"))
    d.add(elm.Line().left().tox(r1.end))
    d.add(elm.Line().to(src.start))
    finish_drawing(d, "ch07_parallel_ex742.png",
                   "Parallel Circuit for Example 7.4.2",
                   [r"$R_\mathrm{total} = 687.5\,\Omega$;  $I_\mathrm{total} = 14.55\,\mathrm{mA}$"
                    r"  ($I_1 = 10\,\mathrm{mA}$,  $I_2 = 4.55\,\mathrm{mA}$)"])


def fig_743():
    d = schemdraw.Drawing(show=False)
    src = d.add(elm.SourceV().up())
    side_label(d, src, r"$20\,\mathrm{V}$", "left", 0.85)
    lead = d.add(elm.Line().right().length(1.6))
    d.add(elm.CurrentLabel(ofst=0.35, length=1.1).at(lead).label(r"$I$"))
    r1 = d.add(elm.Resistor().right().label(r"$R_1 = 100\,\Omega$"))
    node_a = d.add(elm.Dot())
    d.add(elm.Line().up().length(1.5))
    d.add(elm.Line().right().length(0.8))
    d.add(elm.Resistor().right().label(r"$R_3 = 300\,\Omega$"))
    d.add(elm.Line().right().length(0.8))
    d.add(elm.Line().down().length(1.5))
    node_b = d.add(elm.Dot())
    d.add(elm.Line().left().length(0.8))
    d.add(elm.Resistor().left().label(r"$R_2 = 200\,\Omega$", loc="bot"))
    d.add(elm.Line().left().length(0.8).to(node_a.end))
    d.add(elm.Line().at(node_b.end).down())
    d.add(elm.Line().left().tox(src.start))
    d.add(elm.Line().to(src.start))
    finish_drawing(d, "ch07_series_parallel_ex743.png",
                   "Series-Parallel Circuit for Example 7.4.3",
                   [r"$R_{23} = 120\,\Omega$;  $R_\mathrm{total} = 220\,\Omega$;  "
                    r"$I = 90.9\,\mathrm{mA}$;  $V_1 = 9.09\,\mathrm{V}$"])


def fig_751():
    d = schemdraw.Drawing(show=False)
    isrc = d.add(elm.SourceI().up())
    side_label(d, isrc, r"$10\,\mathrm{mA}$", "left", 0.95)
    d.add(elm.Line().right().length(1.8))
    n1 = d.add(elm.Dot())
    label(d, (n1.end.x, n1.end.y + 0.5), r"$V_1$", va="bottom")
    d.push()
    r2k = d.add(elm.Resistor().down())
    # 2 kΩ in the interior, to the right of the resistor, so it does not hit the source
    side_label(d, r2k, r"$2\,\mathrm{k}\Omega$", "right", 0.55)
    g1 = d.add(elm.Dot())
    d.pop()
    d.add(elm.Resistor().right().label(r"$4\,\mathrm{k}\Omega$"))
    n2 = d.add(elm.Dot())
    label(d, (n2.end.x, n2.end.y + 0.5), r"$V_2$", va="bottom")
    r3k = d.add(elm.Resistor().down())
    side_label(d, r3k, r"$3\,\mathrm{k}\Omega$", "right", 0.85)
    g2 = d.add(elm.Dot())
    d.add(elm.Line().left().tox(g1.end))
    d.add(elm.Line().tox(isrc.start))
    d.add(elm.Line().to(isrc.start))
    gx = (g1.end.x + g2.end.x) / 2
    gy = g1.end.y
    d.add(elm.Dot().at((gx, gy)))
    d.add(elm.Ground().at((gx, gy)))
    finish_drawing(d, "ch07_nodal_ex751.png",
                   "Nodal-Analysis Circuit for Example 7.5.1",
                   [r"$V_1 = 15.56\,\mathrm{V}$,  $V_2 = 6.67\,\mathrm{V}$"],
                   note_gap=1.45)


def fig_752():
    """Both sources produce a clockwise voltage rise (+ at the top).
    I1 is the left mesh (CW), I2 the right mesh (CW); 10 kΩ is shared.
    LoopCurrent expects elm_list = [top, right, bottom, left].
    """
    d = schemdraw.Drawing(show=False)
    v1 = d.add(elm.SourceV().up())
    side_label(d, v1, r"$30\,\mathrm{V}$", "left", 0.85)
    d.add(elm.Line().right().length(1.0))
    r5 = d.add(elm.Resistor().right().label(r"$5\,\mathrm{k}\Omega$"))
    n_tl = d.add(elm.Dot())
    r20 = d.add(elm.Resistor().right().label(r"$20\,\mathrm{k}\Omega$"))
    top_r = d.add(elm.Line().right().length(1.0))
    tr = top_r.end
    # 15 V with + at the top: draw the source upward so the + end is at tr.
    v2 = d.add(elm.SourceV().up().at((tr.x, tr.y - 2.5)))
    side_label(d, v2, r"$15\,\mathrm{V}$", "right", 0.85)
    bot_rm = d.add(elm.Line().at(v2.start).left().tox(n_tl.end))
    n_bl = d.add(elm.Dot())
    r10 = d.add(elm.Resistor().up().toy(n_tl.end))
    cx10, cy10 = mid(r10.start, r10.end)
    label(d, (cx10, r10.start.y - 0.40), r"$10\,\mathrm{k}\Omega$", va="top")
    bot_l = d.add(elm.Line().at(n_bl.end).left().tox(v1.start))
    d.add(elm.Line().to(v1.start))
    d.add(elm.LoopCurrent([r5, r10, bot_l, v1], direction="cw",
                          theta1=40, theta2=-40, pad=0.45).label(r"$I_1$"))
    d.add(elm.LoopCurrent([r20, v2, bot_rm, r10], direction="cw",
                          theta1=40, theta2=-40, pad=0.45).label(r"$I_2$"))
    finish_drawing(d, "ch07_mesh_ex752.png",
                   "Mesh-Analysis Circuit for Example 7.5.2",
                   [r"$I_1$ (left, CW) $= 3\,\mathrm{mA}$;  $I_2$ (right, CW) $= 1.5\,\mathrm{mA}$"])


def fig_761():
    d = schemdraw.Drawing(show=False)
    src = d.add(elm.SourceV().up())
    side_label(d, src, r"$48\,\mathrm{V}$", "left", 0.9)
    d.add(elm.Line().right().length(1.0))
    d.add(elm.Resistor().right().label(r"$6\,\Omega$"))
    n_top = d.add(elm.Dot())
    d.push()
    r12 = d.add(elm.Resistor().down())
    side_label(d, r12, r"$12\,\Omega$", "left", 0.70)
    n_bot = d.add(elm.Dot())
    d.pop()
    d.add(elm.Line().right().length(1.7))
    pa = d.add(elm.Dot(open=True, radius=0.11))
    label(d, (pa.end.x + 0.3, pa.end.y), r"$a$", ha="left")
    d.add(elm.Line().at(n_bot.end).right().length(1.7))
    pb = d.add(elm.Dot(open=True, radius=0.11))
    label(d, (pb.end.x + 0.3, pb.end.y), r"$b$", ha="left")
    d.add(elm.Line().at(n_bot.end).left().tox(src.start))
    d.add(elm.Line().to(src.start))
    cx_l = (src.start.x + pa.end.x) / 2
    # Thévenin to the right, with a wide gap so V_Th does not hit the separator
    x0 = pa.end.x + 5.0
    y0 = src.start.y
    vth = d.add(elm.SourceV().up().at((x0, y0)))
    side_label(d, vth, r"$V_\mathrm{Th} = 32\,\mathrm{V}$", "right", 1.00)
    d.add(elm.Line().right().length(1.0))
    d.add(elm.Resistor().right().label(r"$R_\mathrm{Th} = 4\,\Omega$"))
    d.add(elm.Line().right().length(1.3))
    qa = d.add(elm.Dot(open=True, radius=0.11))
    label(d, (qa.end.x + 0.3, qa.end.y), r"$a$", ha="left")
    d.add(elm.Line().at(vth.start).right().tox(qa.end))
    qb = d.add(elm.Dot(open=True, radius=0.11))
    label(d, (qb.end.x + 0.3, qb.end.y), r"$b$", ha="left")
    mid_x = (pa.end.x + vth.start.x) / 2
    y_lo, y_hi = src.start.y - 0.55, src.end.y + 1.05
    d.add(elm.Line().at((mid_x, y_lo)).to((mid_x, y_hi)).linestyle("--").color(INK).linewidth(LW))
    label(d, (cx_l, src.start.y - 1.2), "Original network", va="top")
    cx_r = (vth.start.x + qa.end.x) / 2
    label(d, (cx_r, src.start.y - 1.2), "Thévenin equivalent", va="top")
    finish_drawing(d, "ch07_thevenin_ex761.png",
                   "Thévenin Equivalent for Example 7.6.1",
                   [r"Output terminals $a$–$b$ are across the $12\,\Omega$ resistor;  "
                    r"$V_\mathrm{Th} = 32\,\mathrm{V}$,  $R_\mathrm{Th} = 4\,\Omega$"],
                   title_gap=1.2, note_gap=1.55)


def fig_762():
    d = schemdraw.Drawing(show=False)
    vth = d.add(elm.SourceV().up())
    side_label(d, vth, r"$V_\mathrm{Th} = 32\,\mathrm{V}$", "left", 1.05)
    d.add(elm.Line().right().length(1.0))
    d.add(elm.Resistor().right().label(r"$R_\mathrm{Th} = 4\,\Omega$"))
    d.add(elm.Line().right().length(1.3))
    pa = d.add(elm.Dot(open=True, radius=0.11))
    label(d, (pa.end.x + 0.3, pa.end.y), r"$a$", ha="left")
    d.add(elm.Line().at(vth.start).right().tox(pa.end))
    pb = d.add(elm.Dot(open=True, radius=0.11))
    label(d, (pb.end.x + 0.3, pb.end.y), r"$b$", ha="left")
    cx_l = (vth.start.x + pa.end.x) / 2
    # Norton: current source, then a parallel 4 Ω to its right, terminals a/b
    x0 = pa.end.x + 6.4
    y0 = vth.start.y
    inn = d.add(elm.SourceI().up().at((x0, y0)))
    side_label(d, inn, r"$I_\mathrm{N} = 8\,\mathrm{A}$", "left", 0.95)
    d.add(elm.Line().right().length(1.6))
    n_top = d.add(elm.Dot())
    d.push()
    d.add(elm.Line().right().length(1.6))
    qa = d.add(elm.Dot(open=True, radius=0.11))
    label(d, (qa.end.x + 0.3, qa.end.y), r"$a$", ha="left")
    d.pop()
    rn = d.add(elm.Resistor().down().toy(inn.start))
    side_label(d, rn, r"$R_\mathrm{N} = 4\,\Omega$", "right", 0.80)
    n_bot = d.add(elm.Dot())
    d.push()
    d.add(elm.Line().right().length(1.6))
    qb = d.add(elm.Dot(open=True, radius=0.11))
    label(d, (qb.end.x + 0.3, qb.end.y), r"$b$", ha="left")
    d.pop()
    d.add(elm.Line().left().tox(inn.start))
    mid_x = (pa.end.x + inn.start.x) / 2
    y_lo, y_hi = vth.start.y - 0.55, vth.end.y + 1.05
    d.add(elm.Line().at((mid_x, y_lo)).to((mid_x, y_hi)).linestyle("--").color(INK).linewidth(LW))
    label(d, (cx_l, vth.start.y - 1.2), "Thévenin equivalent", va="top")
    cx_r = (inn.start.x + qa.end.x) / 2
    label(d, (cx_r, vth.start.y - 1.2), "Norton equivalent", va="top")
    finish_drawing(d, "ch07_norton_ex762.png",
                   "Norton Equivalent for Example 7.6.2",
                   [r"$I_\mathrm{N} = V_\mathrm{Th}/R_\mathrm{Th} = 8\,\mathrm{A}$,  "
                    r"$R_\mathrm{N} = R_\mathrm{Th} = 4\,\Omega$"],
                   title_gap=1.2, note_gap=1.55)


if __name__ == "__main__":
    print("Chapter 7: circuit drawings (OpAmp-Circuits style)")
    fig_741()
    fig_742()
    fig_743()
    fig_751()
    fig_752()
    fig_761()
    fig_762()
