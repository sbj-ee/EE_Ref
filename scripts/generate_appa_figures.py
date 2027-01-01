#!/usr/bin/env python3
"""Write the Appendix A figures to images/.

The drawing code lives in scripts/appa_figures.py, which the marimo notebook
scripts/appendix_a_phasors.py and scripts/generate_images.py also use.
Only the images/app_a_*.png files listed in appa_figures.FIGURES are written.

Usage:  python3 scripts/generate_appa_figures.py [output_dir]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import appa_figures  # noqa: E402


def main(img_dir=None):
    img_dir = img_dir or appa_figures.IMG_DIR
    os.makedirs(img_dir, exist_ok=True)
    for num, name, fn in appa_figures.FIGURES:
        appa_figures.save(fn(), name, img_dir)
        print(f"  Saved {name}  (Figure {num})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
