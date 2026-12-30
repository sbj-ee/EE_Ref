#!/usr/bin/env python3
"""Write the 17 Chapter 19 figures added with the Chapter 19 figure PR to images/.

The drawing code lives in scripts/ch19_figures.py, which the marimo notebook
scripts/19_engineering_economics.py and scripts/generate_images.py also use.
Only images/ch19_*.png files listed in ch19_figures.FIGURES are written; the
three earlier Chapter 19 figures are produced by scripts/generate_images.py.

Usage:  python3 scripts/generate_ch19_figures.py [output_dir]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ch19_figures  # noqa: E402


def main(img_dir=None):
    img_dir = img_dir or ch19_figures.IMG_DIR
    os.makedirs(img_dir, exist_ok=True)
    for num, name, fn in ch19_figures.FIGURES:
        ch19_figures.save(fn(), name, img_dir)
        print(f"  Saved {name}  (Figure {num})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
