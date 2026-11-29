#!/usr/bin/env python3
"""Build the GitHub Pages companion for EE_Ref marimo notebooks.

Exports every scripts/*.py notebook that defines marimo.App (skipping
figure-generation scripts) with:

    marimo export html-wasm --mode run --no-show-code

Each notebook is written as <stem>.html at the site root, next to a single
shared assets/ directory. marimo's HTML references ./assets/..., so no
asset-path rewriting is required. A landing index.html lists every notebook.

Typical use (from the EE_Ref root, after installing marimo==0.26.0):

    python .github/scripts/build_pages.py --scripts-dir scripts --out-dir _site
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

PAGES_BASE = "https://sbj-ee.github.io/EE_Ref"
SOURCE_BLOB = "https://github.com/sbj-ee/EE_Ref/blob/main/scripts"
MARIMO_PIN = "0.26.0"
TITLE_SUFFIX_RE = re.compile(r" — (Example )?Visualizations$")
# H1 inside a mo.md string (often indented). Do not use a bare ^# match —
# that also hits Python section comments such as "# --- 4.5 Bode Plot ---".
CHAPTER_H1_RE = re.compile(
    r"^[ \t]*# (Chapter \d+:.+|Appendix [A-Z]:.+)$",
    re.MULTILINE,
)

# Refuse to rmtree anything this broad, even if passed as --out-dir.
UNSAFE_OUT_DIRS = {
    Path("/"),
    Path("/workspace"),
    Path("/home"),
    Path("/tmp"),
}


def find_notebooks(scripts_dir: Path) -> list[Path]:
    notebooks: list[Path] = []
    for path in sorted(scripts_dir.glob("*.py")):
        if path.name.startswith("generate_"):
            continue
        text = path.read_text(encoding="utf-8")
        if "marimo.App" in text:
            notebooks.append(path)
    return notebooks


def notebook_title(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    m = CHAPTER_H1_RE.search(text)
    if m:
        return TITLE_SUFFIX_RE.sub("", m.group(1).strip())
    return path.stem.replace("_", " ")


def sort_key(path: Path) -> tuple[int, str]:
    name = path.stem
    m = re.match(r"^(\d+)_", name)
    if m:
        return (0, f"{int(m.group(1)):04d}_{name}")
    return (1, name)


def find_marimo(explicit: str | None) -> str:
    if explicit:
        return explicit
    env = os.environ.get("MARIMO")
    if env:
        return env
    found = shutil.which("marimo")
    if found:
        return found
    sys.exit("marimo not found on PATH. Install marimo==%s or pass --marimo." % MARIMO_PIN)


def clean_out(out_dir: Path) -> None:
    resolved = out_dir.resolve()
    if resolved in UNSAFE_OUT_DIRS or resolved.parent == Path("/"):
        sys.exit(f"refusing to clean unsafe out dir: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True)


def export_notebook(marimo: str, notebook: Path, dest_html: Path) -> None:
    cmd = [
        marimo,
        "export",
        "html-wasm",
        str(notebook),
        "-o",
        str(dest_html),
        "--mode",
        "run",
        "--no-show-code",
        "--force",
    ]
    print(f"  exporting {notebook.name} -> {dest_html.name}", flush=True)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.stderr.write(result.stdout)
        sys.stderr.write(result.stderr)
        sys.exit(f"marimo export failed for {notebook.name} (exit {result.returncode})")


def render_index(notebooks: list[Path]) -> str:
    items = []
    for path in notebooks:
        stem = path.stem
        title = notebook_title(path)
        items.append(
            "        <li>\n"
            f'          <a class="nb" href="{stem}.html">{_esc(title)}</a>\n'
            f'          <a class="src" href="{SOURCE_BLOB}/{path.name}">source</a>\n'
            "        </li>"
        )
    items_html = "\n".join(items)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Electrical Engineering Reference — Interactive Notebooks</title>
  <style>
    :root {{
      --ink: #1b1f24;
      --muted: #4a5560;
      --rule: #d5d0c7;
      --paper: #f7f4ee;
      --card: #fffdf8;
      --link: #1a3d73;
      --link-hover: #0f2a52;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--paper);
      color: var(--ink);
      font-family: "Iowan Old Style", "Palatino Linotype", Palatino,
                   "Book Antiqua", Georgia, serif;
      line-height: 1.5;
    }}
    main {{
      max-width: 40rem;
      margin: 0 auto;
      padding: 2.5rem 1.25rem 4rem;
    }}
    h1 {{
      font-size: 1.85rem;
      font-weight: 600;
      letter-spacing: -0.02em;
      margin: 0 0 0.35rem;
    }}
    .deck {{
      color: var(--muted);
      font-size: 1.05rem;
      margin: 0 0 1.5rem;
    }}
    p {{ margin: 0 0 1rem; }}
    .note {{
      font-size: 0.95rem;
      color: var(--muted);
      border-top: 1px solid var(--rule);
      border-bottom: 1px solid var(--rule);
      padding: 0.9rem 0;
      margin: 0 0 1.5rem;
    }}
    ol {{
      list-style: none;
      padding: 0;
      margin: 0;
    }}
    li {{
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 1rem;
      padding: 0.55rem 0.75rem;
      border-bottom: 1px solid var(--rule);
      background: var(--card);
    }}
    li:first-child {{
      border-top: 1px solid var(--rule);
    }}
    a.nb {{
      color: var(--link);
      text-decoration: none;
      font-weight: 600;
    }}
    a.nb:hover, a.src:hover {{
      color: var(--link-hover);
      text-decoration: underline;
    }}
    a.src {{
      color: var(--muted);
      text-decoration: none;
      font-size: 0.85rem;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      flex-shrink: 0;
    }}
    footer {{
      margin-top: 2rem;
      font-size: 0.9rem;
      color: var(--muted);
    }}
    footer a {{ color: var(--link); }}
  </style>
</head>
<body>
  <main>
    <h1>Electrical Engineering Reference</h1>
    <p class="deck">Interactive notebooks</p>
    <p>
      Companion notebooks for
      <em>Electrical Engineering Reference</em> by Stephen B. Johnson.
      Each one runs in the browser (Python via WebAssembly) and does not
      require a local Python install.
    </p>
    <p class="note">
      The first visit downloads the runtime and packages (on the order of
      a minute on a cold cache). Later visits are much faster.
      Use the <span style="font-family: ui-monospace, monospace;">source</span>
      link to read the notebook as a Python file in the
      <a href="https://github.com/sbj-ee/EE_Ref">EE_Ref</a> repository.
    </p>
    <ol>
{items_html}
    </ol>
    <footer>
      <p>
        Also available as a
        <a href="https://github.com/sbj-ee/EE_Ref/blob/main/EE-Book.pdf">PDF</a>
        and
        <a href="https://github.com/sbj-ee/EE_Ref/blob/main/EE-Book.epub">EPUB</a>.
      </p>
    </footer>
  </main>
</body>
</html>
"""


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scripts-dir", type=Path, default=Path("scripts"))
    parser.add_argument("--out-dir", type=Path, default=Path("_site"))
    parser.add_argument("--marimo", default=None, help="Path to the marimo executable")
    args = parser.parse_args(argv)

    scripts_dir = args.scripts_dir.resolve()
    out_dir = args.out_dir.resolve()
    if not scripts_dir.is_dir():
        sys.exit(f"scripts dir not found: {scripts_dir}")

    notebooks = find_notebooks(scripts_dir)
    notebooks.sort(key=sort_key)
    if not notebooks:
        sys.exit(f"no marimo notebooks found in {scripts_dir}")

    marimo = find_marimo(args.marimo)
    version = subprocess.run(
        [marimo, "--version"], capture_output=True, text=True, check=False
    )
    ver = (version.stdout or version.stderr).strip()
    print(f"Using marimo {ver} (pin {MARIMO_PIN})")
    print(f"Found {len(notebooks)} notebooks in {scripts_dir}")

    clean_out(out_dir)
    for nb in notebooks:
        export_notebook(marimo, nb, out_dir / f"{nb.stem}.html")

    # Named-file exports already share one assets/ at the site root and
    # write favicons next to the HTML. Add the landing page and .nojekyll.
    # Drop exporter leftovers that should not ship on Pages.
    for leftover in ("CLAUDE.md",):
        p = out_dir / leftover
        if p.is_file():
            p.unlink()

    (out_dir / "index.html").write_text(render_index(notebooks), encoding="utf-8")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    missing = [nb.stem for nb in notebooks if not (out_dir / f"{nb.stem}.html").is_file()]
    if missing:
        sys.exit("export produced no HTML for: " + ", ".join(missing))
    if not (out_dir / "assets").is_dir():
        sys.exit("shared assets/ directory was not created")

    files = [p for p in out_dir.rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in files)
    print(
        f"Built {len(notebooks)} notebooks into {out_dir}: "
        f"{len(files)} files, {size / (1024 * 1024):.2f} MB"
    )
    print(f"Landing page: {PAGES_BASE}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
