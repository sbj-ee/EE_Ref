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
        # Chapter 18: Optics — Example Visualizations

        Interactive graph for dielectric mirror reflectivity analysis.
        """
    )
    return


# --- 18.2.4 Dielectric Mirror Reflectivity ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 18.2.4 Dielectric HR Mirror — Reflectivity vs Number of Layer Pairs

        An (HL)^N H quarter-wave stack of TiO₂/SiO₂ layers (N high/low
        pairs plus one terminating H layer) on a glass substrate
        (n_s = 1.52), with light incident from air, achieves extremely
        high reflectivity. With n_H/n_L = 2.30/1.46 = 1.575, 8 pairs
        give 99.920% and 15 pairs give 99.99986%.
        """
    )
    return


@app.cell
def _(np, plt):
    n_H = 2.30  # TiO2
    n_L = 1.46  # SiO2
    n_s = 1.52  # glass substrate
    ratio = n_H / n_L  # 1.575

    # (HL)^N H stack, normal incidence from air
    N_pairs = np.arange(1, 21)
    Y = ratio**(2 * N_pairs) * n_H**2 / n_s
    R = ((1 - Y) / (1 + Y))**2

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(N_pairs, R * 100, "b-o", linewidth=2, markersize=6)

    # Mark example points
    Y8 = ratio**16 * n_H**2 / n_s
    Y15 = ratio**30 * n_H**2 / n_s
    R8 = ((1 - Y8) / (1 + Y8))**2
    R15 = ((1 - Y15) / (1 + Y15))**2
    ax.plot(8, R8 * 100, "ro", markersize=12, zorder=5)
    ax.annotate(f"N = 8: R = {R8*100:.3f}%",
                xy=(8, R8 * 100), xytext=(9.3, 84),
                fontsize=10, arrowprops=dict(arrowstyle="->", color="red"), color="red",
                ha="left", va="center")
    ax.plot(15, R15 * 100, "go", markersize=12, zorder=5)
    ax.annotate(f"N = 15: R = {R15*100:.5f}%",
                xy=(15, R15 * 100), xytext=(16.2, 70),
                fontsize=10, arrowprops=dict(arrowstyle="->", color="green"), color="green",
                ha="left", va="center")

    ax.axhline(y=99, color="gray", linestyle=":", alpha=0.5, label="99%")
    ax.axhline(y=99.9, color="gray", linestyle="--", alpha=0.5, label="99.9%")

    ax.set_xlabel("Number of Layer Pairs (N)")
    ax.set_ylabel("Reflectivity (%)")
    ax.set_title(f"Dielectric HR Mirror Reflectivity ($\\mathrm{{(HL)^N H}}$ on glass, TiO₂/SiO₂, n_H/n_L = {ratio:.3f})")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 21)
    ax.set_ylim(0, 101)
    fig.tight_layout()
    fig
    return


if __name__ == "__main__":
    app.run()
