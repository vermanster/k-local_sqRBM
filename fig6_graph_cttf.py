"""Fig. 6 (plot): connectivity-hardness phase diagrams on the CTTF.

Colour is the mean final TVD over targets at each (p, k); the dashed line is the
contour where the mean final KL equals 0.1. Like the colours, the contour is extended to
the edges of the outermost cells using the edge values. Reads phase_plot_summary.csv written by
fig6_train_cttf.py for each (n, m) in PANELS, keeping k >= 1 and p on a 0.05 grid.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, MultipleLocator

ROOT = Path(__file__).resolve().parent          # use .parent.parent if the script lives in scripts/
TRAINED_DIR = ROOT / "Trained_data_cttf"
FIG_DIR = ROOT / "Final_Figures"

MODEL = "sqrbm-XYZ"
PANELS = [(9, 9), (10, 16), (11, 30), (12, 64)]            # (n, m)
P_GRID = np.round(np.linspace(0, 1, 21), 4)
KL_LEVEL = 0.1

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Low TVD blue, intermediate white, high orange.
CMAP = LinearSegmentedColormap.from_list("phase_tvd", ["#4393C3", "#F7F7F7", "#D98B27"], N=256)


def load_grid(n, m):
    """Return (TVD, KL) tables indexed by connectivity k (rows) and p (columns)."""
    path = TRAINED_DIR / f"logs_n_{n}_m_{m}_{MODEL}_jax" / "phase_plot_summary.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run fig6_train_cttf.py --n {n} --m {m} first.")
    df = pd.read_csv(path)
    df["p"] = df["p"].round(4)
    df = df[df["p"].isin(P_GRID) & (df["connectivity"] >= 1)]
    grouped = df.groupby(["connectivity", "p"], as_index=False)[["final_tvd", "final_kl"]].mean()
    tvd = grouped.pivot(index="connectivity", columns="p", values="final_tvd").sort_index().sort_index(axis=1)
    kl = grouped.pivot(index="connectivity", columns="p", values="final_kl").sort_index().sort_index(axis=1)
    return tvd, kl


def pad_to_cell_edges(p, k, z):
    """Extend a (k, p) grid by half a cell on every side, repeating the edge values, so a
    contour reaches the plot edges just as the cell colours do."""
    dp, dk = p[1] - p[0], k[1] - k[0]
    p_pad = np.r_[p[0] - dp / 2, p, p[-1] + dp / 2]
    k_pad = np.r_[k[0] - dk / 2, k, k[-1] + dk / 2]
    return p_pad, k_pad, np.pad(z, 1, mode="edge")


def main():
    grids = [load_grid(n, m) for n, m in PANELS]

    # Shared colour scale across panels.
    all_tvd = np.concatenate([tvd.to_numpy().ravel() for tvd, _ in grids])
    vmin, vmax = np.nanmin(all_tvd), np.nanmax(all_tvd)

    fig = plt.figure(figsize=(12.0, 3.15))
    gs = fig.add_gridspec(1, len(PANELS) + 1, width_ratios=[1] * len(PANELS) + [0.055],
                          left=0.075, right=0.965, bottom=0.19, top=0.84, wspace=0.15)
    cax = fig.add_subplot(gs[0, -1])

    for i, ((tvd, kl), (n, m)) in enumerate(zip(grids, PANELS)):
        ax = fig.add_subplot(gs[0, i])
        p, k = tvd.columns.to_numpy(float), tvd.index.to_numpy(float)

        mesh = ax.pcolormesh(p, k, tvd.to_numpy(float), cmap=CMAP, vmin=vmin, vmax=vmax,
                             shading="nearest", rasterized=True, edgecolors="none",
                             antialiased=False)
        contour = ax.contour(*pad_to_cell_edges(p, k, kl.to_numpy(float)), levels=[KL_LEVEL],
                             colors="black", linewidths=0.8, linestyles="--")
        ax.clabel(contour, inline=True, fontsize=7.5, inline_spacing=3,
                  fmt={KL_LEVEL: rf"$D_{{\mathrm{{KL}}}}={KL_LEVEL:g}$"})

        ax.set_title(rf"$n={n},\ m={m}$", fontsize=10, pad=8)
        ax.text(0.02, 1.015, f"({'abcd'[i]})", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=9, clip_on=False)
        ax.set_xlabel(r"Probability, $p$", labelpad=4)
        if i == 0:
            ax.set_ylabel(r"Connectivity, $k$", labelpad=5)

        # Show every cell in full: cells are centred on the grid values.
        dp = p[1] - p[0]
        ax.set_xlim(p[0] - dp / 2, p[-1] + dp / 2)
        ax.set_ylim(0.5, n + 0.5)

        ax.xaxis.set_major_locator(MultipleLocator(0.25))
        ax.yaxis.set_major_locator(MultipleLocator(2))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.tick_params(axis="both", which="major", direction="out", pad=3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    cbar = fig.colorbar(mesh, cax=cax)
    cbar.set_label(r"Final $D_{\mathrm{TVD}}$", fontsize=10, labelpad=8)
    cbar.ax.tick_params(labelsize=8, width=0.7, length=3, direction="out")
    cbar.outline.set_linewidth(0.7)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"{MODEL}_phase_plot_with_kl.pdf"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
