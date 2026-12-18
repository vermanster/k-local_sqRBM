"""Fig. 11 (plot): geometric vs random connectivity for the XYZ sqRBM on the CTTF.

Panels (a) and (b): mean final TVD over targets as a function of p and k, for geometric and
random masks, with the contour where the mean final KL equals 0.1. Panel (c): the
difference Delta = TVD(geometric) - TVD(random). Reads phase_plot_summary.csv from two runs
of fig6_train_cttf.py with the same n, m and optimizer. 

In case it doesn't run, you will need to run something like:
python fig6_train_cttf.py --n 10 --connectivity random

"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator

ROOT = Path(__file__).resolve().parent          # use .parent.parent if the script lives in scripts/
FIG_DIR = ROOT / "Final_figures_app"

N, M, MODEL = 10, 16, "sqrbm-XYZ"
OPT_SUFFIX = ""                                  # "" for cosine-clip, "_clip" or "_plain" otherwise
GEOMETRIC_DIR = ROOT / "Trained_data_cttf" / f"logs_n_{N}_m_{M}_{MODEL}_jax{OPT_SUFFIX}"
RANDOM_DIR = ROOT / "Trained_data_random" / f"logs_n_{N}_m_{M}_{MODEL}_random_jax{OPT_SUFFIX}"

FIG_WIDTH_IN, FIG_HEIGHT_IN = 7.0, 2.5
KL_LEVEL = 0.1
P_GRID = np.round(np.linspace(0, 1, 21), 4)

#Graphing Parameters: 
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.5,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.minor.size": 1.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})

CMAP_TVD = LinearSegmentedColormap.from_list("phase_tvd", ["#4393C3", "#F7F7F7", "#D98B27"], N=256)
CMAP_DIFF = plt.get_cmap("RdBu_r")      # blue: geometric has lower TVD; red: random has lower TVD


def load_summary(log_dir):
    path = log_dir / "phase_plot_summary.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run fig6_train_cttf.py for this configuration.")
    df = pd.read_csv(path)
    df["p"] = df["p"].round(4)
    return df[df["p"].isin(P_GRID) & (df["connectivity"] >= 1)]


def to_grid(df, column, k_vals, p_vals):
    """Target-averaged values on a (k, p) grid, NaN where data is missing."""
    grid = df.groupby(["connectivity", "p"])[column].mean().unstack("p")
    return grid.reindex(index=k_vals, columns=p_vals).to_numpy(float)

def cell_edges(centers):
    """Cell boundaries so pcolormesh draws every cell at full size."""
    c = np.asarray(centers, float)
    mid = 0.5 * (c[:-1] + c[1:])
    return np.concatenate([[2 * c[0] - mid[0]], mid, [2 * c[-1] - mid[-1]]])

def draw_kl_contour(ax, p, k, kl):
    """Contour where the mean KL equals KL_LEVEL, extended to the outer cell edges using
    the edge values (as the cell colours are)."""
    finite = kl[np.isfinite(kl)]
    if finite.size and finite.min() < KL_LEVEL < finite.max():
        p_pad, k_pad = cell_edges(p)[[0, -1]], cell_edges(k)[[0, -1]]
        p_full = np.r_[p_pad[0], p, p_pad[1]]
        k_full = np.r_[k_pad[0], k, k_pad[1]]
        cs = ax.contour(p_full, k_full, np.pad(kl, 1, mode="edge"), levels=[KL_LEVEL],
                        colors="k", linewidths=0.9, linestyles="--")
        ax.clabel(cs, inline=True, inline_spacing=3, fontsize=7,
                  fmt={KL_LEVEL: rf"$D_{{\mathrm{{KL}}}}={KL_LEVEL:g}$"})


def main():
    geo, random = load_summary(GEOMETRIC_DIR), load_summary(RANDOM_DIR)
    k_vals = np.union1d(geo["connectivity"].unique(), random["connectivity"].unique())
    p_vals = np.union1d(geo["p"].unique(), random["p"].unique())

    tvd_geo, tvd_random = (to_grid(d, "final_tvd", k_vals, p_vals) for d in (geo, random))
    kl_geo, kl_random = (to_grid(d, "final_kl", k_vals, p_vals) for d in (geo, random))
    diff = tvd_geo - tvd_random

    both = np.concatenate([tvd_geo.ravel(), tvd_random.ravel()])
    norm_abs = Normalize(np.nanmin(both), np.nanmax(both))
    lim = np.nanmax(np.abs(diff)) or 1e-6
    norm_diff = Normalize(-lim, lim)
    x_edges, y_edges = cell_edges(p_vals), cell_edges(k_vals)

    # Layout: [a] [b] [colourbar] [gap] [c] [colourbar]
    fig = plt.figure(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.02)
    gs = fig.add_gridspec(1, 6, width_ratios=[1, 1, 0.05, 0.12, 1, 0.05])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharex=ax_a, sharey=ax_a)
    ax_c = fig.add_subplot(gs[0, 4], sharex=ax_a, sharey=ax_a)

    for ax, tvd, kl, title in [(ax_a, tvd_geo, kl_geo, "(a) Geometric"),
                               (ax_b, tvd_random, kl_random, "(b) Random")]:
        mesh_abs = ax.pcolormesh(x_edges, y_edges, tvd, cmap=CMAP_TVD, norm=norm_abs, rasterized=True)
        draw_kl_contour(ax, p_vals, k_vals, kl)
        ax.set_title(title, loc="left")

    mesh_diff = ax_c.pcolormesh(x_edges, y_edges, diff, cmap=CMAP_DIFF, norm=norm_diff, rasterized=True)
    ax_c.set_title(r"(c) $\Delta = D_{\mathrm{TVD}}^{\mathrm{Geometric}} - D_{\mathrm{TVD}}^{\mathrm{Random}}$",
                   loc="left")

    ax_a.set_xlim(x_edges[0], x_edges[-1])
    ax_a.set_ylim(y_edges[0], y_edges[-1])
    ax_a.xaxis.set_major_locator(MultipleLocator(0.25))
    ax_a.xaxis.set_minor_locator(MultipleLocator(0.05))
    ax_a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax_a.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    for ax in (ax_a, ax_b, ax_c):
        ax.set_xlabel(r"Probability, $p$")
        ax.tick_params(axis="both", which="both", pad=2)
    ax_a.set_ylabel(r"Connectivity, $k$")
    ax_b.tick_params(axis="y", labelleft=False)

    cb_abs = fig.colorbar(mesh_abs, cax=fig.add_subplot(gs[0, 2]))
    cb_abs.set_label(r"Final $D_{\mathrm{TVD}}$")
    cb_abs.ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    cb_diff = fig.colorbar(mesh_diff, cax=fig.add_subplot(gs[0, 5]))
    cb_diff.set_label(r"$\Delta D_{\mathrm{TVD}}$")
    cb_diff.ax.yaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
    for cb in (cb_abs, cb_diff):
        cb.outline.set_linewidth(0.6)
        cb.ax.tick_params(width=0.6, length=2.5, pad=2)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"{MODEL}_geometric_vs_random_n{N}_m{M}.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
