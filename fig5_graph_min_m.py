"""Fig. 5 (plot): minimum hidden-layer size m_n vs number of visible units n.

Reads Trained_min_m/min_m_required_raw.csv from fig5_train_min_m.py. The line is the mean of m_n
over targets and the band is one standard deviation.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator, MultipleLocator

ROOT = Path(__file__).resolve().parent          # use .parent.parent if the script lives in scripts/
RAW_CSV = ROOT / "Trained_min_m" / "min_m_required_raw.csv"
FIG_DIR = ROOT / "Final_Figures"

COL_WIDTH = 3.375                                # inches (8.6 cm)
COLOR = "#d62728"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "axes.labelpad": 2,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.5,
    "lines.markeredgewidth": 0.6,
    "grid.linewidth": 0.4,
    "grid.linestyle": ":",
    "grid.alpha": 0.5,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main():
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"{RAW_CSV} not found; run fig5_train_min_m.py first.")
    stats = pd.read_csv(RAW_CSV).groupby("num_visible")["min_m_required"].agg(["mean", "std"])
    n, mean, std = stats.index.values, stats["mean"].values, stats["std"].fillna(0).values

    fig, ax = plt.subplots(figsize=(COL_WIDTH, 2.3), constrained_layout=True)
    ax.plot(n, mean, marker="s", color=COLOR, markerfacecolor="white", markeredgecolor=COLOR)
    ax.fill_between(n, mean - std, mean + std, color=COLOR, alpha=0.2)

    ax.set_xlabel(r"Number of visible units, $n$")
    ax.set_ylabel(r"Minimum hidden units, $m$")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.minorticks_on()
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.grid(True)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "n_vs_m_threshold.pdf"
    fig.savefig(out, pad_inches=0.02)           # no bbox_inches="tight": keeps the column width
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()