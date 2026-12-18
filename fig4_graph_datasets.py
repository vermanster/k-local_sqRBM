"""
Fig. 4 (plot): final KL divergence vs connectivity k on the benchmark datasets.

Reads the summary written by fig4_train_datasets.py, so the figure can be restyled without retraining.
Lines are means and shaded bands are one standard deviation over all training runs.

Usage:
    python fig4_graph_datasets.py               # KL, as in the paper  -> Final_Figures/connectivity_kl.pdf
    python fig4_graph_datasets.py --metric tvd  # TVD version           -> Final_Figures/connectivity_tvd.pdf
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent          # use .parent.parent if the script lives in scripts/
SUMMARY_CSV = ROOT / "Trained_data_demidik" / "sqrbm_connectivity_results_summary.csv"
FIG_DIR = ROOT / "Final_Figures"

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

DATASETS = {
    "bas": "simplified-BAS Dataset",
    "cardinality": "Cardinality Dataset",
    "on2": r"$\mathcal{O}(n^2)$ Dataset",
    "parity": "Parity Dataset",
}
MODELS = {  # model -> (colour, marker); W_h = {Z}, {X,Z}, {X,Y,Z}
    "rbm": ("#E69F00", "s"),
    "sqrbm-XZ": ("#56B4E9", "D"),
    "sqrbm-XYZ": ("#009E73", "o"),
}
METRICS = {  # metric -> (y-label, threshold, legend label, share y-axis across panels)
    "kl": ("KL", 0.1, "Target KL", False),
    "tvd": ("TVD", 0.2, "Target TVD", True),
}


def plot_connectivity(df, metric):
    ylabel, threshold, threshold_label, sharey = METRICS[metric]
    n_values = sorted(df["n_visible"].unique())
    fig, axes = plt.subplots(len(n_values), len(DATASETS), figsize=(16, 5),
                             sharey=sharey, squeeze=False)
    handles = {}

    for row, n in enumerate(n_values):
        for col, (ds, title) in enumerate(DATASETS.items()):
            ax = axes[row, col]
            sub = df[(df["n_visible"] == n) & (df["dataset"] == ds)]

            for model, (color, marker) in MODELS.items():
                d = sub[sub["model"] == model].sort_values("connectivity")
                if d.empty:
                    continue
                x, mean, std = d["connectivity"], d[f"{metric}_mean"], d[f"{metric}_std"]
                handles[model], = ax.plot(x, mean, color=color, marker=marker, markersize=5,
                                          markeredgecolor="black", markeredgewidth=0.8,
                                          linewidth=1.5)
                ax.fill_between(x, np.maximum(0.0, mean - std), mean + std,
                                color=color, alpha=0.25, linewidth=0)

            handles[threshold_label] = ax.axhline(threshold, color="black",
                                                  linestyle="--", linewidth=1.2)

            ax.text(0.85, 0.85, f"$n = {n}$", transform=ax.transAxes, fontsize=11,
                    ha="left", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor="none", alpha=0.75))
            if row == 0:
                ax.set_title(title, fontsize=13, pad=10)
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == len(n_values) - 1:
                ax.set_xlabel("Connectivity ($k$)")
            ax.set_ylim(bottom=-0.05)
            ax.grid(True, linestyle="-", alpha=0.35)
            ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    plt.tight_layout()
    fig.legend(handles.values(), handles.keys(), loc="lower center",
               bbox_to_anchor=(0.5, 1.02), ncol=len(handles), fontsize=11, frameon=False)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"connectivity_{metric}.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--metric", choices=METRICS, default="kl")
    args = parser.parse_args()

    if not SUMMARY_CSV.exists():
        raise FileNotFoundError(f"{SUMMARY_CSV} not found; run fig4_train_datasets.py first.")
    plot_connectivity(pd.read_csv(SUMMARY_CSV), args.metric)


if __name__ == "__main__":
    main()