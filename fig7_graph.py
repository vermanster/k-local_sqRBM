"""Fig. 7 (plot): two-qubit gates per preparation layer vs connectivity k, with ESP as an inset.

Reads IBM_simulation_results/hardware_cost_vs_k.csv from fig7_simulate.py. Circles: mean
and std over seeds of the circuit compiled to the device (routed); squares: the same
circuit compiled with all-to-all connectivity; the shaded gap is the routing overhead.
Inset: geometric mean of the ESP over seeds, with +-1 std in log10.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent          # use .parent.parent if the script lives in scripts/
DATA_CSV = ROOT / "IBM_simulation_results" / "hardware_cost_vs_k.csv"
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


def main():
    if not DATA_CSV.exists():
        raise FileNotFoundError(f"{DATA_CSV} not found; run fig7_simulate.py first.")
    d = pd.read_csv(DATA_CSV)
    ks = d["k"].to_numpy()
    m2, s2 = d["2q_mean"].to_numpy(), d["2q_std"].to_numpy()
    mi = d["2q_ideal_mean"].to_numpy()
    ml, sl = d["log10esp_mean"].to_numpy(), d["log10esp_std"].to_numpy()

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.errorbar(ks, m2, s2, marker="o", ms=5, capsize=3, lw=1.6, color="C0",
                label="compiled to device (routed)")
    ax.plot(ks, mi, "s--", ms=4, lw=1.2, color="C1", label="all-to-all connectivity (unrouted)")
    ax.fill_between(ks, mi, m2, color="C0", alpha=0.08)
    ax.set_xlabel(r"Connectivity $k$")
    ax.set_ylabel("Two-qubit gates per layer")
    ax.set_ylim(0, 1.08 * (m2 + s2).max())
    ax.set_xlim(ks.min() - 0.5, ks.max() + 0.5)
    ax.legend(loc="upper left", fontsize=12, frameon=False)
    ax.grid(alpha=0.3)

    # Inset placed in the shaded band, between the unrouted and routed curves.
    x0, x1 = ks.min() + 0.5 * (ks.max() - ks.min()), ks.max() + 0.2
    right = ks >= x0
    ylo, yhi = mi[right].max(), (m2 - s2)[right].min()
    gap = yhi - ylo
    y0, y1 = ylo + 0.2 * gap, yhi - 0.12 * gap
    ins = ax.inset_axes([x0, y0, x1 - x0, y1 - y0], transform=ax.transData)
    ins.set_facecolor("white")
    gm = 10 ** ml
    ins.errorbar(ks, gm, [gm - 10 ** (ml - sl), 10 ** (ml + sl) - gm], marker="o", ms=3,
                 capsize=2, lw=1.2, color="C3")
    ins.set_yscale("log")
    ins.set_ylim(1e-11, 1)
    ins.set_yticks([1e-9, 1e-5, 1e-2])
    ins.set_xlabel(r"$k$", fontsize=12, labelpad=1)
    ins.set_ylabel("ESP", fontsize=12, labelpad=1)
    ins.tick_params(labelsize=10)
    ins.grid(alpha=0.3, which="both")
    fig.tight_layout()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "hardware_cost_vs_k2.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()