"""Fig. 8 (plot): average minimum sufficient connectivity vs measurement rate p, quantum vs classical.

For each target instance q, k*(q) is the smallest connectivity k at which the final KL is <= 0.1
(Eq. 18). The figure shows its average over the instances at each p,

    <k*>(p) = mean of k*(q) over the instances q at p,

for the XYZ sqRBM and the classical RBM at the same (n, m) and mask. A target that never
reaches the threshold at any k <= n is counted as k* = n + 1, so wherever that happens the
average is a lower bound; those points are marked with triangles, and the lower panel
shows how many of the targets never reach the threshold. Bands are 95% bootstrap intervals
over instances; the shaded area between the curves is the extra connectivity the RBM needs on
average.

The instances are the N_SAMPLES targets that fig6_train_cttf.py selects (seed 42, from samples
1-100). Data with extra instances (earlier runs used 51) are restricted to these.

Both runs must use the same target instances; the printed difference uses a paired
bootstrap. Reads per-target results from fig6_train_cttf.py (phase_plot_raw.csv, or the
sample_*_loss.csv histories if that file is absent).

By default both models have m hidden units (same hardware). --m-rbm gives the RBM a
different number, e.g. 3m for the parameter-matched comparison of Eq. (13).

Usage:
    python fig8_graph_extra_check.py                    # n = 11, m = 30 for both
    python fig8_graph_extra_check.py --n 8 --m 6
    python fig8_graph_extra_check.py --m-rbm 90           # RBM with 3m = 90 hidden units
"""

import argparse
from collections import deque
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent          # use .parent.parent if the script lives in scripts/
TRAINED_DIR = ROOT / "Trained_data_cttf"
FIG_DIR = ROOT / "Final_Figures"

KL_THRESHOLD = 0.1
N_SAMPLES, SAMPLE_POOL, SEED = 50, 100, 42      # must match fig6_train_cttf.py
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 0
MODELS = {  # model -> (label, colour, line style)
    "sqrbm-XYZ": ("XYZ sqRBM", "#009E73", "-"),
    "rbm": ("Classical RBM", "#E69F00", "--"),
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def load_final_kl(n, m, model):
    """Final KL for every (p, k, sample), k >= 1."""
    log_dir = TRAINED_DIR / f"logs_n_{n}_m_{m}_{model}_jax"
    raw = log_dir / "phase_plot_raw.csv"
    if raw.exists():
        df = pd.read_csv(raw)[["p", "connectivity", "sample", "final_kl"]]
    else:
        files = list(log_dir.glob("p_*/*/connectivity_*/*/*/sample_*_loss.csv"))
        if not files:
            raise FileNotFoundError(f"No results in {log_dir}; run fig6_train_cttf.py "
                                    f"--n {n} --m {m} --model {model}.")
        print(f"Reading final values from {len(files)} history files in {log_dir.name}...")
        rows = []
        for f in files:
            last = deque(open(f), maxlen=1)[0]             # final row: kl,tvd
            rows.append({
                "p": float(f.parts[-6][2:]),
                "connectivity": int(f.parts[-4].split("_")[1]),
                "sample": int(f.stem.split("_")[1]),
                "final_kl": float(last.split(",")[0]),
            })
        df = pd.DataFrame(rows)
    df["p"] = df["p"].round(4)
    return df[df["connectivity"] >= 1]


def target_ids():
    """The target instances fig6_train_cttf.py trains on (same seeded selection)."""
    np.random.seed(SEED)
    return np.random.choice(np.arange(1, SAMPLE_POOL + 1), size=N_SAMPLES, replace=False)


def k_star_per_target(df, n):
    """Array (p, sample) of per-target k* (n + 1 if never reached), with p and sample values."""
    cube = df.set_index(["p", "sample", "connectivity"])["final_kl"].unstack("connectivity").sort_index()
    p = cube.index.get_level_values("p").unique().to_numpy()
    samples = cube.index.get_level_values("sample").unique().to_numpy()
    k = cube.columns.to_numpy()
    kl = cube.to_numpy().reshape(len(p), len(samples), len(k))
    below = kl <= KL_THRESHOLD
    return np.where(below.any(-1), k[np.argmax(below, -1)], n + 1), p, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=11)
    parser.add_argument("--m", type=int, default=30, help="hidden units of the XYZ sqRBM")
    parser.add_argument("--m-rbm", type=int, default=None,
                        help="hidden units of the RBM (default: same as --m)")
    args = parser.parse_args()
    n, m = args.n, args.m
    m_of = {"sqrbm-XYZ": m, "rbm": args.m_rbm if args.m_rbm is not None else m}
    label_of = {mdl: f"{MODELS[mdl][0]} ($m={m_of[mdl]}$)" for mdl in MODELS}

    ids = target_ids()
    ks = {}
    for model in MODELS:
        df = load_final_kl(n, m_of[model], model)
        missing = set(ids) - set(df["sample"])
        if missing:
            raise ValueError(f"{model}: targets {sorted(missing)} are missing from the data.")
        extra = sorted(set(df["sample"]) - set(ids))
        if extra:
            print(f"{label_of[model]}: using the {N_SAMPLES} selected targets, ignoring {extra}")
        ks[model], p, samples = k_star_per_target(df[df["sample"].isin(ids)], n)
        ks[model + "_ids"] = (p, samples)
    if not (np.array_equal(ks["rbm_ids"][0], ks["sqrbm-XYZ_ids"][0]) and
            np.array_equal(ks["rbm_ids"][1], ks["sqrbm-XYZ_ids"][1])):
        raise ValueError("The two runs must use the same p values and target instances.")

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, len(samples), size=(N_BOOTSTRAP, len(samples)))   # shared: paired
    mean, band, censored, boot = {}, {}, {}, {}
    for model in MODELS:
        mean[model] = ks[model].mean(axis=1)
        boot[model] = ks[model][:, idx].mean(axis=2)                       # (p, bootstrap)
        band[model] = np.percentile(boot[model], [2.5, 97.5], axis=1)
        censored[model] = (ks[model] > n).any(axis=1)
        n_failed = (ks[model] > n).sum(axis=1)
        boot[model + "_failed"] = n_failed

    d_lo, _ = np.percentile(boot["rbm"] - boot["sqrbm-XYZ"], [2.5, 97.5], axis=1)
    if (d_lo > 0).any():
        print(f"Average k* larger for the RBM (95% interval excludes zero) at {(d_lo > 0).sum()} "
              f"of {len(p)} values of p, up to p = {p[d_lo > 0].max():g}")
    for model, (label, _, _) in MODELS.items():
        if censored[model].any():
            print(f"{label}: some targets never reach the threshold for p <= {p[censored[model]].max():g} "
                  f"(average is a lower bound there)")

    fig, (ax, ax_c) = plt.subplots(2, 1, figsize=(5.5, 4.8), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08})
    xyz, rbm = mean["sqrbm-XYZ"], mean["rbm"]
    ax.fill_between(p, xyz, rbm, where=rbm > xyz, interpolate=True, color=MODELS["rbm"][1],
                    alpha=0.3, linewidth=0, label="Extra connectivity needed by the RBM")
    for model, (label, color, ls) in MODELS.items():
        ax.fill_between(p, *band[model], color=color, alpha=0.15, linewidth=0)
        ax.plot(p, mean[model], color=color, linestyle=ls, linewidth=1.6, label=label_of[model])
        c = censored[model]
        if c.any():
            ax.plot(p[c], mean[model][c], linestyle="none", marker="^", markersize=3,
                    color=color)
    if any(censored[mdl].any() for mdl in MODELS):
        ax.plot([], [], linestyle="none", marker="^", markersize=4, color="0.4",
                label="Lower bound (some targets never reach threshold)")

    for model, (label, color, ls) in MODELS.items():
        ax_c.plot(p, boot[model + "_failed"], color=color, linestyle=ls, linewidth=1.4,
                  drawstyle="steps-mid")
    ax_c.set_ylim(-2, len(samples) + 4)
    ax_c.set_yticks([0, len(samples) // 2, len(samples)])
    ax_c.set_ylabel(f"Not reached\n(of {len(samples)})", fontsize=10)
    ax_c.set_xlabel(r"Probability, $p$")
    ax_c.grid(True, linestyle=":", alpha=0.5)

    ax.set_ylabel(r"Average minimum connectivity, $\langle k^* \rangle$")
    ax.set_xlim(0, 1)
    ax.set_ylim(0.5, n + 1.5)
    ax.set_yticks(list(range(1, n + 2, 2)))
    ax.grid(True, linestyle=":", alpha=0.5)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(label_of[mdl]) for mdl in MODELS] + \
            [i for i, lab in enumerate(labels) if lab not in label_of.values()]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper right",
              frameon=False, fontsize=9)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if m_of["rbm"] == m else f"_mrbm{m_of['rbm']}"
    out = FIG_DIR / f"kstar_quantum_vs_classical_n{n}_m{m}{suffix}.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
