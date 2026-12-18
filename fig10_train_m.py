"""Fig. 10 (training): final TVD and KL vs hidden-layer size m for the dense models.

Trains the classical RBM and the XZ and XYZ sqRBMs at full connectivity (k = n) for every
m = 1..M_MAX, on BAS, cardinality, O(n^2) and parity targets with n = 8 and 10, reproducing
the dense baseline of Demidik et al. (Appendix F). Model, targets and training settings are
in demidik_benchmarks.py.

Outputs (plotted by fig10_graph_m.py):
    Trained_data_demidik/sqrbm_scaling_results_raw.csv      one row per training run
    Trained_data_demidik/sqrbm_scaling_results_summary.csv  mean and std per (n, dataset, model, m)

Usage:
    python fig10_train_m.py --workers 8
    python fig10_train_m.py --runs 1 --workers 1              # quick test
"""

import demidik_benchmarks as db                      # first: sets thread limits before NumPy/JAX load

import argparse
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import jax.numpy as jnp
import pandas as pd

ROOT = Path(__file__).resolve().parent              # use .parent.parent if the script lives in scripts/
DATA_DIR = ROOT / "Trained_data_demidik"
N_RUNS = 200                                         # independent seeds per configuration

# Largest m in the sweep for each (n, dataset).
M_MAX = {
    (8, "bas"): 12,   (8, "cardinality"): 12,   (8, "on2"): 12,   (8, "parity"): 18,
    (10, "bas"): 12,  (10, "cardinality"): 12,  (10, "on2"): 20,  (10, "parity"): 60,
}


def run_series(task):
    """Train one (model, dataset, n, run) configuration at every m = 1..M_MAX, densely."""
    model, dataset, n, m_max, run_id = (task[key] for key in ("model", "dataset", "n", "m_max", "run_id"))
    p_data = jnp.array(db.DATASETS[dataset](n, seed=run_id))
    S = jnp.array(db.spin_matrix(n))
    train = db.build_trainer(db.NUM_ITER[dataset])

    results = []
    for m in range(1, m_max + 1):
        mask = db.connectivity_mask(n, m, n)                     # dense: every entry is 1
        for init in range(db.N_INITS):
            params = db.init_params(run_id * 1000 + m * 10 + init, dataset, db.MODELS[model], m, n)
            kl, tv = train(params, mask, S, p_data, db.BETA)
            results.append({
                "model": model, "dataset": dataset, "n_visible": n, "m_hidden": m,
                "trial": init, "run_id": run_id, "tvd": float(tv), "kl": float(kl),
            })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--runs", type=int, default=N_RUNS, help="number of seeds (200 in the paper)")
    args = parser.parse_args()

    tasks = [
        {"model": mdl, "dataset": ds, "n": n, "m_max": M_MAX[(n, ds)], "run_id": run_id}
        for run_id in range(args.runs) for n in db.N_VALUES
        for ds in db.DATASET_NAMES for mdl in db.MODELS
    ]
    print(f"{len(tasks)} series on {args.workers} workers")

    start, results = time.time(), []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_series, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            results.extend(fut.result())
            if i % 50 == 0 or i == len(tasks):
                print(f"Completed [{i}/{len(tasks)}]")
    print(f"Finished in {time.time() - start:.1f} s")

    df = pd.DataFrame(results)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_DIR / "sqrbm_scaling_results_raw.csv", index=False)

    summary = (df.groupby(["n_visible", "dataset", "model", "m_hidden"])[["tvd", "kl"]]
                 .agg(["mean", "std"]).reset_index())
    summary.columns = ["_".join(col).strip("_") for col in summary.columns]
    summary.to_csv(DATA_DIR / "sqrbm_scaling_results_summary.csv", index=False)
    print(f"Saved results to {DATA_DIR}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()