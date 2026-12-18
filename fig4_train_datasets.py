"""Fig. 4 (training): final KL divergence vs connectivity k on the benchmark datasets.

Trains the classical RBM (W_h = {Z}), XZ and XYZ sqRBMs at fixed hidden-layer size
m_n (Table I) for every connectivity k = 1..n, on BAS, cardinality, O(n^2) and parity targets
with n = 8 and 10. Model, targets and training settings are in demidik_benchmarks.py.

Outputs (plotted by fig4_graph_datasets.py):
    Trained_data_demidik/sqrbm_connectivity_results_raw.csv      one row per training run
    Trained_data_demidik/sqrbm_connectivity_results_summary.csv  mean and std per (n, dataset, model, k)

Usage:
    python fig4_train_datasets.py --workers 8
    python fig4_train_datasets.py --runs 1 --workers 1               # quick test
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

# Hidden-layer size m_n for each (n, dataset), Table I.
M_HIDDEN = {
    (8, "bas"): 5,   (8, "cardinality"): 7,   (8, "on2"): 10,   (8, "parity"): 18,
    (10, "bas"): 7,  (10, "cardinality"): 9,  (10, "on2"): 17,  (10, "parity"): 59,
}


def run_series(task):
    """Train one (model, dataset, n, run) configuration at every connectivity k = 1..n."""
    model, dataset, n, m, run_id = (task[key] for key in ("model", "dataset", "n", "m", "run_id"))
    p_data = jnp.array(db.DATASETS[dataset](n, seed=run_id))
    S = jnp.array(db.spin_matrix(n))
    train = db.build_trainer(db.NUM_ITER[dataset])

    results = []
    for k in range(1, n + 1):
        mask = db.connectivity_mask(n, m, k)
        for init in range(db.N_INITS):
            params = db.init_params(run_id * 1000 + k * 10 + init, dataset, db.MODELS[model], m, n)
            kl, tv = train(params, mask, S, p_data, db.BETA)
            results.append({
                "model": model, "dataset": dataset, "n_visible": n, "m_hidden": m,
                "connectivity": k, "trial": init, "run_id": run_id,
                "kl": float(kl), "tvd": float(tv),
            })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--runs", type=int, default=N_RUNS, help="number of seeds (200 in the paper)")
    args = parser.parse_args()

    tasks = [
        {"model": mdl, "dataset": ds, "n": n, "m": M_HIDDEN[(n, ds)], "run_id": run_id}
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
    df.to_csv(DATA_DIR / "sqrbm_connectivity_results_raw.csv", index=False)

    summary = (df.groupby(["n_visible", "dataset", "model", "connectivity"])[["kl", "tvd"]]
                 .agg(["mean", "std"]).reset_index())
    summary.columns = ["_".join(col).strip("_") for col in summary.columns]
    summary.to_csv(DATA_DIR / "sqrbm_connectivity_results_summary.csv", index=False)
    print(f"Saved results to {DATA_DIR}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()