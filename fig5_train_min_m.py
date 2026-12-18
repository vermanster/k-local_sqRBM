"""Fig. 5 (training): minimum hidden-layer size m_n of the dense model on the CTTF at p = 0.

For each n, 50 targets are drawn (seed 42) from samples 1-100 of Dataset/Probs_{n}/p_0.000.
Starting from START_M[n], m is increased one at a time; at each m all targets are trained
in parallel (jax.vmap) for 2000 AMSGrad iterations at full connectivity k = n. The first m
at which a target reaches KL <= 0.1 is recorded as its m_n.

Outputs (plotted by fig5_graph_min_m.py):
    Trained_min_m/min_m_required_raw.csv       one row per target that reached the threshold
    Trained_min_m/min_m_required_summary.csv   per n: max and mean m_n, mean final KL/TVD,
                                               targets that succeeded, and how many at START_M
    Trained_min_m/p_0.000/sqrbm-XYZ/connectivity_{n}/{n}v/{m}h/sample_{s}_loss.csv
                                               KL and TVD every 50 iterations at the successful m

The NumPy RNG is seeded once, so results are reproducible only when the whole loop over n
is run in order.
"""

import os

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.70"

from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent          # use .parent.parent if the script lives in scripts/
DATASET_DIR = ROOT / "Dataset"
OUT_DIR = ROOT / "Trained_min_m"

TOL = 1e-8
BETA = 1.0
TARGET_KL = 0.1
P_VAL = 0.0
MODEL = "sqrbm-XYZ"                  # K = 3 hidden Pauli operators
N_VALUES = range(6, 13)
MAX_M = 70
NUM_ITER = 2000
SAVE_EVERY = 50
N_SAMPLES, SAMPLE_POOL, SEED = 50, 100, 42
START_M = {6: 1, 7: 2, 8: 4, 9: 7, 10: 15, 11: 25, 12: 50}   # first m tried for each n


def load_target(n, p, sample):
    return np.loadtxt(DATASET_DIR / f"Probs_{n}" / f"p_{p:.3f}" / f"state_probs_{sample}.csv",
                      delimiter=",")


def spin_matrix(n):
    """(n, 2^n) array of s(v_i) = (-1)^{v_i}; bit i of index v is visible unit i."""
    bits = (np.arange(2**n)[:, None] >> np.arange(n)[None, :]) & 1
    return (-1.0) ** bits.T


def connectivity_mask(n_visible, n_hidden, k):
    """(m, n) mask connecting each hidden unit to its k nearest visible units (Appendix E)."""
    mask = np.zeros((n_hidden, n_visible))
    for j in range(n_hidden):
        pos = j * n_visible / n_hidden
        dist = [(min(abs(v - pos), n_visible - abs(v - pos)), v) for v in range(n_visible)]
        dist.sort(key=lambda x: x[0])
        for _, v in dist[:k]:
            mask[j, v] = 1.0
    return mask


@jax.jit
def loss_and_metrics(params, S, p_data, beta, mask):
    """KL(p_data || p_model), with (p_model, TVD) as auxiliary output.

    The visible term is +a.S, i.e. Eq. (10) with a -> -a at beta = 1; this is equivalent
    because a is learned and initialised symmetrically about zero.
    """
    a, b, W = params                                                    # (n,), (K, m), (K, m, n)
    phi = b[..., None] + jnp.tensordot(W * mask[None], S, axes=([2], [0]))   # (K, m, 2^n)
    phi_norm = jnp.sqrt(jnp.sum(phi**2, axis=0) + 1e-16)
    log_p_unnorm = jnp.dot(a, S) + jnp.sum(jnp.logaddexp(beta * phi_norm, -beta * phi_norm), axis=0)
    p_model = jax.nn.softmax(log_p_unnorm)

    kl = jnp.sum(p_data * (jnp.log(p_data + TOL) - jnp.log(p_model + TOL)))
    tvd = 0.5 * jnp.sum(jnp.abs(p_data - p_model))
    return kl, (p_model, tvd)


@partial(jax.jit, static_argnums=(5,))
def train(params, S, p_data, beta, mask, num_iter, lr=0.05, b1=0.9, b2=0.999, eps=1e-8):
    """AMSGrad compiled with jax.lax.scan. Returns final params and per-step KL and TVD,
    each evaluated before that step's update."""
    zeros = lambda: jax.tree.map(jnp.zeros_like, params)

    def step(carry, i):
        params, (m1, m2, m2_max) = carry
        (kl, (_, tvd)), grads = jax.value_and_grad(loss_and_metrics, has_aux=True)(
            params, S, p_data, beta, mask)
        lr_t = lr * jnp.sqrt(1 - b2**(i + 1)) / (1 - b1**(i + 1))   # i runs from 1 to num_iter

        m1 = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, m1, grads)
        m2 = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g**2, m2, grads)
        m2_max = jax.tree.map(jnp.maximum, m2_max, m2)
        params = jax.tree.map(lambda p, m, v: p - lr_t * (m / (jnp.sqrt(v) + eps)),
                              params, m1, m2_max)
        return (params, (m1, m2, m2_max)), (kl, tvd)

    (params, _), (kl_hist, tvd_hist) = jax.lax.scan(
        step, (params, (zeros(), zeros(), zeros())), jnp.arange(1, num_iter + 1))
    return params, kl_hist, tvd_hist


batched_train = jax.vmap(train, in_axes=(0, None, 0, None, None, None))


def save_history(kl_hist, tvd_hist, n, m, sample):
    path = OUT_DIR / f"p_{P_VAL:.3f}" / MODEL / f"connectivity_{n}" / f"{n}v" / f"{m}h"
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "iteration": np.arange(SAVE_EVERY, NUM_ITER + 1, SAVE_EVERY),
        "kl": kl_hist[SAVE_EVERY - 1::SAVE_EVERY],
        "tvd": tvd_hist[SAVE_EVERY - 1::SAVE_EVERY],
    }).to_csv(path / f"sample_{sample}_loss.csv", index=False)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    samples = np.random.choice(np.arange(1, SAMPLE_POOL + 1), size=N_SAMPLES, replace=False)
    results = []

    for n in N_VALUES:
        print(f"\n--- n = {n} ---")
        k = n                                               # dense connectivity
        S = jnp.array(spin_matrix(n))
        p_data = jnp.array([load_target(n, P_VAL, s) for s in samples])
        done = np.zeros(N_SAMPLES, dtype=bool)

        for m in range(START_M[n], MAX_M + 1):
            if done.all():
                break
            mask = jnp.array(connectivity_mask(n, m, k))
            scale = 1.0 / np.sqrt(k)                        # U(-1/sqrt(k), 1/sqrt(k)), Appendix J
            params = (
                jnp.array((np.random.rand(N_SAMPLES, n) - 0.5) * 2.0 * scale),
                jnp.array((np.random.rand(N_SAMPLES, 3, m) - 0.5) * 2.0 * scale),
                jnp.array((np.random.rand(N_SAMPLES, 3, m, n) - 0.5) * 2.0 * scale),
            )
            _, kl_hist, tvd_hist = batched_train(params, S, p_data, BETA, mask, NUM_ITER)
            kl_hist, tvd_hist = np.array(kl_hist), np.array(tvd_hist)

            for i, sample in enumerate(samples):
                if not done[i] and kl_hist[i, -1] <= TARGET_KL:
                    done[i] = True
                    print(f"n = {n}, sample {sample}: m_n = {m} (KL = {kl_hist[i, -1]:.4f})")
                    results.append({
                        "num_visible": n, "connectivity": k, "sample": sample, "min_m_required": m,
                        "final_kl": kl_hist[i, -1], "final_tvd": tvd_hist[i, -1],
                    })
                    save_history(kl_hist[i], tvd_hist[i], n, m, sample)

        if not done.all():
            print(f"WARNING: n = {n}: {np.sum(~done)} target(s) did not reach KL <= {TARGET_KL} "
                  f"by m = {MAX_M}: samples {samples[~done].tolist()}")

    df = pd.DataFrame(results)
    df.to_csv(OUT_DIR / "min_m_required_raw.csv", index=False)
    if df.empty:
        return

    summary = df.groupby("num_visible", as_index=False).agg(
        strict_min_m_required=("min_m_required", "max"),
        avg_min_m_required=("min_m_required", "mean"),
        avg_final_kl=("final_kl", "mean"),
        avg_final_tvd=("final_tvd", "mean"),
        n_reached=("sample", "count"),
    )
    # Targets that succeeded at the first m tried: their true m_n may be smaller.
    summary["n_at_start_m"] = [
        int((df.loc[df["num_visible"] == n, "min_m_required"] == START_M[n]).sum())
        for n in summary["num_visible"]
    ]
    summary.to_csv(OUT_DIR / "min_m_required_summary.csv", index=False)
    print("\n", summary[["num_visible", "strict_min_m_required", "avg_min_m_required",
                         "n_reached", "n_at_start_m"]].to_string(index=False))


if __name__ == "__main__":
    main()