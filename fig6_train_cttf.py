"""Figs. 6, 8 and 11 (training): final KL and TVD over the (p, k) plane on the CTTF.

For one (n, m), trains the chosen model at every connectivity k = 1..n, on every measurement
rate p found in Dataset/Probs_{n} and N_SAMPLES targets per p drawn from samples 1-100.
Targets are trained in parallel with jax.vmap in mini-batches of 32, for 2000 iterations of
AMSGrad. Parameters start from U(-1/sqrt(k), 1/sqrt(k)), Appendix J.

Connectivity (--connectivity):
    geometric  each hidden unit couples to its k nearest visible units on a ring (Appendix E)
    random     each hidden unit couples to k visible units chosen at random (Appendix H); one
               mask per k, seeded by (SEED, k), shared by all targets and saved to masks/
Optimizer (--optimizer):
    cosine-clip  cosine learning-rate decay and gradient clipping to global norm 1.0 (default)
    clip         constant learning rate with the same clipping
    plain        constant learning rate, no clipping

Outputs (read by fig6_graph_cttf.py, fig8_graphing_threshold_kl.py and fig11_graph_random.py), in
Trained_data_cttf/logs_n_{n}_m_{m}_{model}_jax{suffix}/ for geometric runs and
Trained_data_random/logs_n_{n}_m_{m}_{model}_random_jax{suffix}/ for random runs,
where suffix is empty for cosine-clip and _clip or _plain otherwise:
    phase_plot_summary.csv   mean final KL and TVD per (k, p)
    phase_plot_raw.csv       final KL and TVD per (k, p, sample)
    p_{p}/{model}/connectivity_{k}/{n}v/{m}h/sample_{s}_loss.csv   KL and TVD at every iteration
                                                               (as in Demidik et al.)
    masks/mask_k{k}.csv      (random only) the (m, n) connectivity mask used at each k

Usage:
    python fig6_train_cttf.py --n 10                          # m defaults to Table I
    python fig6_train_cttf.py --n 11 --model rbm              # classical RBM for Fig. 8
    python fig6_train_cttf.py --n 10 --connectivity random    # Fig. 11
"""

import os

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.70"

import argparse
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent          # use .parent.parent if the script lives in scripts/
DATASET_DIR = ROOT / "Dataset"
OUT_ROOTS = {"geometric": ROOT / "Trained_data_cttf", "random": ROOT / "Trained_data_random"}

TOL = 1e-8
BETA = 1.0
SEED = 42
N_SAMPLES, SAMPLE_POOL = 51, 100
MINI_BATCH = 32
MODELS = {"rbm": 1, "sqrbm-XZ": 2, "sqrbm-XYZ": 3}          # model -> hidden Pauli operators K
OPTIMIZERS = {"cosine-clip": (True, True), "clip": (False, True), "plain": (False, False)}  # (cosine, clip)
M_HIDDEN = {8: 6, 9: 9, 10: 16, 11: 30, 12: 64}              # Table I; n = 12 from Fig. 5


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


def random_mask(n_visible, n_hidden, k, seed):
    """(m, n) mask connecting each hidden unit to k visible units chosen at random (Appendix H)."""
    rng = np.random.default_rng(seed)
    mask = np.zeros((n_hidden, n_visible))
    for j in range(n_hidden):
        mask[j, rng.choice(n_visible, size=k, replace=False)] = 1.0
    return mask


@jax.jit
def loss_and_metrics(params, S, p_data, beta, mask):
    """KL(p_data || p_model), with (p_model, TVD) as auxiliary output.

    The visible term is +a.S, i.e. Eq. (10) with a -> -a at beta = 1 (equivalent, since a
    is learned and initialised symmetrically about zero).
    """
    a, b, W = params                                                         # (n,), (K, m), (K, m, n)
    phi = b[..., None] + jnp.tensordot(W * mask[None], S, axes=([2], [0]))   # (K, m, 2^n)
    phi_norm = jnp.sqrt(jnp.sum(phi**2, axis=0) + 1e-16)
    log_p = jax.nn.log_softmax(
        jnp.dot(a, S) + jnp.sum(jnp.logaddexp(beta * phi_norm, -beta * phi_norm), axis=0))
    p_model = jnp.exp(log_p)

    kl = jnp.sum(p_data * (jnp.log(p_data + TOL) - log_p))
    tvd = jnp.sum(jnp.abs(p_data - p_model)) / 2.0
    return kl, (p_model, tvd)


@partial(jax.jit, static_argnums=(5, 6, 7))
def train(params, S, p_data, beta, mask, num_iter, cosine, clip, lr=0.05, max_grad_norm=1.0,
          b1=0.9, b2=0.999, eps=1e-8):
    """AMSGrad compiled with lax.scan, optionally with cosine learning-rate decay and
    gradient-norm clipping. Returns final params and per-step KL and TVD, each evaluated
    before that step's update."""
    zeros = lambda: jax.tree.map(jnp.zeros_like, params)

    def step(carry, i):
        params, (m1, m2, m2_max) = carry
        (kl, (_, tvd)), grads = jax.value_and_grad(loss_and_metrics, has_aux=True)(
            params, S, p_data, beta, mask)

        if clip:
            grad_norm = jnp.sqrt(sum(jnp.sum(g**2) for g in jax.tree.leaves(grads)) + 1e-12)
            scale = jnp.minimum(1.0, max_grad_norm / grad_norm)
            grads = jax.tree.map(lambda g: g * scale, grads)
        if cosine:
            lr_t = lr * 0.5 * (1 + jnp.cos(jnp.pi * i / num_iter))           # cosine decay to 0
        else:
            lr_t = lr
        lr_t = lr_t * jnp.sqrt(1 - b2**(i + 1)) / (1 - b1**(i + 1))          # i runs from 1 to num_iter

        m1 = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, m1, grads)
        m2 = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g**2, m2, grads)
        m2_max = jax.tree.map(jnp.maximum, m2_max, m2)
        params = jax.tree.map(lambda p, m, v: p - lr_t * (m / (jnp.sqrt(v) + eps)),
                              params, m1, m2_max)
        return (params, (m1, m2, m2_max)), (kl, tvd)

    (params, _), (kl_hist, tvd_hist) = jax.lax.scan(
        step, (params, (zeros(), zeros(), zeros())), jnp.arange(1, num_iter + 1))
    return params, kl_hist, tvd_hist


batched_train = jax.vmap(train, in_axes=(0, None, 0, None, None, None, None, None))


def run_connectivity(model, k, n, m, ps, samples, log_dir, num_iter, optimizer, connectivity):
    """Train every (p, sample) target at connectivity k; save histories and return final values."""
    K = MODELS[model]
    S = jnp.array(spin_matrix(n))
    if connectivity == "geometric":
        mask = connectivity_mask(n, m, k)
    else:
        mask = random_mask(n, m, k, seed=[SEED, k])
        (log_dir / "masks").mkdir(parents=True, exist_ok=True)
        np.savetxt(log_dir / "masks" / f"mask_k{k}.csv", mask, fmt="%d", delimiter=",")
    mask = jnp.array(mask)
    pairs = [(p, s) for p in ps for s in samples]
    p_data = jnp.array([load_target(n, p, s) for p, s in pairs])
    total = len(pairs)

    np.random.seed(SEED)                                   # same initial draws at every k
    scale = 1.0 / np.sqrt(k)
    params = (
        jnp.array((np.random.rand(total, n) - 0.5) * 2.0 * scale),
        jnp.array((np.random.rand(total, K, m) - 0.5) * 2.0 * scale),
        jnp.array((np.random.rand(total, K, m, n) - 0.5) * 2.0 * scale),
    )

    start = time.time()
    kl_parts, tvd_parts = [], []
    for lo in range(0, total, MINI_BATCH):
        hi = min(lo + MINI_BATCH, total)
        _, kl_h, tvd_h = batched_train(tuple(x[lo:hi] for x in params), S, p_data[lo:hi],
                                       BETA, mask, num_iter, *OPTIMIZERS[optimizer])
        kl_parts.append(np.array(kl_h))
        tvd_parts.append(np.array(tvd_h))
    kl_hist, tvd_hist = np.concatenate(kl_parts), np.concatenate(tvd_parts)
    time_per_target = (time.time() - start) / total

    results = []
    for i, (p, s) in enumerate(pairs):
        path = log_dir / f"p_{p:.3f}" / model / f"connectivity_{k}" / f"{n}v" / f"{m}h"
        path.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"kl": kl_hist[i], "tvd": tvd_hist[i]}).to_csv(
            path / f"sample_{s}_loss.csv", index=False)
        results.append({
            "p": p, "model": model, "beta": BETA, "connectivity": k, "sample": s,
            "final_tvd": float(tvd_hist[i, -1]), "final_kl": float(kl_hist[i, -1]),
            "time_sec": time_per_target,
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, required=True, help="number of visible units")
    parser.add_argument("--m", type=int, help="number of hidden units (default: Table I)")
    parser.add_argument("--model", choices=MODELS, default="sqrbm-XYZ")
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--optimizer", choices=OPTIMIZERS, default="cosine-clip")
    parser.add_argument("--connectivity", choices=OUT_ROOTS, default="geometric")
    args = parser.parse_args()
    n, model = args.n, args.model
    m = args.m if args.m is not None else M_HIDDEN[n]

    np.random.seed(SEED)
    samples = np.random.choice(np.arange(1, SAMPLE_POOL + 1), size=N_SAMPLES, replace=False)
    ps = sorted(float(d.name[2:]) for d in (DATASET_DIR / f"Probs_{n}").iterdir()
                if d.name.startswith("p_"))

    suffix = "" if args.optimizer == "cosine-clip" else f"_{args.optimizer}"
    random = "_random" if args.connectivity == "random" else ""
    log_dir = OUT_ROOTS[args.connectivity] / f"logs_n_{n}_m_{m}_{model}{random}_jax{suffix}"
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"{model}: n = {n}, m = {m}, {len(ps)} values of p, {N_SAMPLES} targets each, "
          f"{args.connectivity} connectivity, optimizer = {args.optimizer}")

    results = []
    for k in range(1, n + 1):
        print(f"  connectivity {k}/{n}")
        results.extend(run_connectivity(model, k, n, m, ps, samples, log_dir, args.iters,
                                    args.optimizer, args.connectivity))

    df = pd.DataFrame(results)
    df.to_csv(log_dir / "phase_plot_raw.csv", index=False)
    summary = df.groupby(["model", "beta", "connectivity", "p"], as_index=False).agg(
        final_kl=("final_kl", "mean"), final_tvd=("final_tvd", "mean"))
    summary.to_csv(log_dir / "phase_plot_summary.csv", index=False)
    print(f"Saved results to {log_dir}")


if __name__ == "__main__":
    main()