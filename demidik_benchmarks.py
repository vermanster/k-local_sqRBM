"""Shared code for the benchmark experiments following Demidik et al. (used Figs. 4 and 10).

Benchmarks (in increasing order of 'hardness') : Simplified BAS, Cardinality, O(n**2), Parity

References for this file exist in: Targets (explained in Appendix B), the k-local mask (explained in Appendix E), the sqRBM log-probability (Eqs. 10-11)
and the AMSGrad trainer. 

Certain things have been changed, including uniform initialisation in [-0.1, 0.1] ([-0.5, 0.5] for parity), 2000 iterations, while 3000 iterations 
for parity,and gradients clipped elementwise to [-5, 5] for stability of runs.
"""

import os

# So as to not overprescribe cores in an HPC environment
# One thread per process; parallelism comes from the process pool in the scripts.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

TOL = 1e-8
BETA = 1.0
N_VALUES = [8, 10]
DATASET_NAMES = ["bas", "cardinality", "on2", "parity"]
MODELS = {"rbm": 1, "sqrbm-XZ": 2, "sqrbm-XYZ": 3}    # model -> number of hidden Pauli operators K
N_INITS = 3                                           # random initialisations per configuration; all kept
NUM_ITER = {"bas": 2000, "cardinality": 2000, "on2": 2000, "parity": 3000}


# -----------------------------------------------------------------------------
# Target distributions (Appendix B). Bit i of index v is visible unit i (little-endian).
# -----------------------------------------------------------------------------

def bit_matrix(n):
    """(2^n, n) array of the bits of every configuration."""
    return (np.arange(2**n)[:, None] >> np.arange(n)[None, :]) & 1

def spin_matrix(n):
    """(n, 2^n) array of s(v_i) = (-1)^{v_i}."""
    return (-1.0) ** bit_matrix(n).T


def parity_distribution(n, seed=0):
    entries = (bit_matrix(n).sum(axis=1) % 2 == 0).astype(float)
    return entries / entries.sum()

def cardinality_distribution(n, seed=0):
    entries = (bit_matrix(n).sum(axis=1) == n // 2).astype(float)
    return entries / entries.sum()

def on2_distribution(n, seed=0):
    """Uniform over n^2 configurations chosen at random (a new set for each seed)."""
    rng = np.random.default_rng(seed)
    probs = np.zeros(2**n)
    probs[rng.choice(2**n, size=n**2, replace=False)] = 1.0 / n**2
    return probs

def bas_distribution(n, seed=0):
    """Simplified bars-and-stripes on a 2 x n/2 grid: patterns with exactly one full
    row or one full column (n/2 + 2 patterns). Grid is flattened column-major."""
    rows, cols = 2, n // 2
    bits = bit_matrix(n)
    probs = np.zeros(2**n)

    patterns = []
    for r in range(rows):
        grid = np.zeros((rows, cols), dtype=int)
        grid[r, :] = 1
        patterns.append(grid)
    for c in range(cols):
        grid = np.zeros((rows, cols), dtype=int)
        grid[:, c] = 1
        patterns.append(grid)

    for grid in patterns:
        idx = np.where((bits == grid.flatten(order="F")).all(axis=1))[0][0]
        probs[idx] = 1.0
    return probs / probs.sum()

#Datset dictionary

DATASETS = {
    "parity": parity_distribution,
    "cardinality": cardinality_distribution,
    "on2": on2_distribution,
    "bas": bas_distribution,
}

# -----------------------------------------------------------------------------
# Geometric k-local connectivity (Sec. III, Appendix E)
# -----------------------------------------------------------------------------
def connectivity_mask(n_visible, n_hidden, k):
    """(m, n) binary mask connecting each hidden unit to its k nearest visible units on a ring.
    Hidden unit j sits at j * n/m; distances are periodic, and ties go to the lower
    visible index (Python's sort is stable). k = n gives back the dense model.
    """
    mask = np.zeros((n_hidden, n_visible))
    for j in range(n_hidden):
        pos = j * n_visible / n_hidden
        dist = [(min(abs(v - pos), n_visible - abs(v - pos)), v) for v in range(n_visible)]
        dist.sort(key=lambda x: x[0])
        for _, v in dist[:k]:
            mask[j, v] = 1.0
    return jnp.array(mask)


# -----------------------------------------------------------------------------
# sqRBM model (Eqs. 10-11) and metrics
# -----------------------------------------------------------------------------
def log_p_model(params, mask, S, beta):
    """Normalised log-probabilities log p(v) for all 2**n configurations.
    params["W"] has shape (K, m, n), one coupling matrix per hidden Pauli operator.
    """
    W = params["W"] * mask[None, :, :]
    phi = params["h_bias"][:, :, None] + jnp.einsum("kmv,vj->kmj", W, S)   # (K, m, 2^n)
    phi_norm = jnp.sqrt(jnp.sum(phi**2, axis=0) + 1e-12)                  # ||Phi_j(v)||
    beta_norm = beta * phi_norm
    log_2cosh = jnp.logaddexp(beta_norm, -beta_norm)
    log_p_unnorm = -beta * jnp.dot(params["v_bias"], S) + jnp.sum(log_2cosh, axis=0)
    return jax.nn.log_softmax(log_p_unnorm)



#Metrics:
def cross_entropy(params, mask, S, p_data, beta):
    """Equal to KL(p_data || p_model) up to a parameter-independent constant."""
    return -jnp.sum(p_data * log_p_model(params, mask, S, beta))

def kl_divergence(p, q):
    return jnp.sum(p * (jnp.log(p + TOL) - jnp.log(q + TOL)))

def tvd(p, q):
    return 0.5 * jnp.sum(jnp.abs(p - q))


# -----------------------------------------------------------------------------
# Training: AMSGrad with bias-corrected step size and elementwise gradient clipping
# -----------------------------------------------------------------------------
def build_trainer(num_iter, lr=0.05, b1=0.9, b2=0.999, clip=5.0):
    """Return a jitted train(params, mask, S, p_data, beta) -> (final KL, final TVD)."""

    def step(state, t):
        params, m1, m2, m2_max, mask, S, p_data, beta = state
        _, grads = jax.value_and_grad(cross_entropy)(params, mask, S, p_data, beta)
        lr_t = lr * jnp.sqrt(1.0 - b2**t) / (1.0 - b1**t)

        new = ({}, {}, {}, {})
        for name in params:
            g = jnp.clip(grads[name], -clip, clip)
            m1_n = b1 * m1[name] + (1.0 - b1) * g
            m2_n = b2 * m2[name] + (1.0 - b2) * g**2
            m2_max_n = jnp.maximum(m2_max[name], m2_n)
            new[0][name] = params[name] - lr_t * (m1_n / (jnp.sqrt(m2_max_n) + TOL))
            new[1][name], new[2][name], new[3][name] = m1_n, m2_n, m2_max_n
        return (*new, mask, S, p_data, beta), None

    @jax.jit
    def train(params, mask, S, p_data, beta):
        zeros = lambda: {name: jnp.zeros_like(x) for name, x in params.items()}
        init = (params, zeros(), zeros(), zeros(), mask, S, p_data, beta)
        final, _ = jax.lax.scan(step, init, jnp.arange(1, num_iter + 1))
        p_model = jnp.exp(log_p_model(final[0], mask, S, beta))
        return kl_divergence(p_data, p_model), tvd(p_data, p_model)

    return train


def init_params(seed, dataset, K, m, n):
    """Uniform initialisation in [-0.1, 0.1] ([-0.5, 0.5] for parity) from a JAX seed."""
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
    scale = 0.5 if dataset == "parity" else 0.1
    uniform = lambda key, shape: jax.random.uniform(key, shape=shape, minval=-scale, maxval=scale)
    return {"v_bias": uniform(k1, (n,)), "h_bias": uniform(k2, (K, m)), "W": uniform(k3, (K, m, n))}
