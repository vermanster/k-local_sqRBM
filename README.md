# Local Connectivity as a Resource for Quantum Generative Learning

Code for the paper

> H. Verma and S. Das, *Local Connectivity as a Resource for Quantum Generative Learning*, arXiv:XXXX.XXXXX (2026).

The scripts generate the target distributions, train k-local semi-quantum restricted Boltzmann machines (sqRBMs) and classical RBMs, and produce every data figure in the paper. Each hidden unit couples to only k of the n visible units, and the scripts measure how the learning accuracy depends on k.

The trained data and generated targets are archived separately on Zenodo: **[DOI: 10.5281/zenodo.XXXXXXX](https://doi.org/10.5281/zenodo.XXXXXXX)**. With that archive, every figure can be redrawn in seconds without retraining.

## Contents

| Figure | Training / generation | Plotting | Output |
|---|---|---|---|
| 3 | `fig3_Data_generator.jl` (Julia) | — | `Dataset/` |
| 4 | `fig4_train_datasets.py` | `fig4_graph_datasets.py` | `Final_Figures/connectivity_kl.pdf` |
| 5 | `fig5_train_min_m.py` | `fig5_graph_min_m.py` | `Final_Figures/n_vs_m_threshold.pdf` |
| 6 | `fig6_train_cttf.py` | `fig6_graph_cttf.py` | `Final_Figures/sqrbm-XYZ_phase_plot_with_kl.pdf` |
| 7 | `fig7_simulate.py` | `fig7_graph.py` | `Final_Figures/hardware_cost_vs_k2.pdf` |
| 8 | `fig6_train_cttf.py --model rbm` | `fig8_graphing_threshold_kl.py` | `Final_Figures/kstar_quantum_vs_classical_n{n}_m{m}.pdf` |
| 10 | `fig10_train_m.py` | `fig10_graph_m.py` | `Final_figures_app/dense_tvd_vs_m.pdf` |
| 11 | `fig6_train_cttf.py --connectivity random` | `fig11_graph_random.py` | `Final_figures_app/sqrbm-XYZ_geometric_vs_random_n10_m16.pdf` |

Supporting files:

- `demidik_benchmarks.py`: shared module for Figs. 4 and 10 (benchmark targets, connectivity mask, sqRBM model and trainer).
- `fig8_graph_extra_check.py`: a variant of the Fig. 8 plot. It accepts `--m-rbm`, so the RBM can be given a different number of hidden units, for example 3m for a comparison at equal parameter count (Eq. 13).
- `Complete_run.sh`: the PBS job script used to run everything on our cluster (see [Running on a cluster](#running-on-a-cluster)).

Figs. 1, 2 and 9 are schematics and have no code.

## Installation

**Python** (Figs. 4–8, 10, 11). Tested with Python 3.10 and 3.13.

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installs the CPU build of JAX. On an NVIDIA GPU, which we recommend for Figs. 5, 6, 8 and 11, install the CUDA build instead:

```bash
pip install -U "jax[cuda12]"
```

**Julia** (Fig. 3 only). Tested with Julia 1.11.5. From the repository root:

```bash
julia --project=. -e 'using Pkg; Pkg.add(["Yao", "Statistics", "DelimitedFiles"])'
```

## Data

All scripts read and write folders next to themselves, so run them from the repository root. The data folders are not tracked by Git. Download them from Zenodo and unpack them in the repository root, or regenerate them with the scripts below.

```
Dataset/
  Probs_{n}/
    ent_total.csv                            mean half-chain entanglement entropy (bits), one row per p
    p_{p:.3f}/state_probs_{s}.csv            one target distribution per file, s = 1..200
Trained_data_demidik/                        Figs. 4 and 10: raw and summary CSVs
Trained_min_m/                               Fig. 5
Trained_data_cttf/logs_n_{n}_m_{m}_{model}_jax/          Figs. 6 and 8 (geometric connectivity)
Trained_data_random/logs_n_{n}_m_{m}_{model}_random_jax/ Fig. 11 (random connectivity)
IBM_simulation_results/hardware_cost_vs_k.csv            Fig. 7
```

Each `logs_…` folder contains `phase_plot_summary.csv` (mean final KL and TVD per connectivity k and measurement rate p), `phase_plot_raw.csv` (the same per target), and the full loss history of every target under `p_{p}/…/sample_{s}_loss.csv`. Random-connectivity runs also save the mask used at each k under `masks/`.

**Basis ordering.** Row v + 1 of a target file holds P(v), with visible unit i as bit i of v (qubit 1 is the least significant bit). This is Yao's little-endian convention, and the Python code uses the same one.

## Reproducing the figures

Every plotting script reads only the saved results, so with the Zenodo data you can skip the training lines.

```bash
# Fig. 3: targets for n = 6..12, 101 values of p, 200 circuit realisations each
julia --project=. fig3_Data_generator.jl

# Figs. 4 and 10: benchmark datasets (CPU, process pool)
python fig4_train_datasets.py --workers 8  && python fig4_graph_datasets.py
python fig10_train_m.py --workers 8        && python fig10_graph_m.py

# Fig. 5: hidden-layer calibration on the targets at p = 0
python fig5_train_min_m.py && python fig5_graph_min_m.py

# Fig. 6: one training run per panel, then the plot
for n in 9 10 11 12; do python fig6_train_cttf.py --n $n; done
python fig6_graph_cttf.py

# Fig. 8: classical RBM at the same (n, m) as the sqRBM run, then the comparison
python fig6_train_cttf.py --n 10 --m 16 --model rbm
python fig8_graphing_threshold_kl.py --n 10 --m 16

# Fig. 7: hardware cost on a simulated IBM Heron device
python fig7_simulate.py && python fig7_graph.py

# Fig. 11: random connectivity at the same (n, m) as the Fig. 6 panel
python fig6_train_cttf.py --n 10 --connectivity random
python fig11_graph_random.py
```

For a quick check that everything runs, use `--runs 1 --workers 1` with `fig4_train_datasets.py` and `fig10_train_m.py`, `--iters 100` with `fig6_train_cttf.py`, and `--ks 1,2,3 --seeds 1` with `fig7_simulate.py`.

Options of `fig6_train_cttf.py`:

| Option | Values | Default |
|---|---|---|
| `--n` | number of visible units | required |
| `--m` | number of hidden units | value in `M_HIDDEN` for that n |
| `--model` | `sqrbm-XYZ`, `sqrbm-XZ`, `rbm` | `sqrbm-XYZ` |
| `--connectivity` | `geometric`, `random` | `geometric` |
| `--optimizer` | `cosine-clip`, `clip`, `plain` | `cosine-clip` |
| `--iters` | training iterations | 2000 |

## Methods in brief

**Targets (Fig. 3).** Each target is the computational-basis distribution |⟨v|ψ(p)⟩|² of an n-qubit chain evolved from |0…0⟩ through L = 10n layers. Each layer is a brickwork of Haar-random two-qubit gates (open boundaries), followed by a projective Z measurement of each qubit with probability p, including after the final layer. The random seed is set separately for each (n, p).

**Connectivity.** Hidden unit j is placed at position j·n/m on the ring of visible units and couples to its k nearest visible units in periodic distance, with ties going to the lower index (Appendix E). With `--connectivity random`, each hidden unit couples to k randomly chosen visible units instead, with one seeded mask per k (Appendix H).

**Training settings.**

| | Benchmarks (Figs. 4, 10) | Calibration (Fig. 5) | CTTF (Figs. 6, 8, 11) |
|---|---|---|---|
| Models | RBM, XZ and XYZ sqRBM | XYZ sqRBM, k = n | XYZ sqRBM (and RBM for Fig. 8) |
| Optimizer | AMSGrad, learning rate 0.05 | AMSGrad, learning rate 0.05 | AMSGrad, learning rate 0.05 with cosine decay |
| Gradient clipping | elementwise to ±5 | none | global norm 1.0 |
| Initialisation | U(±0.1); U(±0.5) for parity | U(±1/√n) | U(±1/√k) |
| Iterations | 2000; 3000 for parity | 2000 | 2000 |
| Repetitions | 200 seeds × 3 initialisations | 50 targets | 51 targets per p, 101 values of p |
| Hidden units m | `M_HIDDEN` in `fig4_train_datasets.py` | increased from `START_M[n]` until KL ≤ 0.1 | `M_HIDDEN` in `fig6_train_cttf.py` |

All runs use β = 1 and 64-bit floating point. The target instances for Figs. 5, 6, 8 and 11 are drawn with seed 42 from samples 1–100 of each `Probs_{n}/p_{p}` folder. Fig. 8 uses the 50 targets that Fig. 5 also uses.

**Minimum sufficient connectivity (Fig. 8).** For each target, k* is the smallest k at which the final KL divergence is at most 0.1. The figure shows the average of k* over the targets at each p, with 95% bootstrap intervals. A target that never reaches the threshold at any k ≤ n is counted as k* = n + 1, so the average is a lower bound wherever this happens (marked with triangles). The lower panel shows how many targets never reach it.

**Hardware cost (Fig. 7).** One layer of thermofield-double preparation of the Gibbs state, for n = 11, m = 30 and k = 1…11, is compiled with Qiskit (optimisation level 3) to the `FakeMarrakesh` calibration snapshot, restricted to its largest connected set of qubits with CZ and readout errors below 5%. Each k is averaged over 20 seeds. The calibration data ships with `qiskit-ibm-runtime`, so results can differ slightly between versions of that package.

## Running on a cluster

The training scripts run on a single GPU, and JAX uses the first GPU it sees. On a shared node, choose a free GPU explicitly, for example `CUDA_VISIBLE_DEVICES=1 python fig6_train_cttf.py --n 12`. Memory needs are small (under 1 GB for n = 12, m = 64). On an NVIDIA V100, the n = 12 panel of Fig. 6 takes roughly 3–4 hours. The benchmark scripts for Figs. 4 and 10 run on CPUs; set `--workers` to the number of cores.

`Complete_run.sh` is the PBS job script we used. Before using it elsewhere, adapt the node name, queue, module names, virtual-environment path and GPU index to your cluster, create the log folder with `mkdir -p Run_logs`, and run it with bash (it uses `source`). Commented-out sections can be enabled as needed.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{verma2026local,
  title   = {Local Connectivity as a Resource for Quantum Generative Learning},
  author  = {Verma, Harkirat and Das, Sourin},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

The benchmark setup follows M. Demidik, C. Tüysüz, N. Piatkowski, M. Grossi and K. Jansen, *Communications Physics* **8** (2025), doi:10.1038/s42005-025-02353-1.

## License

Released under the MIT License; see `LICENSE`.

## Contact

Harkirat Verma (hv24rs097@iiserkol.ac.in) and Sourin Das (sourin@iiserkol.ac.in), Department of Physical Sciences, IISER Kolkata.
