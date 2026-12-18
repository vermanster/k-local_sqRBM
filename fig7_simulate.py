"""Fig. 7 (simulation): two-qubit gate cost of one layer of thermal-state preparation vs connectivity k.

The Gibbs state of a k-local sqRBM (n visible + m hidden qubits) is prepared as a thermofield
double (TFD): the system S is purified by a bath copy B, so 2(n + m) qubits are used
(Appendix I). The state starts as the TFD of H_0 = sum_q a_q Z_q, and each layer applies
    (i)  one Trotter step of the k-local Hamiltonian on S and its complex conjugate on B,
         which leaves a TFD of H_S invariant; only this step depends on k;
    (ii) a coupling exp(-i g (X_q X_q' + Z_q Z_q')) between each system qubit q and its bath
         partner q', without which the spectrum of the reduced system state cannot change.
Gate angles are random stand-ins; the gate count does not depend on their values.

Each circuit is compiled with Qiskit (optimisation level 3) twice: to the device, restricted
to its largest connected set of qubits with CZ and readout errors below 5%, and with
all-to-all connectivity. Their difference is the routing (SWAP) overhead. The estimated
success probability (ESP) is the product of (1 - error) over all gates and readouts.
Each k is averaged over several seeds, each setting the circuit angles, the transpiler seed
and (with --random_mask) the mask.

Output (plotted by fig7_graph.py):
    IBM_simulation_results/hardware_cost_vs_k[_random].csv   mean and std per k of: routed 2Q
        count, all-to-all 2Q count, 2Q depth, duration (us), ESP and log10(ESP)

Usage:
    python fig7_simulate.py                    # n = 11, m = 30, XYZ, k = 1..11, 20 seeds (paper)
    python fig7_simulate.py --ks 1,4,16 --seeds 2   # quick test
"""

import argparse
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.transpiler import Target
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import fake_provider

ROOT = Path(__file__).resolve().parent          # use .parent.parent if the script lives in scripts/
OUT_DIR = ROOT / "IBM_simulation_results"


def windows(n, m, k):
    """Geometric k-local neighbourhoods (Appendix E), one list of visible units per hidden unit."""
    out = []
    for j in range(m):
        x = j * n / m
        d = [min(abs(i - x), n - abs(i - x)) for i in range(n)]
        out.append(sorted(sorted(range(n), key=lambda i: (round(d[i], 9), i))[:k]))
    return out


def random_mask(n, m, k, rng):
    return [sorted(rng.choice(n, size=k, replace=False).tolist()) for _ in range(m)]


def add_pauli_rot(qc, pauli, theta, v, h):
    """exp(-i theta/2 Z_v P_h) for P in {Z, X, Y}."""
    if pauli == "Z":
        qc.rzz(theta, v, h)
    elif pauli == "X":
        qc.rzx(theta, v, h)
    elif pauli == "Y":                      # S X S^dag = Y
        qc.sdg(h); qc.rzx(theta, v, h); qc.s(h)


def tfd_layer_circuit(n, m, mask, paulis, layers, beta, rng):
    ns = n + m                               # system qubits: visible 0..n-1, hidden n..n+m-1
    qc = QuantumCircuit(2 * ns, ns)          # bath copy at +ns; only the system is measured
    for q in range(ns):                      # TFD of H_0 = sum_q a_q Z_q  (E(0)=+a, E(1)=-a)
        a = rng.uniform(0.2, 1.0)
        qc.ry(2 * np.arctan(np.exp(beta * a)), q)
        qc.cx(q, q + ns)
    sign = {"Z": -1, "X": -1, "Y": +1}       # bath angle = sign * system angle (conjugation)
    for _ in range(layers):
        for v in range(n):                   # visible Z fields (virtual rz: no hardware cost)
            t = rng.uniform(0.2, 1.0)
            qc.rz(t, v); qc.rz(-t, v + ns)
        for j in range(m):                   # hidden single-qubit fields
            h = n + j
            for P in paulis:
                t = rng.uniform(0.2, 1.0)
                if P == "Z":
                    qc.rz(t, h); qc.rz(-t, h + ns)
                elif P == "X":
                    qc.rx(t, h); qc.rx(-t, h + ns)
                elif P == "Y":
                    qc.ry(t, h); qc.ry(t, h + ns)
        for j, nbrs in enumerate(mask):      # k-local couplings Z_v P_h
            h = n + j
            for v in nbrs:
                for P in paulis:
                    t = rng.uniform(0.2, 1.0)
                    add_pauli_rot(qc, P, t, v, h)
                    add_pauli_rot(qc, P, sign[P] * t, v + ns, h + ns)
        for q in range(ns):                  # system-bath coupling (k-independent)
            g = rng.uniform(0.2, 1.0)
            qc.rxx(g, q, q + ns); qc.rzz(g, q, q + ns)
    qc.measure(range(ns), range(ns))
    return qc


def healthy_target(backend, max_2q_err=0.05, max_ro_err=0.05):
    """Copy of the backend target restricted to the largest connected set of qubits whose
    readout error and coupler errors are below the thresholds. Calibration snapshots of
    fake backends contain dead couplers (error = 1) and bad readout qubits that real
    devices exclude; leaving them in makes ESP meaningless."""
    t = backend.target
    twoq = "cz" if "cz" in t.operation_names else "ecr"
    good_q = {qa[0] for qa, p in t["measure"].items() if p is not None and p.error is not None
              and p.error < max_ro_err}
    edges = {qa for qa, p in t[twoq].items() if p is not None and p.error is not None
             and p.error < max_2q_err and qa[0] in good_q and qa[1] in good_q}
    adj = {q: set() for q in good_q}
    for a_, b_ in edges:
        adj[a_].add(b_); adj[b_].add(a_)
    seen, best = set(), []
    for q0 in good_q:                        # largest connected component
        if q0 in seen:
            continue
        comp, stack = [], [q0]
        seen.add(q0)
        while stack:
            u = stack.pop(); comp.append(u)
            for w in adj[u] - seen:
                seen.add(w); stack.append(w)
        best = max(best, comp, key=len)
    keep = sorted(best)
    new_index = {old: i for i, old in enumerate(keep)}
    new = Target(num_qubits=len(keep), dt=t.dt)
    for name in (twoq, "rz", "sx", "x", "measure", "reset", "delay", "id"):
        if name not in t.operation_names:
            continue
        props = {}
        for qa, p in t[name].items():
            if qa is None or any(q not in new_index for q in qa):
                continue
            if len(qa) == 2 and qa not in edges:
                continue
            props[tuple(new_index[q] for q in qa)] = p
        new.add_instruction(t.operation_from_name(name), props)
    return new


def esp(tqc, target):
    """Estimated success probability: prod (1 - error) over gates and measurements."""
    p = 1.0
    for inst in tqc.data:
        name = inst.operation.name
        if name in ("barrier", "delay"):
            continue
        qargs = tuple(tqc.find_bit(q).index for q in inst.qubits)
        try:
            err = target[name][qargs].error
        except Exception:
            err = None
        if err:
            p *= 1 - err
    return p


def two_q(tqc):
    return sum(1 for i in tqc.data if i.operation.num_qubits == 2 and i.operation.name != "barrier")


def two_q_depth(tqc):
    return tqc.depth(filter_function=lambda i: i.operation.num_qubits == 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", default="FakeMarrakesh")
    ap.add_argument("--n", type=int, default=11)
    ap.add_argument("--m", type=int, default=30)
    ap.add_argument("--paulis", default="XYZ", help="hidden Pauli set: Z, XZ or XYZ")
    ap.add_argument("--ks", default=None, help="comma-separated k values (default 1..n)")
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--random_mask", action="store_true", help="random mask, same edge count")
    ap.add_argument("--max_2q_err", type=float, default=0.05, help="exclude couplers above this error")
    ap.add_argument("--max_ro_err", type=float, default=0.05, help="exclude qubits above this readout error")
    a = ap.parse_args()

    backend = getattr(fake_provider, a.backend)()
    tgt = healthy_target(backend, a.max_2q_err, a.max_ro_err)
    basis = [g for g in tgt.operation_names if g in ("cz", "ecr", "rz", "sx", "x")]
    rep_delay = backend.configuration().default_rep_delay
    rep_delay = rep_delay if rep_delay < 1e-2 else rep_delay * 1e-6   # seconds
    paulis = list(a.paulis)
    print(f"{a.backend}: n={a.n} m={a.m} W_h={a.paulis} layers={a.layers} seeds={a.seeds} "
          f"mask={'random' if a.random_mask else 'geometric'}  qubits used={2*(a.n+a.m)} "
          f"of {tgt.num_qubits} healthy (of {backend.num_qubits})")
    print(" k | 2Q routed      | 2Q all-to-all | routing overhead | 2Q depth    | duration us  | ESP")

    keys = ("2q", "2q_ideal", "depth2q", "dur", "esp", "log10esp")
    rows = []
    ks = [int(x) for x in a.ks.split(",")] if a.ks else list(range(1, a.n + 1))
    for k in ks:
        R = {key: [] for key in keys}
        for s in range(a.seeds):
            rng = np.random.default_rng(1000 + s)
            mask = random_mask(a.n, a.m, k, rng) if a.random_mask else windows(a.n, a.m, k)
            qc = tfd_layer_circuit(a.n, a.m, mask, paulis, a.layers, 1.0, np.random.default_rng(s))
            routed = generate_preset_pass_manager(target=tgt, optimization_level=3,
                                                  seed_transpiler=s).run(qc)
            ideal = generate_preset_pass_manager(basis_gates=basis, optimization_level=3,
                                                 seed_transpiler=s).run(qc)
            R["2q"].append(two_q(routed))
            R["2q_ideal"].append(two_q(ideal))
            R["depth2q"].append(two_q_depth(routed))
            R["dur"].append(routed.estimate_duration(tgt, unit="s") * 1e6)
            e = esp(routed, tgt)
            R["esp"].append(e)
            R["log10esp"].append(np.log10(max(e, 1e-300)))
        mu = {key: np.mean(v) for key, v in R.items()}
        sd = {key: np.std(v) for key, v in R.items()}
        rows.append([k] + [x for key in keys for x in (mu[key], sd[key])])
        print(f"{k:2d} | {mu['2q']:6.0f} ± {sd['2q']:4.0f} | {mu['2q_ideal']:6.0f}       | "
              f"{mu['2q'] - mu['2q_ideal']:6.0f}           | {mu['depth2q']:4.0f} ± {sd['depth2q']:3.0f} | "
              f"{mu['dur']:5.1f} ± {sd['dur']:4.1f} | {10**mu['log10esp']:.1e} (geo. mean)", flush=True)
    print(f"per-shot wall time = duration + rep_delay ({rep_delay*1e6:.0f} us default on this backend)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"hardware_cost_vs_k{'_random' if a.random_mask else ''}.csv"
    header = ",".join(["k"] + [f"{key}_{s}" for key in keys for s in ("mean", "std")])
    np.savetxt(out, np.array(rows), delimiter=",", header=header, comments="", fmt="%.6g")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()