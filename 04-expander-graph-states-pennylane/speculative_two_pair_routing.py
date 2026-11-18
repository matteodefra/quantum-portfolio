"""SPECULATIVE RESEARCH: are expander graph states better MBQC/network
resources for routing TWO Bell pairs at the same time?

Background
----------
From any connected graph state, Pauli measurements can extract ONE Bell pair
between any two vertices (measure along a path). Extracting TWO Bell pairs
(a1-b1 and a2-b2) at the same time is harder: it asks whether the graph
'two disjoint edges' is a vertex-minor of G on {a1, b1, a2, b2}. Deciding
vertex-minors is NP-hard in general (Dahlberg, Helsen, Wehner 2018-2020).

Question: what fraction of random target pairings can be routed by Pauli
measurements, for expanders (random regular graphs, Petersen graph) versus
cycles, grids and trees with the same number of vertices?

Hypothesis: expansion gives many vertex-disjoint paths and high cut-rank, so
expanders route almost every pairing, while cycles fail when the pairs cross.

Method (brute force)
--------------------
* PennyLane prepares |G> (state vector).
* For each pairing, try all 3^(n-4) choices of X/Y/Z measurement on the other
  vertices. We follow the outcome-0 branch (or outcome 1 if outcome 0 has
  zero probability). Pauli measurements on graph states only change the other
  branches by local Paulis, so one branch is enough.
* Success test on the remaining 4 qubits:
     S(a1) = 1 bit, S(a2) = 1 bit, S({a1, b1}) = 0
  -> the state is (Bell pair on a1-b1) x (Bell pair on a2-b2) up to local
  unitaries.

Run:  python speculative_two_pair_routing.py --quick   (n = 8, ~1 min)
      python speculative_two_pair_routing.py           (n = 10, longer)
"""
import argparse
import itertools
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from gstates.core import graph_state_vector

SQ2 = 1 / np.sqrt(2)
BASES = {   # rows = kets for outcome 0 and outcome 1
    "X": SQ2 * np.array([[1, 1], [1, -1]], dtype=complex),
    "Y": SQ2 * np.array([[1, 1j], [1, -1j]], dtype=complex),
    "Z": np.eye(2, dtype=complex),
}


def measure_out(psi, wires_to_measure, labels):
    """Project the given wires onto one Pauli outcome each. psi is a tensor
    with one axis per remaining wire, in increasing wire order. We measure
    from the highest wire down, so lower axis numbers stay valid."""
    order = sorted(zip(wires_to_measure, labels), reverse=True)
    for w, l in order:
        for s in (0, 1):
            new = np.tensordot(np.conj(BASES[l][s]), psi, axes=([0], [w]))
            nrm = np.linalg.norm(new)
            if nrm > 1e-9:
                psi = new / nrm
                break
    return psi


def entropy_bits(psi4, keep):
    """Entropy of the subsystem 'keep' (axes of the 4-qubit tensor psi4)."""
    rest = [a for a in range(4) if a not in keep]
    M = np.transpose(psi4, list(keep) + rest).reshape(2 ** len(keep), -1)
    ev = np.linalg.eigvalsh(M @ M.conj().T)
    ev = ev[ev > 1e-12]
    return float(-(ev * np.log2(ev)).sum())


def can_route_two_pairs(psi_full, n, a1, b1, a2, b2):
    """Return the first X/Y/Z labelling that gives two Bell pairs, or None."""
    terminals = sorted([a1, b1, a2, b2])
    pos = {t: i for i, t in enumerate(terminals)}          # axis after measuring
    others = [w for w in range(n) if w not in terminals]
    psi0 = psi_full.reshape([2] * n)
    for labels in itertools.product("XYZ", repeat=len(others)):
        # After measuring 'others', the axes are the terminals in sorted order.
        # measure_out needs the CURRENT axis index of each wire: since we
        # measure from the highest wire down, axis index = wire index.
        psi4 = measure_out(psi0, others, labels)
        if (abs(entropy_bits(psi4, [pos[a1]]) - 1) < 1e-6
                and abs(entropy_bits(psi4, [pos[a2]]) - 1) < 1e-6
                and entropy_bits(psi4, [pos[a1], pos[b1]]) < 1e-6):
            return "".join(labels)
    return None


def families(n, rng):
    out = {f"cycle C{n}": nx.cycle_graph(n),
           f"grid 2x{n // 2}": nx.convert_node_labels_to_integers(nx.grid_2d_graph(2, n // 2)),
           "random tree": nx.random_labeled_tree(n, seed=int(rng.integers(1 << 30)))}
    if n == 10:
        out["Petersen (expander)"] = nx.petersen_graph()
    for i in range(2):
        out[f"random 3-regular #{i}"] = nx.random_regular_graph(3, n, seed=int(rng.integers(1 << 30)))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    n, pairings = (8, 10) if args.quick else (10, 25)
    rng = np.random.default_rng(11)

    results = {}
    for name, G in families(n, rng).items():
        psi = graph_state_vector(G)
        ok = 0
        for _ in range(pairings):
            a1, b1, a2, b2 = (int(x) for x in rng.choice(n, 4, replace=False))
            if can_route_two_pairs(psi, n, a1, b1, a2, b2) is not None:
                ok += 1
        results[name] = ok / pairings
        print(f"{name:24s}: edges = {G.number_of_edges():2d}, routable pairings = {ok}/{pairings}")

    plt.figure(figsize=(6, 3.5))
    plt.barh(list(results), list(results.values()), color="#6baed6")
    plt.xlabel("fraction of random 2-pair targets routable by Pauli measurements")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(f"results/two_pair_routing_n{n}.png", dpi=150)
    with open(f"results/two_pair_routing_n{n}.json", "w") as f:
        json.dump(results, f, indent=1)
    print(f"\nSaved results/two_pair_routing_n{n}.png and .json")
    print("Next step: compare with vertex-minor theory and with LC + Pauli strategies.")


if __name__ == "__main__":
    main()
