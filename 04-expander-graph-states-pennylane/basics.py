"""Basics demo: graph states in PennyLane.

Run:  python basics.py  (about 1 minute)

Steps
1. Entanglement across a cut: PennyLane vn_entropy == cut-rank over GF(2).
2. Compare graph families (8 vertices): average balanced-cut entanglement.
3. Noise: fidelity of the prepared state with depolarising noise per CZ.
4. Trainable MBQC: learn the 4 measurement angles of a 5-qubit chain so that
   it applies a random single-qubit unitary (plot of the loss).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.stats import unitary_group

from gstates.core import (cut_entropy_bits, cut_rank, mean_balanced_cut_entropy,
                          noisy_graph_state_fidelity, train_chain_to_unitary)

rng = np.random.default_rng(0)


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


families = {
    "path P8": nx.path_graph(8),
    "cycle C8": nx.cycle_graph(8),
    "grid 2x4": nx.convert_node_labels_to_integers(nx.grid_2d_graph(2, 4)),
    "cube Q3": nx.convert_node_labels_to_integers(nx.hypercube_graph(3)),
    "random 3-regular": nx.random_regular_graph(3, 8, seed=4),
}

# ---------------------------------------------------------------- 1
section("1. Cut entropy (PennyLane) vs cut-rank (GF(2))")
G = families["random 3-regular"]
for _ in range(3):
    A = sorted(rng.choice(8, 4, replace=False).tolist())
    print(f"A = {A}: vn_entropy = {cut_entropy_bits(G, A):.4f} bits, cut-rank = {cut_rank(G, A)}")

# ---------------------------------------------------------------- 2
section("2. Average entanglement over random balanced cuts (max = 4 bits)")
for name, G in families.items():
    print(f"{name:18s}: edges = {G.number_of_edges():2d}, "
          f"mean cut entropy = {mean_balanced_cut_entropy(G, 200, rng):.2f} bits")

# ---------------------------------------------------------------- 3
section("3. Preparation fidelity with depolarising noise after each CZ")
ps = [0.0, 0.005, 0.01, 0.02]
plt.figure(figsize=(5, 4))
for name, G in families.items():
    F = [noisy_graph_state_fidelity(G, p) for p in ps]
    plt.plot(ps, F, "o-", label=f"{name} ({G.number_of_edges()} CZ)")
    print(f"{name:18s}: " + ", ".join(f"F(p={p})={f:.3f}" for p, f in zip(ps, F)))
plt.xlabel("depolarising probability per qubit per CZ")
plt.ylabel("fidelity")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("results/noisy_fidelity.png", dpi=150)
print("Plot saved to results/noisy_fidelity.png")

# ---------------------------------------------------------------- 4
section("4. Trainable MBQC: learn chain angles for a random unitary")
U = unitary_group.rvs(2, random_state=7)
angles, hist = train_chain_to_unitary(U, n=5, steps=300, seed=2)
print(f"final loss (1 - mean fidelity) = {hist[-1]:.2e}")
print("learned angles (rad):", np.round(np.mod(angles, 2 * np.pi), 4))
plt.figure(figsize=(5, 3.5))
plt.semilogy(hist)
plt.xlabel("Adam step")
plt.ylabel("1 - fidelity")
plt.title("Learning MBQC measurement angles")
plt.tight_layout()
plt.savefig("results/mbqc_training.png", dpi=150)
print("Plot saved to results/mbqc_training.png")
