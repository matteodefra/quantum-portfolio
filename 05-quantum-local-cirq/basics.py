"""Basics demo: a quantum LOCAL simulator in Cirq.

Run:  python basics.py  (about 1 minute)

Steps
1. Build a 1-round protocol on a 4-cycle and print the Cirq circuit.
2. Light-cone check: nodes farther than r cannot influence node v.
3. Sampling on a cycle: output correlations vanish beyond distance 2r
   (two nodes at distance > 2r have disjoint light cones).
"""
import networkx as nx
import numpy as np

from qlocal.network import QuantumLocalNetwork

rng = np.random.default_rng(3)


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


# ---------------------------------------------------------------- 1
section("1. One round on a 4-cycle")
net = QuantumLocalNetwork(nx.cycle_graph(4))
params = net.random_params(1, rng)
c = net.circuit(1, params)
print(f"qubits = {len(net.qubits)} (one per port + one memory per node), moments = {len(c)}")
with open("results/cycle4_one_round.txt", "w") as f:
    f.write(c.to_text_diagram(transpose=False, precision=2))
print("Circuit diagram saved to results/cycle4_one_round.txt")

# ---------------------------------------------------------------- 2
section("2. Light cone on a path of 6 nodes")
G = nx.path_graph(6)
net = QuantumLocalNetwork(G)
dist = nx.single_source_shortest_path_length(G, 0)
for r in (1, 2):
    p1 = net.random_params(r, rng)
    rho1 = net.reduced_state(net.final_state(r, p1), net.node_qubits(0))
    for far in range(1, 6):
        p2 = [dict(layer) for layer in p1]
        for layer in p2:
            layer[far] = rng.uniform(0, 2 * np.pi, net.params_per_node(far))
        rho2 = net.reduced_state(net.final_state(r, p2), net.node_qubits(0))
        changed = not np.allclose(rho1, rho2, atol=1e-7)
        print(f"r={r}: change node {far} (distance {dist[far]}) -> node 0 state changes: {changed}")

# ---------------------------------------------------------------- 3
section("3. Output correlations vs distance on a cycle of 8 nodes (r = 1)")
G = nx.cycle_graph(8)
net = QuantumLocalNetwork(G)
reps, trials, r = 4000, 8, 1
corr = {d: [] for d in range(1, 5)}
for _ in range(trials):
    samples, nodes = net.sample_outputs(r, net.random_params(r, rng), reps, seed=int(rng.integers(1 << 30)))
    z = 1 - 2 * samples.astype(float)               # bit 0 -> +1, bit 1 -> -1
    for u in range(8):
        for v in range(u + 1, 8):
            d = min(v - u, 8 - (v - u))
            cov = np.mean(z[:, u] * z[:, v]) - np.mean(z[:, u]) * np.mean(z[:, v])
            corr[d].append(abs(cov))
for d, vals in corr.items():
    print(f"distance {d}: mean |connected <Z Z>| = {np.mean(vals):.4f}"
          f"   (statistical noise ~ {1 / np.sqrt(reps):.4f})")
print("Expected: correlations can appear for distance <= 2r = 2; for distance > 2 the")
print("light cones are disjoint, so the values are only statistical noise.")
