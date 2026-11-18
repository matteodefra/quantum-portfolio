"""Basics demo: gflow + MBQC patterns in Qiskit.

Run:  python basics.py

Steps
1. Chain graph: find gflow, check that the pattern applies J(a_k)...J(a_0).
2. Brickwork-like graph (2 inputs): find gflow, check determinism with the
   deferred-measurement circuit.
3. Run the chain pattern as a DYNAMIC circuit (mid-circuit measurements and
   feed-forward) on AerSimulator and compare with the exact prediction.
"""
import numpy as np
from qiskit.quantum_info import Statevector, random_unitary

from mbqc.flow import find_gflow, measurement_order, verify_gflow
from mbqc.open_graph import brickwork_like, chain
from mbqc.pattern import (branch_maps, deferred_output_fidelity, dynamic_pattern_circuit,
                          j_gate, xy_basis)

rng = np.random.default_rng(7)


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


# ---------------------------------------------------------------- 1. chain
section("1. Chain of 5 qubits")
og = chain(5)
g, layer = find_gflow(og)
print("gflow g      :", g)
print("layers       :", layer, "(larger layer = measured earlier)")
print("valid gflow  :", verify_gflow(og, g, layer))
angles = {u: rng.uniform(0, 2 * np.pi) for u in og.measured}
M = branch_maps(og, {u: xy_basis(angles[u]) for u in og.measured})
U = np.eye(2)
for u in measurement_order(og, layer):
    U = j_gate(angles[u]) @ U
print("branch 0 == J(a3)J(a2)J(a1)J(a0) (up to norm):",
      np.allclose(M[0] * 2 ** (len(og.measured) / 2), U))

# ---------------------------------------------------------------- 2. brickwork
section("2. Brickwork-like graph, 2 inputs x 6 columns")
og2 = brickwork_like(2, 6)
flow2 = find_gflow(og2)
print("edges        :", sorted(og2.graph.edges))
print("has gflow    :", flow2 is not None)
g2, layer2 = flow2
print("depth (number of layers):", max(layer2.values()))
angles2 = {u: rng.uniform(0, 2 * np.pi) for u in og2.measured}
U_in = random_unitary(4, seed=11).data
F = deferred_output_fidelity(og2, angles2, g2, layer2, U_in)
print(f"fidelity(corrected pattern, branch 0) = {F:.12f}  (1 means deterministic)")

# ---------------------------------------------------------------- 3. dynamic
section("3. Dynamic circuit on AerSimulator (chain of 4)")
try:
    from qiskit import transpile
    from qiskit_aer import AerSimulator
except ImportError:
    print("qiskit-aer is not installed: skip this step.")
else:
    og3 = chain(4)
    g3, layer3 = find_gflow(og3)
    angles3 = {u: rng.uniform(0, 2 * np.pi) for u in og3.measured}
    U_in = random_unitary(2, seed=2).data
    qc = dynamic_pattern_circuit(og3, angles3, g3, layer3, U_in)
    with open("results/dynamic_chain_circuit.txt", "w") as f:
        f.write(str(qc.draw("text", fold=120)))
    sim = AerSimulator()
    shots = 20000
    counts = sim.run(transpile(qc, sim), shots=shots).result().get_counts()
    # Key format: "<out bits> <m bits>". The 'out' register comes first.
    p1_sampled = sum(c for k, c in counts.items() if k.split()[0] == "1") / shots
    # Exact prediction: output = J(a2)J(a1)J(a0) U_in |0>.
    U = np.eye(2)
    for u in measurement_order(og3, layer3):
        U = j_gate(angles3[u]) @ U
    psi_out = U @ U_in @ np.array([1, 0])
    print(f"P(output = 1): sampled = {p1_sampled:.4f}, exact = {abs(psi_out[1])**2:.4f}")
    print("All 8 outcome strings appear (feed-forward makes them all valid):",
          len({k.split()[1] for k in counts}) == 2 ** len(og3.measured))
    print("Circuit drawing saved to results/dynamic_chain_circuit.txt")
