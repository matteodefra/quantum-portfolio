"""Graph states and stabilizer states in Qiskit.

* graph_state_circuit(adj): H on all qubits, then CZ on every edge.
* lc_unitary_circuit(adj, v): local Cliffords U with U |G> = |G * v>
  (up to global phase). With Qiskit conventions we found (and test):
      U = RX(pi/2) on v  and  S^dagger on every neighbour of v.
  This is (-iX_v)^(1/2) prod_{u in N(v)} (iZ_u)^(1/2) up to phase.
* stabilizer_to_graph(state): for any stabilizer state, find a graph G and
  the local operations so that the state is LC-equivalent to |G>
  (Van den Nest, Dehaene, De Moor, PRA 69, 022316 (2004)).
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import StabilizerState, Statevector

from .gf2 import rref_with
from .graphs import from_matrix


def graph_state_circuit(adj):
    """Circuit that prepares |G> from |0...0>. Vertex i = qubit i."""
    n = len(adj)
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            if (adj[i] >> j) & 1:
                qc.cz(i, j)
    return qc


def graph_statevector(adj):
    return Statevector(graph_state_circuit(adj))


def lc_unitary_circuit(adj, v):
    """Local Clifford circuit that maps |G> to |G * v> (up to phase)."""
    qc = QuantumCircuit(len(adj))
    qc.rx(np.pi / 2, v)
    for u in range(len(adj)):
        if (adj[v] >> u) & 1:
            qc.sdg(u)
    return qc


def stabilizer_to_graph(state):
    """Return (adj, hadamard_qubits, phase_qubits) for a StabilizerState.

    Steps (all over GF(2), signs are ignored because local Paulis fix them):
      1. Write the n stabilizer generators as rows [X | Z].
      2. Make the X block invertible by applying Hadamards (swap the X and Z
         columns) on a well-chosen set of qubits.
      3. Multiply by X^{-1}: the generators become [I | Gamma].
      4. Gamma is symmetric. A 1 on the diagonal means the generator has a Y
         on that qubit; a phase gate fixes it. The off-diagonal part of Gamma
         is the adjacency matrix of the graph.
    """
    tab = state.clifford
    X = tab.stab_x.astype(np.uint8)          # X[i, q]: generator i has X on qubit q
    Z = tab.stab_z.astype(np.uint8)
    n = X.shape[0]
    hadamards = []
    # Step 2: find qubits for the Hadamards.
    Xr, Zr, piv = rref_with(X, Z)
    r = len(piv)
    if r < n:
        # Rows r..n-1 have no X part. Their Z parts are independent; choose
        # pivot qubits of that block and apply H there.
        _, _, zpiv = rref_with(Zr[r:], np.zeros_like(Zr[r:]))
        hadamards = list(zpiv)
        X, Z = X.copy(), Z.copy()
        X[:, hadamards], Z[:, hadamards] = Z[:, hadamards].copy(), X[:, hadamards].copy()
    # Step 3: Gauss-Jordan on X gives [I | Gamma] (X now has full rank).
    Xr, Gamma, piv = rref_with(X, Z)
    assert len(piv) == n, "X block is not invertible; the Hadamard choice failed"
    assert (Gamma == Gamma.T).all(), "Gamma must be symmetric for a valid stabilizer state"
    phase_qubits = [q for q in range(n) if Gamma[q, q]]
    A = Gamma.copy()
    np.fill_diagonal(A, 0)
    return from_matrix(A), hadamards, phase_qubits


def code_state(stabilizers):
    """StabilizerState from a list of Pauli strings (Qiskit order: the
    rightmost character acts on qubit 0)."""
    return StabilizerState.from_stabilizer_list(stabilizers)
