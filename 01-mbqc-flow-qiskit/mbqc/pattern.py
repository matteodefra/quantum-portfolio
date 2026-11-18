"""Simulate MBQC measurement patterns.

Three tools are in this module:

1. deferred_pattern_circuit: a Qiskit circuit with NO mid-circuit measurement.
   Each measurement is replaced by a basis change, and each classically
   controlled correction is replaced by a quantum controlled gate
   (principle of deferred measurement). We can then use Statevector.

2. dynamic_pattern_circuit: a Qiskit circuit WITH mid-circuit measurements
   and classically controlled corrections (if_test). Run it on AerSimulator.
   This is how the pattern runs on real hardware.

3. branch_maps: a pure-numpy reference. It computes, for each measurement
   outcome string s, the linear map M_s from the input space to the output
   space, with NO corrections. We use it to test determinism.

Conventions
-----------
* An XY-plane measurement at angle a has the basis
      |+_a> = (|0> + e^{ia}|1>)/sqrt2   (outcome 0)
      |-_a> = (|0> - e^{ia}|1>)/sqrt2   (outcome 1)
* With this convention, one step of a chain applies
      J(a) = H . diag(1, e^{-ia})      (see j_gate).
* In numpy helpers (branch_maps) we use BIG-ENDIAN order: the first qubit in a
  list is the most significant bit. Qiskit uses little-endian order; we convert
  with Statevector.reverse_qargs() where needed.
"""
import itertools
import string

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Pauli

from .flow import measurement_order
from .open_graph import odd_neighbourhood

SQ2 = 1 / np.sqrt(2)


# ---------------------------------------------------------------------------
# Measurement bases
# ---------------------------------------------------------------------------
def xy_basis(alpha):
    """2x2 array. Row s is the basis ket for outcome s of an XY measurement."""
    return SQ2 * np.array([[1, np.exp(1j * alpha)],
                           [1, -np.exp(1j * alpha)]], dtype=complex)


# Pauli bases as special cases. X = XY(0), Y = XY(pi/2), Z = computational.
PAULI_BASES = {
    "X": xy_basis(0.0),
    "Y": xy_basis(np.pi / 2),
    "Z": np.eye(2, dtype=complex),
}


def j_gate(alpha):
    """The single-qubit gate that one chain step applies (outcome 0 branch)."""
    H = SQ2 * np.array([[1, 1], [1, -1]])
    return H @ np.diag([1, np.exp(-1j * alpha)])


# ---------------------------------------------------------------------------
# 1. Deferred-measurement circuit (Statevector simulation)
# ---------------------------------------------------------------------------
def _prepare_resource(qc, og, input_unitary):
    """Add input preparation, |+> preparation and CZ entanglers to qc."""
    if input_unitary is not None:
        qc.unitary(input_unitary, og.inputs, label="U_in")
    for v in range(og.n):
        if v not in og.inputs:
            qc.h(v)                       # non-input qubits start in |+>
    for u, v in og.graph.edges:
        qc.cz(u, v)                       # graph-state entangler


def deferred_pattern_circuit(og, angles, g, layer, input_unitary=None):
    """Build the pattern as a unitary circuit (deferred measurement).

    angles : dict vertex -> XY angle for every measured vertex.
    g, layer : a gflow from flow.find_gflow.
    input_unitary : optional matrix that prepares the input state from |0..0>.

    After the circuit, the reduced state of the output qubits equals the
    deterministic output of the pattern (if the gflow is correct).
    """
    qc = QuantumCircuit(og.n)
    _prepare_resource(qc, og, input_unitary)
    for u in measurement_order(og, layer):
        # Basis change: P(-a) then H maps |+_a> -> |0> and |-_a> -> |1>.
        # After this, "measure u in the XY basis" = "measure u in Z".
        qc.p(-angles[u], u)
        qc.h(u)
        # Corrections X_{g(u)}^{s_u} Z_{Odd(g(u)) \ {u}}^{s_u},
        # with s_u now stored coherently in qubit u.
        for v in sorted(g[u]):
            qc.cx(u, v)
        for w in sorted(odd_neighbourhood(og.graph, g[u]) - {u}):
            qc.cz(u, w)
    return qc


# ---------------------------------------------------------------------------
# 2. Dynamic circuit with real mid-circuit measurements (AerSimulator)
# ---------------------------------------------------------------------------
def dynamic_pattern_circuit(og, angles, g, layer, input_unitary=None):
    """Build the pattern with mid-circuit measurements and if_test corrections.

    Classical register 'm' stores the measurement outcomes.
    Classical register 'out' stores a final Z measurement of the outputs.
    """
    q = QuantumRegister(og.n, "q")
    m = ClassicalRegister(len(og.measured), "m")
    out = ClassicalRegister(len(og.outputs), "out")
    qc = QuantumCircuit(q, m, out)
    _prepare_resource(qc, og, input_unitary)
    cbit = {u: m[i] for i, u in enumerate(og.measured)}
    for u in measurement_order(og, layer):
        qc.p(-angles[u], u)
        qc.h(u)
        qc.measure(u, cbit[u])
        corr_x = sorted(g[u])
        corr_z = sorted(odd_neighbourhood(og.graph, g[u]) - {u})
        if corr_x or corr_z:
            # Feed-forward: apply the corrections only if the outcome is 1.
            with qc.if_test((cbit[u], 1)):
                for v in corr_x:
                    qc.x(v)
                for w in corr_z:
                    qc.z(w)
    for i, o in enumerate(og.outputs):
        qc.measure(o, out[i])
    return qc


# ---------------------------------------------------------------------------
# 3. Numpy reference: branch maps (no corrections)
# ---------------------------------------------------------------------------
def branch_maps(og, bases):
    """Return an array M with shape (2^m, 2^|O|, 2^|I|).

    M[s] is the (unnormalised) linear map from inputs to outputs when the
    measured vertices give outcome string s (big-endian over og.measured).
    bases : dict vertex -> 2x2 array (row s = ket of outcome s).

    Method: write the open-graph state as a tensor with one index per qubit,
    then contract each measured index with the conjugate basis vector.
    """
    n, I, O, Ms = og.n, og.inputs, og.outputs, og.measured
    # grid[q, x] = value of qubit q in computational basis state number x.
    grid = np.indices((2,) * n).reshape(n, -1)
    # CZ on every edge gives a phase (-1)^(x_u x_v).
    phase = np.ones(2 ** n)
    for u, v in og.graph.edges:
        phase *= (-1.0) ** (grid[u] & grid[v])
    norm = SQ2 ** (n - len(I))          # from the |+> states on non-inputs

    letters = string.ascii_letters
    qubit_idx = letters[:n]
    out_idx = "".join(qubit_idx[o] for o in O)
    meas_idx = letters[n:n + len(Ms)]
    subs = [qubit_idx] + [meas_idx[k] + qubit_idx[u] for k, u in enumerate(Ms)]
    expr = ",".join(subs) + "->" + meas_idx + out_idx
    ops = [np.conj(bases[u]) for u in Ms]

    columns = []
    for inp in range(2 ** len(I)):
        bits = [(inp >> (len(I) - 1 - k)) & 1 for k in range(len(I))]
        mask = np.ones(2 ** n)
        for k, q in enumerate(I):
            mask *= (grid[q] == bits[k])  # input qubit q is fixed to bits[k]
        psi = (norm * phase * mask).reshape((2,) * n)
        T = np.einsum(expr, psi, *ops)
        columns.append(T.reshape(2 ** len(Ms), 2 ** len(O)))
    return np.stack(columns, axis=-1)


def output_paulis(k):
    """All 4^k Pauli matrices on k qubits (as numpy arrays)."""
    return [Pauli("".join(p)).to_matrix() for p in itertools.product("IXYZ", repeat=k)]


def is_deterministic(maps, tol=1e-7):
    """True if all branches are equally likely and equal up to an output Pauli.

    IMPORTANT: use this test only for PAULI measurements (X, Y, Z bases).
    For Pauli bases, a Pauli correction on a later qubit only swaps its two
    outcomes, so a deterministic pattern needs no angle adaptation and every
    branch equals (output Pauli) x (branch 0). For general angles the pattern
    must ADAPT later angles, and this fixed-angle test does not apply; use the
    deferred-measurement circuit instead. We test by brute force.
    """
    M0 = maps[0]
    n0 = np.linalg.norm(M0)
    if n0 < tol:
        return False
    paulis = output_paulis(int(np.log2(M0.shape[0])))
    for Ms in maps[1:]:
        ns = np.linalg.norm(Ms)
        if abs(ns - n0) > tol:
            return False                       # branches not equally likely
        best = max(abs(np.vdot(P @ M0, Ms)) for P in paulis) / (n0 * ns)
        if best < 1 - tol:
            return False                       # no Pauli fixes this branch
    return True


def is_isometry(M, tol=1e-7):
    """True if M is proportional to an isometry (M^dag M ~ identity).

    A deterministic pattern that loses the input (for example, a Z
    measurement on the input) is not useful. This check removes such cases.
    """
    A = M.conj().T @ M
    if abs(A[0, 0]) < tol:
        return False
    return np.allclose(A / A[0, 0], np.eye(A.shape[0]), atol=tol)


# ---------------------------------------------------------------------------
# Convenience check used in demos and tests
# ---------------------------------------------------------------------------
def deferred_output_fidelity(og, angles, g, layer, input_unitary):
    """Compare the corrected pattern with the outcome-0 branch.

    (a) Run the deferred-measurement circuit and keep the reduced output state.
    (b) Take the outcome-0 branch map from the numpy reference.
    If the corrections are right, (a) is pure and equals (b): fidelity = 1.
    """
    from qiskit.quantum_info import Statevector, partial_trace

    qc = deferred_pattern_circuit(og, angles, g, layer, input_unitary)
    rho = partial_trace(Statevector(qc), og.measured).reverse_qargs()  # big-endian
    prep = QuantumCircuit(len(og.inputs))
    prep.unitary(input_unitary, range(len(og.inputs)))
    psi_in = Statevector(prep).reverse_qargs().data
    M = branch_maps(og, {u: xy_basis(angles[u]) for u in og.measured})
    out = M[0] @ psi_in
    out /= np.linalg.norm(out)
    return float(np.real(np.vdot(out, rho.data @ out)))
