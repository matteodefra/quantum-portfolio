"""Graph-state tools with PennyLane.

Wire convention: vertex v of the networkx graph = PennyLane wire v.
PennyLane state vectors are BIG-ENDIAN: wire 0 is the most significant bit,
so psi.reshape([2] * n) has axis k = wire k.
"""
import networkx as nx
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp


# ---------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------
def prepare_graph_state(G, noise_p=0.0):
    """Quantum function: |+> on every vertex, CZ on every edge.
    If noise_p > 0, a depolarising channel follows each CZ on both qubits
    (needs a mixed-state device such as default.mixed)."""
    for v in G.nodes:
        qml.Hadamard(wires=v)
    for u, v in G.edges:
        qml.CZ(wires=[u, v])
        if noise_p > 0:
            qml.DepolarizingChannel(noise_p, wires=u)
            qml.DepolarizingChannel(noise_p, wires=v)


def graph_state_vector(G):
    """Return the graph-state vector (numpy array, length 2^n)."""
    n = G.number_of_nodes()
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circuit():
        prepare_graph_state(G)
        return qml.state()

    return np.asarray(circuit())


# ---------------------------------------------------------------------------
# Entanglement across a cut
# ---------------------------------------------------------------------------
def cut_entropy_bits(G, A):
    """Von Neumann entropy (base 2) of the reduced state on vertex set A,
    computed by PennyLane."""
    n = G.number_of_nodes()
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circuit():
        prepare_graph_state(G)
        return qml.vn_entropy(wires=list(A), log_base=2)

    return float(circuit())


def gf2_rank(M):
    """Rank of a 0/1 matrix over GF(2)."""
    M = np.array(M, dtype=np.uint8) % 2
    r = 0
    for c in range(M.shape[1]):
        nz = np.nonzero(M[r:, c])[0]
        if len(nz) == 0:
            continue
        p = r + nz[0]
        M[[r, p]] = M[[p, r]]
        for i in np.nonzero(M[:, c])[0]:
            if i != r:
                M[i] ^= M[r]
        r += 1
        if r == M.shape[0]:
            break
    return r


def cut_rank(G, A):
    """Cut-rank: rank over GF(2) of the adjacency block Gamma[A, V \\ A].
    Theorem (Hein, Eisert, Briegel 2004): it equals the entanglement
    entropy of |G> across the cut (A, V \\ A), in bits."""
    n = G.number_of_nodes()
    Gamma = nx.to_numpy_array(G, nodelist=range(n), dtype=int)
    B = [v for v in range(n) if v not in A]
    return gf2_rank(Gamma[np.ix_(list(A), B)])


def mean_balanced_cut_entropy(G, samples, rng):
    """Average cut-rank over random balanced bipartitions."""
    n = G.number_of_nodes()
    vals = [cut_rank(G, rng.choice(n, n // 2, replace=False)) for _ in range(samples)]
    return float(np.mean(vals))


# ---------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------
def noisy_graph_state_fidelity(G, p):
    """Fidelity <G| rho |G> after preparation with depolarising noise p per CZ."""
    n = G.number_of_nodes()
    dev = qml.device("default.mixed", wires=n)

    @qml.qnode(dev)
    def circuit():
        prepare_graph_state(G, noise_p=p)
        return qml.density_matrix(wires=range(n))

    rho = np.asarray(circuit())
    psi = graph_state_vector(G)
    return float(np.real(np.conj(psi) @ rho @ psi))


# ---------------------------------------------------------------------------
# Trainable MBQC on a chain (outcome-0 branch)
# ---------------------------------------------------------------------------
def make_chain_mbqc(n):
    """QNode for a chain of n qubits. Wire 0 = input, wire n-1 = output.

    Measured wires 0..n-2 are rotated so that an XY measurement at angle a
    becomes a Z measurement: PhaseShift(-a) then Hadamard. We return the full
    state; branch0_output() keeps the outcome-0 branch (all measured wires
    in |0>). The corrections that make the other branches equal are the
    subject of project 01; here we train on branch 0, which is enough to
    learn the angles.
    """
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev, interface="autograd")
    def circuit(angles, input_params):
        qml.Rot(*input_params, wires=0)              # arbitrary input state
        for w in range(1, n):
            qml.Hadamard(wires=w)
        for w in range(n - 1):
            qml.CZ(wires=[w, w + 1])
        for w in range(n - 1):
            qml.PhaseShift(-angles[w], wires=w)
            qml.Hadamard(wires=w)
        return qml.state()

    return circuit


def branch0_output(state, n):
    """Normalised output-qubit state when all measured qubits give outcome 0."""
    psi = state.reshape([2] * n)
    out = psi[(0,) * (n - 1)]                         # fix wires 0..n-2 to |0>
    return out / pnp.sqrt(pnp.sum(pnp.abs(out) ** 2))


def train_chain_to_unitary(U_target, n=5, steps=300, n_inputs=4, seed=0, lr=0.1):
    """Learn measurement angles so that the chain applies U_target (up to a
    global phase) on the outcome-0 branch. Returns (angles, loss history)."""
    rng = np.random.default_rng(seed)
    circuit = make_chain_mbqc(n)
    inputs = [rng.uniform(0, 2 * np.pi, 3) for _ in range(n_inputs)]
    targets = [U_target @ qml.matrix(qml.Rot(*p, wires=0))[:, 0] for p in inputs]

    def cost(angles):
        loss = 0.0
        for p, t in zip(inputs, targets):
            out = branch0_output(circuit(angles, pnp.array(p, requires_grad=False)), n)
            # overlap <t|out> written with sum (autograd has no vdot gradient)
            loss = loss + 1 - pnp.abs(pnp.sum(pnp.conj(t) * out)) ** 2
        return loss / len(inputs)

    angles = pnp.array(rng.uniform(0, 2 * np.pi, n - 1), requires_grad=True)
    opt = qml.AdamOptimizer(lr)
    history = []
    for _ in range(steps):
        angles, loss = opt.step_and_cost(cost, angles)
        history.append(float(loss))
    return angles, history
