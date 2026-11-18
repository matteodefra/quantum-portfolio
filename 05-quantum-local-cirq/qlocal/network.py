"""Quantum LOCAL model simulator (Cirq).

Model
-----
The network is a graph G. Each node v holds one qubit per incident edge,
called a 'port' qubit (port v->u is the qubit that v sends to u), plus
'memory' private qubits that never leave the node. All qubits start in |0>.
One ROUND is:
  1. LOCAL step: every node applies a unitary on its own qubits
     (here a small parameterised circuit);
  2. COMMUNICATION step: on every edge (u, v), the two port qubits are
     swapped, i.e. each node sends one qubit to each neighbour.
After r rounds, a final local step computes the outputs; each node then
measures its qubits.

Messages are 1 qubit per edge per round (a bounded-message variant of the
quantum LOCAL model). The model is exactly causal: after r rounds, the
reduced state of node v depends only on nodes at distance <= r. The test
suite checks this numerically.

Design: the protocol is first written as a list of 'gate specs'
(kind, qubits, parameter index). Cirq circuits are built from these specs.
The same specs also drive a small differentiable simulator (fast_sim.py),
which we use for gradient-based optimisation.
"""
import cirq
import numpy as np


class QuantumLocalNetwork:
    """Build and simulate r-round quantum LOCAL algorithms on a graph."""

    def __init__(self, G, memory=1):
        if any(G.degree(v) == 0 for v in G.nodes):
            raise ValueError("isolated nodes have no port qubits")
        self.G = G
        self.nodes = sorted(G.nodes)
        # ports[v][u] = qubit held by v that faces neighbour u.
        self.ports = {v: {u: cirq.NamedQubit(f"n{v}->{u}") for u in sorted(G.neighbors(v))}
                      for v in self.nodes}
        # Private memory: without it, a node loses every qubit it holds in
        # each communication step, so it cannot keep anything for later.
        self.memory = {v: [cirq.NamedQubit(f"n{v}_mem{i}") for i in range(memory)]
                       for v in self.nodes}
        self.qubits = [q for v in self.nodes for q in self.node_qubits(v)]
        self.index = {q: i for i, q in enumerate(self.qubits)}

    # ------------------------------------------------------------ parameters
    def node_qubits(self, v):
        """Port qubits first (in neighbour order), then memory qubits."""
        return list(self.ports[v].values()) + self.memory[v]

    def params_per_node(self, v):
        """Ry, Rz on each qubit, a CZ chain, a SWAP^t on every pair, Ry on each qubit."""
        k = len(self.node_qubits(v))
        return 3 * k + k * (k - 1) // 2

    def num_params(self, rounds):
        return (rounds + 1) * sum(self.params_per_node(v) for v in self.nodes)

    def random_params(self, rounds, rng):
        """One parameter vector per node per local step (rounds + 1 steps)."""
        return [{v: rng.uniform(0, 2 * np.pi, self.params_per_node(v)) for v in self.nodes}
                for _ in range(rounds + 1)]

    def flatten(self, params):
        return np.concatenate([p[v] for p in params for v in self.nodes])

    def unflatten(self, x, rounds):
        params, i = [], 0
        for _ in range(rounds + 1):
            layer = {}
            for v in self.nodes:
                k = self.params_per_node(v)
                layer[v] = np.asarray(x[i:i + k])
                i += k
            params.append(layer)
        return params

    # ------------------------------------------------------------ gate specs
    def local_step_specs(self, v, offset):
        """Gate specs of the local unitary of node v. Parameter indices start
        at 'offset' in the flat parameter vector."""
        qs = self.node_qubits(v)
        k = len(qs)
        specs = []
        for i, q in enumerate(qs):
            specs += [("ry", (q,), offset + 2 * i), ("rz", (q,), offset + 2 * i + 1)]
        for a, b in zip(qs, qs[1:]):
            specs.append(("cz", (a, b), None))          # entangle qubits inside the node
        pairs = [(a, b) for i, a in enumerate(qs) for b in qs[i + 1:]]
        for j, (a, b) in enumerate(pairs):
            # Partial SWAP on every pair: exponent 1 moves a qubit between
            # ports and memory, so a node can STORE and FORWARD qubits.
            specs.append(("swap_pow", (a, b), offset + 3 * k + j))
        for i, q in enumerate(qs):
            specs.append(("ry", (q,), offset + 2 * k + i))
        return specs

    def protocol_specs(self, rounds):
        """All gate specs of an r-round protocol plus the final local step."""
        specs, offset = [], 0
        for t in range(rounds + 1):
            for v in self.nodes:
                specs += self.local_step_specs(v, offset)
                offset += self.params_per_node(v)
            if t < rounds:                               # communication step
                specs += [("swap", (self.ports[u][v], self.ports[v][u]), None)
                          for u, v in self.G.edges]
        return specs

    # ------------------------------------------------------------ Cirq circuit
    @staticmethod
    def spec_to_op(spec, x):
        kind, qs, i = spec
        if kind == "ry":
            return cirq.ry(x[i])(*qs)
        if kind == "rz":
            return cirq.rz(x[i])(*qs)
        if kind == "cz":
            return cirq.CZ(*qs)
        if kind == "swap_pow":
            return (cirq.SWAP ** (x[i] / np.pi))(*qs)
        if kind == "swap":
            return cirq.SWAP(*qs)
        raise ValueError(kind)

    def circuit(self, rounds, params):
        """Cirq circuit of the protocol. params: nested list or flat vector."""
        x = params if isinstance(params, np.ndarray) else self.flatten(params)
        return cirq.Circuit(self.spec_to_op(s, x) for s in self.protocol_specs(rounds))

    # ------------------------------------------------------------ simulation
    def final_state(self, rounds, params):
        result = cirq.Simulator().simulate(self.circuit(rounds, params), qubit_order=self.qubits)
        return result.final_state_vector

    def reduced_state(self, state, qubits):
        """Reduced density matrix of the given qubits (in the given order)."""
        idx = [self.index[q] for q in qubits]
        return cirq.density_matrix_from_state_vector(state, indices=idx)

    def output_qubit(self, v):
        """The qubit that node v measures as its output bit (first port)."""
        return self.node_qubits(v)[0]

    def sample_outputs(self, rounds, params, repetitions, seed=None):
        """Measure every node's output qubit; return array (repetitions, nodes)."""
        c = self.circuit(rounds, params)
        c.append(cirq.measure(*[self.output_qubit(v) for v in self.nodes], key="out"))
        res = cirq.Simulator(seed=seed).run(c, repetitions=repetitions)
        return res.measurements["out"], self.nodes


# ---------------------------------------------------------------- Bell tools
PAULIS = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]])]


def max_chsh(rho):
    """Maximal CHSH value of a 2-qubit state (Horodecki criterion).
    T_ij = Tr(rho sigma_i x sigma_j). CHSH_max = 2 sqrt(u1 + u2), where u1, u2
    are the two largest eigenvalues of T^T T. Classical (local) bound: 2."""
    T = np.array([[np.real(np.trace(rho @ np.kron(a, b))) for b in PAULIS] for a in PAULIS])
    u = np.sort(np.linalg.eigvalsh(T.T @ T))[::-1]
    return 2 * np.sqrt(u[0] + u[1])
