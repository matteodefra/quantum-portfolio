"""Rydberg-blockade model of neutral atoms, simulated with QuTiP.

Physics (simple textbook model)
-------------------------------
Each atom has 3 levels: |0>, |1> (qubit) and |r> (Rydberg state).
A laser on atom i couples |1> <-> |r> with Rabi frequency Omega:
      H_drive(i) = Omega/2 (|r><1|_i + |1><r|_i)
Two atoms in |r> at the same time get an energy shift V (van der Waals):
      H_int = V * sum_{i<j} n_r^i n_r^j,   n_r = |r><r|
If V >> Omega, double excitation is blocked (Rydberg blockade).

Noise (Lindblad operators)
  * decay of |r> back to |1> with rate gamma_r  (finite Rydberg lifetime),
  * dephasing of |r> with rate gamma_phi        (laser phase noise etc.).

CZ gate: the Jaksch et al. (PRL 85, 2208 (2000)) protocol
      pi pulse on control, 2 pi pulse on target, pi pulse on control.
With perfect blockade it gives diag(1, -1, -1, -1) = (Z x Z) CZ.
So a graph G prepared with these gates gives  prod_i Z_i^deg(i) |G>.
The Z corrections are free (a change of software frame), see z_frame().

Units: time in microseconds, frequencies in rad / microsecond.
"""
import networkx as nx
import numpy as np
import qutip as qt

LEVELS = 3
G0, G1, R = 0, 1, 2          # level indices


class RydbergArray:
    def __init__(self, n, omega=2 * np.pi * 1.0, V=2 * np.pi * 50.0,
                 gamma_r=0.0, gamma_phi=0.0):
        self.n = n
        self.omega = omega
        self.V = V
        # Single-atom operators |a><b| embedded on atom i.
        self._ops = {}
        self.H_int = 0 * self.op(0, R, R)
        for i in range(n):
            for j in range(i + 1, n):
                self.H_int = self.H_int + V * self.op(i, R, R) * self.op(j, R, R)
        self.c_ops = []
        for i in range(n):
            if gamma_r > 0:
                self.c_ops.append(np.sqrt(gamma_r) * self.op(i, G1, R))    # |r> -> |1>
            if gamma_phi > 0:
                self.c_ops.append(np.sqrt(gamma_phi) * self.op(i, R, R))   # dephasing

    def op(self, i, a, b):
        """|a><b| acting on atom i, identity on the others (cached)."""
        key = (i, a, b)
        if key not in self._ops:
            single = qt.basis(LEVELS, a) * qt.basis(LEVELS, b).dag()
            parts = [qt.qeye(LEVELS)] * self.n
            parts[i] = single
            self._ops[key] = qt.tensor(parts)
        return self._ops[key]

    # ------------------------------------------------------------ dynamics
    def pulse(self, rho, i, area):
        """Resonant pulse on atom i with pulse area 'area' (pi, 2 pi, ...)."""
        H = 0.5 * self.omega * (self.op(i, R, G1) + self.op(i, G1, R)) + self.H_int
        t = area / self.omega
        res = qt.mesolve(H, rho, [0.0, t], c_ops=self.c_ops,
                         options={"nsteps": 100000, "atol": 1e-10, "rtol": 1e-8})
        return res.states[-1]

    def cz(self, rho, c, t):
        """Jaksch CZ: pi (control), 2 pi (target), pi (control)."""
        rho = self.pulse(rho, c, np.pi)
        rho = self.pulse(rho, t, 2 * np.pi)
        return self.pulse(rho, c, np.pi)

    def prepare_graph(self, G):
        """Start from |+>^n (ideal single-qubit gates) and apply one CZ per edge."""
        rho = qt.ket2dm(plus_state(self.n))
        for c, t in G.edges:
            rho = self.cz(rho, c, t)
        return rho


# ---------------------------------------------------------------- ideal states
def embed_qubit_vector(vec, n):
    """Put a 2^n qubit vector (big-endian) into the 3^n atom space."""
    out = np.zeros(LEVELS ** n, dtype=complex)
    for x in range(2 ** n):
        bits = [(x >> (n - 1 - k)) & 1 for k in range(n)]
        out[int(np.ravel_multi_index(bits, [LEVELS] * n))] = vec[x]
    return qt.Qobj(out, dims=[[LEVELS] * n, [1] * n])


def plus_state(n):
    return embed_qubit_vector(np.ones(2 ** n) / np.sqrt(2 ** n), n)


def graph_state(G, n):
    """Ideal |G> in the atom space: amplitude (-1)^(number of edges with both ends 1)."""
    vec = np.zeros(2 ** n)
    for x in range(2 ** n):
        bits = [(x >> (n - 1 - k)) & 1 for k in range(n)]
        vec[x] = (-1) ** sum(bits[u] & bits[v] for u, v in G.edges)
    return embed_qubit_vector(vec / np.sqrt(2 ** n), n)


def local_unitary(n, gates):
    """Tensor product of 2x2 gates (dict atom -> matrix) embedded in 3 levels
    (the Rydberg level is left unchanged)."""
    parts = []
    for i in range(n):
        U3 = np.eye(LEVELS, dtype=complex)
        if i in gates:
            U3[:2, :2] = gates[i]
        parts.append(qt.Qobj(U3))
    return qt.tensor(parts)


Z = np.diag([1, -1]).astype(complex)
RX_HALF_PI = np.array([[1, -1j], [-1j, 1]]) / np.sqrt(2)   # exp(-i pi/4 X)
SDG = np.diag([1, -1j])


def z_frame(G, n):
    """Z^deg(i) on every atom: maps the Jaksch-gate state to |G>."""
    return local_unitary(n, {i: Z for i in G.nodes if G.degree(i) % 2 == 1})


def lc_unitary(G, v, n):
    """Local Cliffords with  U |G> = |G * v>  (convention checked in project 03)."""
    gates = {v: RX_HALF_PI}
    for u in G.neighbors(v):
        gates[u] = SDG
    return local_unitary(n, gates)


def fidelity(rho, psi):
    """<psi| rho |psi> for a pure target psi."""
    return float(np.real(qt.expect(rho, psi)))
