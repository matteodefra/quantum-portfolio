"""A small DIFFERENTIABLE state-vector simulator for the gate specs of
network.py, written with autograd (autograd.numpy).

Why: Cirq simulates the protocol well, but it gives no gradients. To optimise
100+ parameters we need exact gradients. We run the SAME gate specs here; the
test suite checks that the result equals Cirq's result.

Gate matrices follow Cirq conventions:
  ry(t) = exp(-i t Y / 2),  rz(t) = exp(-i t Z / 2),
  SWAP**e has eigenvalue 1 on the symmetric subspace and exp(i pi e) on the
  singlet (|01> - |10>)/sqrt2.
"""
import autograd.numpy as anp
from autograd import value_and_grad

from .network import PAULIS


def _apply_1q(psi, U, q):
    psi = anp.tensordot(U, psi, axes=([1], [q]))      # new axis 0 = qubit q
    return anp.moveaxis(psi, 0, q)


def _apply_2q(psi, U4, a, b):
    U = anp.reshape(U4, (2, 2, 2, 2))
    psi = anp.tensordot(U, psi, axes=([2, 3], [a, b]))
    return anp.moveaxis(psi, [0, 1], [a, b])


def _ry(t):
    c, s = anp.cos(t / 2), anp.sin(t / 2)
    return anp.stack([anp.stack([c, -s]), anp.stack([s, c])]) + 0j


def _rz(t):
    z = anp.zeros_like(t)
    e = anp.exp(-0.5j * t)
    return anp.stack([anp.stack([e, z + 0j]), anp.stack([z + 0j, anp.conj(e)])])


def _swap_pow(t):
    """SWAP**(t/pi): eigenvalue exp(i t) on the singlet."""
    g = anp.exp(1j * t)
    z, o = anp.zeros_like(t) + 0j, anp.ones_like(t) + 0j
    p, m = (1 + g) / 2, (1 - g) / 2
    return anp.stack([anp.stack([o, z, z, z]), anp.stack([z, p, m, z]),
                      anp.stack([z, m, p, z]), anp.stack([z, z, z, o])])


_CZ = anp.diag(anp.array([1, 1, 1, -1], dtype=complex))
_SWAP = anp.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)


def simulate(specs, index, n_qubits, x):
    """Run the specs on |0...0>. Returns the state tensor (2,)*n_qubits.
    Axis k of the tensor = qubit with index k (Cirq's big-endian order)."""
    psi = anp.zeros(2 ** n_qubits, dtype=complex)
    psi = anp.reshape(anp.concatenate([anp.ones(1, dtype=complex), psi[1:]]), (2,) * n_qubits)
    for kind, qs, i in specs:
        ax = [index[q] for q in qs]
        if kind == "ry":
            psi = _apply_1q(psi, _ry(x[i]), ax[0])
        elif kind == "rz":
            psi = _apply_1q(psi, _rz(x[i]), ax[0])
        elif kind == "cz":
            psi = _apply_2q(psi, _CZ, *ax)
        elif kind == "swap_pow":
            psi = _apply_2q(psi, _swap_pow(x[i]), *ax)
        elif kind == "swap":
            psi = _apply_2q(psi, _SWAP, *ax)
    return psi


def reduced_2q(psi, a, b):
    """Reduced density matrix of axes a, b."""
    n = psi.ndim
    rest = [k for k in range(n) if k not in (a, b)]
    M = anp.reshape(anp.transpose(psi, [a, b] + rest), (4, -1))
    return anp.dot(M, anp.conj(M.T))


def correlation_matrix(rho):
    """T_ij = Tr(rho sigma_i x sigma_j), i, j in {x, y, z}."""
    return anp.stack([anp.stack([anp.real(anp.trace(anp.dot(rho, anp.kron(A, B)))) for B in PAULIS])
                      for A in PAULIS])


def chsh_value(rho):
    """Differentiable Horodecki CHSH value (see network.max_chsh)."""
    T = correlation_matrix(rho)
    u = anp.linalg.eigh(anp.dot(T.T, T))[0]           # ascending order
    return 2 * anp.sqrt(u[-1] + u[-2] + 1e-12)


def chsh_objective(net, rounds, qa, qb, surrogate=True):
    """Return f(x) -> (value, gradient) for the optimiser (to MINIMISE).

    surrogate=True uses -||T||_F^2 instead of -CHSH. Reason: CHSH = 2 is a
    large plateau (every classically correlated state reaches it), so the
    gradient gives no signal there. ||T||_F^2 <= 1 for all separable states
    and = 3 only for a Bell state, so it rewards entanglement smoothly.
    """
    specs = net.protocol_specs(rounds)
    n = len(net.qubits)
    a, b = net.index[qa], net.index[qb]

    def loss(x):
        rho = reduced_2q(simulate(specs, net.index, n, x), a, b)
        if surrogate:
            T = correlation_matrix(rho)
            return -anp.sum(T * T)
        return -chsh_value(rho)

    return value_and_grad(loss)
