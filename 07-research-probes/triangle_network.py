"""
SPECULATIVE PROBE: one-round LOCAL with sources on edges: triangle network, quantum vs classical

Setup (Renou et al. 2019 "RGB4"-type): three nodes A, B, C; each edge carries an
independent source. Quantum: each edge emits |Phi+>. Each node holds 2 qubits and
measures in the entangled basis
    { |01>, |10>, u|00> + v|11>, v|00> - u|11> },   v = sqrt(1 - u^2).
Output: P(a, b, c), a, b, c in {0,1,2,3}.

Classical (trilocal) model: independent sources alpha (AB), beta (BC), gamma (CA)
with k values each, and response functions P(a|gamma,alpha), P(b|alpha,beta),
P(c|beta,gamma). We minimize KL(P_quantum || P_classical) with random restarts
(autograd + L-BFGS) and report the total-variation distance of the best fit.

Technical overview
  The search gives an UPPER bound on the classical distance only (it can miss the
  optimum). A gap that stays > 0 when k grows is evidence, not proof, of
  non-classicality. For a proof, use the `inflation` package (LP / SDP relaxations).
  Sanity check: u = 1 gives a product-basis measurement -> classical -> gap ~ 0.

Requires: pennylane (and its autograd dependency), scipy, numpy
Run:      python triangle_network.py --quick
          python triangle_network.py --k 4 --restarts 8   (then try --k 6, --k 8)
"""
import argparse
import json
import os
import numpy as onp
import pennylane as qml
import autograd.numpy as anp
from autograd import grad
from scipy.optimize import minimize

# wires: edge AB = (0,1), edge BC = (2,3), edge CA = (4,5)
NODE_WIRES = {"A": [5, 0], "B": [1, 2], "C": [3, 4]}   # (from CA, from AB), ...
dev = qml.device("default.qubit", wires=6)


def basis_change(u):
    v = onp.sqrt(1 - u**2)
    rows = onp.array([[0, 1, 0, 0],        # |01>
                      [0, 0, 1, 0],        # |10>
                      [u, 0, 0, v],        # u|00> + v|11>
                      [v, 0, 0, -u]],      # v|00> - u|11>
                     dtype=complex)
    return rows    # unitary mapping basis vector i -> |i>


def quantum_distribution(u):
    W = basis_change(u)

    @qml.qnode(dev)
    def circuit():
        for a, b in [(0, 1), (2, 3), (4, 5)]:
            qml.Hadamard(a)
            qml.CNOT([a, b])
        for w in NODE_WIRES.values():
            qml.QubitUnitary(W, wires=w)
        return qml.probs(wires=NODE_WIRES["A"] + NODE_WIRES["B"] + NODE_WIRES["C"])

    return onp.real(circuit()).reshape(4, 4, 4)


# ------------------------------------------------------------ classical model
def softmax(x, axis):
    e = anp.exp(x - anp.max(x, axis=axis, keepdims=True))
    return e / anp.sum(e, axis=axis, keepdims=True)


def unpack(theta, k, o=4):
    i = 0
    src = []
    for _ in range(3):
        src.append(softmax(theta[i:i + k], 0)); i += k
    resp = []
    for _ in range(3):
        resp.append(softmax(anp.reshape(theta[i:i + k * k * o], (k, k, o)), 2)); i += k * k * o
    return src, resp


def classical_distribution(theta, k):
    (pa, pb, pc), (RA, RB, RC) = unpack(theta, k)
    # RA[gamma, alpha, a], RB[alpha, beta, b], RC[beta, gamma, c]
    return anp.einsum("x,y,z,zxa,xyb,yzc->abc", pa, pb, pc, RA, RB, RC)


def tv(P, Q):
    return 0.5 * onp.abs(P - Q).sum()


def kl(P, Q):
    return anp.sum(P * (anp.log(P + 1e-12) - anp.log(Q + 1e-12)))


def best_classical_fit(P, k, restarts, rng):
    n_par = 3 * k + 3 * k * k * 4
    loss = lambda th: kl(P, classical_distribution(th, k))
    g = grad(loss)
    best = onp.inf
    for _ in range(restarts):
        th0 = rng.normal(scale=1.0, size=n_par)
        res = minimize(loss, th0, jac=g, method="L-BFGS-B", options={"maxiter": 3000})
        best = min(best, tv(P, classical_distribution(res.x, k)))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4, help="classical source cardinality")
    ap.add_argument("--restarts", type=int, default=6)
    ap.add_argument("--u2", type=float, nargs="+", default=[1.0, 0.95, 0.9, 0.85, 0.8, 0.6],
                    help="values of u^2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.restarts, a.u2 = 3, [1.0, 0.9, 0.8]
    os.makedirs("results", exist_ok=True)
    table = {}
    rng = onp.random.default_rng(a.seed)

    print(f"k = {a.k}, restarts = {a.restarts}")
    print(f"{'u^2':>6} {'best classical TV':>18}")
    for u2 in a.u2:
        u = onp.sqrt(u2)
        P = quantum_distribution(u)
        assert abs(P.sum() - 1) < 1e-9
        d = best_classical_fit(P, a.k, a.restarts, rng)
        print(f"{u2:6.3f} {d:18.4f}")
        table[str(u2)] = float(d)
    with open("results/triangle_network.json", "w") as f:
        json.dump({"k": a.k, "restarts": a.restarts, "best_classical_tv": table}, f, indent=2)
    print("Saved results/triangle_network.json")
    print("Expected: ~0 at u^2 = 1 (classical). Renou et al. prove non-classicality for"
          "\nu^2 in roughly (0.785, 1); a heuristic search may still find small gaps there.")


if __name__ == "__main__":
    main()
