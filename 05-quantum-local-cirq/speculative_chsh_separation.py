"""SPECULATIVE RESEARCH: a quantum vs classical LOCAL separation for a
sampling task with inputs (CHSH on a path), found by optimisation.

Task
----
Path of d edges, endpoints a (node 0) and b (node d). Each endpoint gets a
private input bit x_a, x_b and must output a bit. The inputs are used only in
the final local step (measurement basis), so information about x_a can travel
at most r hops: if d > r, b never learns x_a, and vice versa.
Score: the CHSH value of the output correlations.

Classical r-round LOCAL algorithms
  If d > r, the outputs are a = f(x_a, lambda), b = g(x_b, lambda) where
  lambda is the shared randomness of the two r-balls. This is a local hidden
  variable model, so CHSH <= 2.
Quantum r-round LOCAL algorithms
  If d <= 2r, the light cones of a and b overlap. A middle node can create a
  Bell pair and send one half to each endpoint in r rounds: CHSH = 2 sqrt2.
  If d > 2r, the light cones are disjoint: the endpoint state is a product
  state and CHSH <= 2.
So the window r < d <= 2r should show a separation. (This is the idea behind
'non-signalling but non-local' distributions in the LOCAL model, see e.g.
Gavoille, Kosowski, Markiewicz, DISC 2009.)

What the script does
--------------------
For each (d, r), it optimises all local unitaries of the r-round protocol to
maximise the Horodecki CHSH value of the endpoints' reduced state (this is
the best CHSH over all final measurement choices). It does NOT know the
answer: it must discover the 'make a Bell pair, store it in memory, forward
the halves' strategy by itself. Gradients come from qlocal/fast_sim.py
(autograd); the best protocol is then re-checked with the Cirq simulator.

Research extension (open): replace CHSH by a task on a whole network (for
example a constraint on every edge of a cycle) and search for a separation
where classical bounds are not known in closed form.

Run:  python speculative_chsh_separation.py --quick   (small cases, ~1 min)
      python speculative_chsh_separation.py           (d up to 4, longer)
"""
import argparse
import json

import networkx as nx
import numpy as np
from scipy.optimize import minimize

from qlocal.fast_sim import chsh_objective
from qlocal.network import QuantumLocalNetwork, max_chsh


def best_chsh(d, r, restarts, rng, maxiter):
    """Maximise the endpoints' CHSH value over all r-round protocols.
    Returns (best value re-checked with Cirq, number of parameters)."""
    net = QuantumLocalNetwork(nx.path_graph(d + 1), memory=1)
    qa, qb = net.output_qubit(0), net.output_qubit(d)
    f = chsh_objective(net, r, qa, qb)              # value and exact gradient
    dim = net.num_params(r)
    best_val = 0.0
    for _ in range(restarts):
        x0 = rng.uniform(0, 2 * np.pi, dim)
        res = minimize(lambda x: tuple(map(np.real, f(x))), x0, jac=True,
                       method="L-BFGS-B", options={"maxiter": maxiter})
        # Independent check of the found protocol with the Cirq simulator.
        rho = net.reduced_state(net.final_state(r, res.x), [qa, qb])
        best_val = max(best_val, max_chsh(rho))
        if best_val > 2 * np.sqrt(2) - 1e-4:
            break                                   # Tsirelson bound reached
    return best_val, dim


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    cases = [(2, 0), (2, 1), (3, 1), (3, 2)] if args.quick else \
            [(2, 0), (2, 1), (3, 1), (3, 2), (4, 1), (4, 2)]
    restarts, maxiter = (4, 300) if args.quick else (10, 1000)
    rng = np.random.default_rng(1)

    rows = []
    print(f"{'d':>2s} {'r':>2s} {'window r<d<=2r':>15s} {'params':>7s} {'best quantum CHSH':>18s}  classical bound")
    for d, r in cases:
        val, dim = best_chsh(d, r, restarts, rng, maxiter)
        window = r < d <= 2 * r
        rows.append({"d": d, "r": r, "window": window, "params": dim, "quantum_chsh": val})
        print(f"{d:2d} {r:2d} {str(window):>15s} {dim:7d} {val:18.4f}  2 (if d > r)")
    with open("results/chsh_separation.json", "w") as f:
        json.dump(rows, f, indent=1)
    print("\nTsirelson bound 2*sqrt(2) = 2.8284. Values > 2 inside the window are a")
    print("quantum advantage that no classical r-round algorithm can reproduce.")
    print("Saved results/chsh_separation.json")


if __name__ == "__main__":
    main()
