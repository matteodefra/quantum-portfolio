"""SPECULATIVE RESEARCH: use LC orbits to make graph-state preparation cheaper
on Rydberg hardware.

Idea
----
Local Clifford (LC) gates are cheap and accurate on neutral atoms (single-atom
gates, or even a software frame change). CZ gates are slow and noisy. So, to
prepare a target graph state |G>, we can:
  1. find the graph H with the FEWEST edges in the LC orbit of G (project 03),
  2. prepare |H> with |E(H)| CZ gates,
  3. apply the local Cliffords that map |H> to |G>.

Part A (simulation): target = complete graph K_n (GHZ class).
  direct:  n(n-1)/2 CZ gates
  via LC:  star S_n (n-1 CZ gates), then local complementation at the centre.

Part B (extrapolation, speculative): use the 2-atom CZ fidelity F_cz to predict
F(G) ~ F_cz^|E| and compare graph families at sizes we cannot simulate,
including expanders. Part A checks how good this simple model is.
The open question: for which families (for example expanders, see the
'LC-rigidity' experiment in project 03) does the LC trick save nothing?

Run:  python speculative_lc_cheaper_preparation.py --quick   (n = 4, ~1 min)
      python speculative_lc_cheaper_preparation.py           (n = 4 and 5, slower)
"""
import argparse
import json

import networkx as nx
import numpy as np

from rydberg.model import RydbergArray, fidelity, graph_state, lc_unitary, z_frame

OMEGA = 2 * np.pi * 1.0
NOISE = dict(V=50 * OMEGA, gamma_r=0.01, gamma_phi=0.01)


def prepared_graph_state(G, n):
    """Noisy preparation of |G> (Jaksch CZ gates + ideal Z frame correction)."""
    arr = RydbergArray(n, omega=OMEGA, **NOISE)
    rho = arr.prepare_graph(G)
    U = z_frame(G, n)
    return U * rho * U.dag()


def part_a(n):
    """Direct K_n versus star + LC. Returns a result dict."""
    star, comp = nx.star_graph(n - 1), nx.complete_graph(n)
    # Direct: one CZ per edge of K_n.
    f_direct = fidelity(prepared_graph_state(comp, n), graph_state(comp, n))
    # Via LC: prepare the star, then local complementation at the centre 0.
    rho = prepared_graph_state(star, n)
    U = lc_unitary(star, 0, n)                     # ideal local Cliffords
    f_lc = fidelity(U * rho * U.dag(), graph_state(comp, n))
    return {"n": n, "cz_direct": comp.number_of_edges(), "cz_lc": star.number_of_edges(),
            "fidelity_direct": f_direct, "fidelity_lc": f_lc}


def cz_fidelity():
    """Fidelity of one CZ on |++> with the same noise (2-atom simulation)."""
    G = nx.Graph([(0, 1)])
    return fidelity(prepared_graph_state(G, 2), graph_state(G, 2))


def part_b(f_cz):
    """Predicted fidelity F_cz^|E| for larger graphs (no simulation)."""
    rng = np.random.default_rng(0)
    rows = []
    for n in (20, 50, 100):
        fams = {
            "star (GHZ, min-edge form)": nx.star_graph(n - 1),
            "complete K_n (GHZ, direct)": nx.complete_graph(n),
            "cycle": nx.cycle_graph(n),
            "random 3-regular (expander)": nx.random_regular_graph(3, n, seed=int(rng.integers(1 << 30))),
            "random 6-regular (expander)": nx.random_regular_graph(6, n, seed=int(rng.integers(1 << 30))),
        }
        for name, G in fams.items():
            E = G.number_of_edges()
            rows.append({"n": n, "family": name, "edges": E, "predicted_fidelity": f_cz ** E})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    sizes = [4] if args.quick else [4, 5]

    print("Part A: target |K_n>, direct preparation vs star + LC")
    f_cz = cz_fidelity()
    a_rows = []
    for n in sizes:
        r = part_a(n)
        r["model_direct"] = f_cz ** r["cz_direct"]
        r["model_lc"] = f_cz ** r["cz_lc"]
        a_rows.append(r)
        print(f"  n={n}: direct {r['cz_direct']} CZ -> F = {r['fidelity_direct']:.4f} "
              f"(model {r['model_direct']:.4f});  star+LC {r['cz_lc']} CZ -> "
              f"F = {r['fidelity_lc']:.4f} (model {r['model_lc']:.4f})")
    print("  The model F_cz^|E| ignores idle errors and leakage; compare it with the simulation.")

    print(f"\nPart B: extrapolation with F_cz = {f_cz:.5f} (one CZ, same noise)")
    b_rows = part_b(f_cz)
    for r in b_rows:
        print(f"  n={r['n']:3d}  {r['family']:28s} edges={r['edges']:5d}  "
              f"predicted F = {r['predicted_fidelity']:.3e}")
    print("\nReading: for the GHZ class, LC turns n(n-1)/2 CZ into n-1 CZ. If expander")
    print("graph states are LC-rigid (project 03), no such saving exists for them, and")
    print("their cost grows with the number of edges: a real hardware trade-off.")

    with open("results/lc_cheaper_preparation.json", "w") as f:
        json.dump({"cz_fidelity": f_cz, "part_a": a_rows, "part_b": b_rows}, f, indent=1)
    print("Saved results/lc_cheaper_preparation.json")


if __name__ == "__main__":
    main()
