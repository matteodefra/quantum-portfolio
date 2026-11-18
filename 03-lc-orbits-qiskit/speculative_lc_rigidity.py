"""SPECULATIVE RESEARCH: are expander graph states 'LC-rigid'?

Question
--------
Local complementation can make some graph states much sparser (K_n -> star)
without changing the entanglement. For MBQC and for hardware, the number of
edges = number of CZ gates is a real cost. We ask:

    For graphs with good expansion (random regular graphs, the cube),
    how much can LC reduce the number of edges or the maximum degree,
    compared with cycles, grids and trees?

Hypothesis: expander graph states are close to LC-rigid: the minimum number
of edges in the orbit stays close to the original. If true, expansion is a
property of the ENTANGLEMENT (an LC invariant), not only of the drawing.
A related LC invariant is the cut-rank function; expanders have large cut-rank
for balanced cuts. We print the minimum balanced cut-rank too.

Method: full BFS over the labelled LC orbit (small n only), then compare
  edges(G), min edges in orbit, max degree(G), min max-degree in orbit,
  and the minimum cut-rank over balanced bipartitions (LC invariant).

Run:  python speculative_lc_rigidity.py --quick    (n = 6, seconds)
      python speculative_lc_rigidity.py            (n = 8, a few minutes)
"""
import argparse
import itertools
import json

import networkx as nx
import numpy as np

from lcorbits.graphs import from_networkx, orbit_stats, to_matrix


def gf2_rank(M):
    M = M.copy() % 2
    r = 0
    rows, cols = M.shape
    for c in range(cols):
        nz = np.nonzero(M[r:, c])[0]
        if len(nz) == 0:
            continue
        p = r + nz[0]
        M[[r, p]] = M[[p, r]]
        for i in np.nonzero(M[:, c])[0]:
            if i != r:
                M[i] ^= M[r]
        r += 1
        if r == rows:
            break
    return r


def min_balanced_cut_rank(adj):
    """min over |A| = n/2 of rank_GF2(Gamma[A, complement]).
    This equals the entanglement entropy (in bits) of the cut, so it is an
    LC invariant."""
    A = to_matrix(adj)
    n = len(adj)
    best = n
    for S in itertools.combinations(range(n), n // 2):
        if 0 not in S:
            continue                       # each cut once
        T = [v for v in range(n) if v not in S]
        best = min(best, gf2_rank(A[np.ix_(list(S), T)]))
    return best


def families(n, rng):
    """Graph families with n vertices (n even)."""
    out = {
        f"cycle C{n}": nx.cycle_graph(n),
        f"grid 2x{n // 2}": nx.convert_node_labels_to_integers(nx.grid_2d_graph(2, n // 2)),
        f"random tree": nx.random_labeled_tree(n, seed=int(rng.integers(1 << 30))),
    }
    if n == 8:
        out["cube Q3 (3-regular expander)"] = nx.convert_node_labels_to_integers(nx.hypercube_graph(3))
    for i in range(3):
        out[f"random 3-regular #{i}"] = nx.random_regular_graph(3, n, seed=int(rng.integers(1 << 30)))
    if n >= 8:
        for i in range(2):
            out[f"random 4-regular #{i}"] = nx.random_regular_graph(4, n, seed=int(rng.integers(1 << 30)))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    n = 6 if args.quick else 8
    rng = np.random.default_rng(5)

    rows = []
    print(f"{'graph':30s} {'orbit':>8s} {'E':>4s} {'minE':>5s} {'E ratio':>8s} "
          f"{'maxdeg':>7s} {'min':>4s} {'cut-rank':>9s}")
    for name, G in families(n, rng).items():
        adj = from_networkx(G)
        s = orbit_stats(adj, max_size=400_000)
        cr = min_balanced_cut_rank(adj)
        ratio = s["min_edges"] / s["edges"]
        flag = " (truncated)" if s["truncated"] else ""
        print(f"{name:30s} {s['orbit_size']:8d} {s['edges']:4d} {s['min_edges']:5d} {ratio:8.2f} "
              f"{s['max_degree']:7d} {s['min_max_degree']:4d} {cr:9d}{flag}")
        rows.append({"name": name, "edges": s["edges"], "min_edges": s["min_edges"],
                     "edge_ratio": ratio, "max_degree": s["max_degree"],
                     "min_max_degree": s["min_max_degree"], "orbit_size": s["orbit_size"],
                     "min_balanced_cut_rank": cr, "truncated": s["truncated"]})
    with open(f"results/lc_rigidity_n{n}.json", "w") as f:
        json.dump(rows, f, indent=1)
    print(f"\nSaved results/lc_rigidity_n{n}.json")
    print("Look for: high 'E ratio' together with high cut-rank (rigid AND highly entangled).")
    print("Next step: scale up with a canonical-form orbit search (orbits grow fast).")


if __name__ == "__main__":
    main()
