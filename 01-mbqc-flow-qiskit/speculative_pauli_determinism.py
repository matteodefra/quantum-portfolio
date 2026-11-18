"""SPECULATIVE RESEARCH: Pauli measurements, Pauli flow and determinism.

Questions
---------
Q1. For small open graphs WITHOUT an XY-gflow, how many vertices can keep a
    GENERIC XY angle if the other vertices are measured in Pauli bases, and
    a Pauli flow still exists?  ("max_generic" below.)
Q2. For ALL-Pauli labellings, compare two notions:
      (a) a Pauli flow exists (combinatorial certificate),
      (b) the fixed-basis pattern is deterministic and keeps the input
          (numerical test with branch_maps).
    Theory says (a) => (b). Cases with (b) but not (a) are 'determinism that
    Pauli flow does not see' for FIXED bases. They are candidates for new
    flow notions (this is where 'shadow'-type ideas may enter).

This is an empirical search on random graphs with |I| = |O| = 1. It is not a
proof. Use the output to choose small examples to study by hand.

Run:  python speculative_pauli_determinism.py --quick   (n <= 6, ~1 min)
      python speculative_pauli_determinism.py           (n <= 7, longer)
"""
import argparse
import itertools
import json
from collections import Counter

import networkx as nx
import numpy as np

from mbqc.flow import find_gflow
from mbqc.open_graph import OpenGraph
from mbqc.pattern import PAULI_BASES, branch_maps, is_deterministic, is_isometry
from mbqc.pauli_flow import find_pauli_flow


def random_open_graph(n, rng):
    """Random connected graph on n vertices, input 0, output n-1."""
    while True:
        G = nx.gnp_random_graph(n, rng.uniform(0.3, 0.7), seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G):
            return OpenGraph(G, inputs=[0], outputs=[n - 1])


def numerically_deterministic(og, labels):
    """Test (b) for an all-Pauli labelling."""
    bases = {u: PAULI_BASES[l] for u, l in labels.items()}
    maps = branch_maps(og, bases)
    return is_isometry(maps[0]) and is_deterministic(maps)


def analyse(og):
    """Return a dict of results for one open graph."""
    res = {"edges": sorted(og.graph.edges), "gflow": find_gflow(og) is not None}
    # Q1: maximum number of generic (XY) vertices with a Pauli flow.
    max_generic = -1
    for labels in itertools.product(("XY", "X", "Y", "Z"), repeat=len(og.measured)):
        n_xy = labels.count("XY")
        if n_xy <= max_generic:
            continue                                   # cannot improve
        if find_pauli_flow(og, dict(zip(og.measured, labels))) is not None:
            max_generic = n_xy
    res["max_generic"] = max_generic
    # Q2: all-Pauli labellings, flow vs numerical determinism.
    table = Counter()
    beyond = []
    for labels in itertools.product("XYZ", repeat=len(og.measured)):
        lam = dict(zip(og.measured, labels))
        a = find_pauli_flow(og, lam) is not None
        b = numerically_deterministic(og, lam)
        table[(a, b)] += 1
        if b and not a:
            beyond.append("".join(labels))
    res["flow_vs_det"] = {f"flow={a},det={b}": c for (a, b), c in table.items()}
    res["det_without_pauli_flow"] = beyond
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    sizes = range(4, 7) if args.quick else range(4, 8)
    per_size = 10 if args.quick else 25
    rng = np.random.default_rng(2026)

    results, seen = [], set()
    for n in sizes:
        hist = Counter()
        n_beyond = 0
        for _ in range(per_size):
            og = random_open_graph(n, rng)
            key = tuple(sorted(og.graph.edges))
            if key in seen:
                continue
            seen.add(key)
            r = analyse(og)
            r["n"] = n
            results.append(r)
            # Theory check: Pauli flow must imply determinism.
            if any(k.startswith("flow=True,det=False") for k in r["flow_vs_det"]):
                print("WARNING: flow without determinism ->", r["edges"])
            hist[r["max_generic"]] += 1
            n_beyond += bool(r["det_without_pauli_flow"])
        print(f"n={n}: graphs={sum(hist.values())}, "
              f"max_generic histogram (out of {n - 1} measured) = {dict(sorted(hist.items()))}, "
              f"graphs with determinism beyond Pauli flow = {n_beyond}")

    print("\nExamples with fixed-basis determinism but NO Pauli flow:")
    shown = 0
    for r in sorted(results, key=lambda r: (r["n"], len(r["edges"]))):
        if r["det_without_pauli_flow"] and shown < 4:
            print(f"  n={r['n']} edges={r['edges']} labellings={r['det_without_pauli_flow'][:6]}")
            shown += 1
    with open("results/pauli_determinism_search.json", "w") as f:
        json.dump(results, f, indent=1)
    print("\nFull results: results/pauli_determinism_search.json")


if __name__ == "__main__":
    main()
