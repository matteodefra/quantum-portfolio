"""Generalised flow (gflow) for XY-plane measurements.

Reference: Mhalla & Perdrix, "Finding optimal flows efficiently" (ICALP 2008)
and Browne, Kashefi, Mhalla, Perdrix, "Generalized flow and determinism in
measurement-based quantum computation" (NJP 2007, quant-ph/0702212).

Definition (all measured vertices in the XY plane). A gflow is a map g from
measured vertices to subsets of non-input vertices, plus a strict partial
order '<' (here given by integer layers), such that for every measured u:
  (G1) every v in g(u) is measured after u   (u < v),
  (G2) every w in Odd(g(u)), w != u, is measured after u,
  (G3) u is not in g(u) and u is in Odd(g(u)).

Layer convention (as in Mhalla-Perdrix): outputs have layer 0, and a
vertex with a larger layer is measured EARLIER. So "u < v" means
layer[u] > layer[v].
"""
import numpy as np

from .gf2 import gf2_solve
from .open_graph import odd_neighbourhood


def find_gflow(og):
    """Find a maximally delayed gflow, or return None if no gflow exists.

    The algorithm works backwards from the outputs. In each step it finds all
    unsolved vertices u for which there is a set K of already-solved,
    non-input vertices with Odd(K) intersected with the unsolved set = {u}.
    Each step is one linear system over GF(2) per candidate u.

    Returns
    -------
    (g, layer) where g: dict vertex -> set, layer: dict vertex -> int,
    or None.
    """
    G = og.graph
    solved = set(og.outputs)                  # "Out" in the paper
    layer = {v: 0 for v in og.outputs}
    g = {}
    k = 1
    while True:
        unsolved = [u for u in G.nodes if u not in solved]
        if not unsolved:
            return g, layer
        # Columns = candidate correction vertices: solved and not inputs.
        cols = [v for v in sorted(solved) if v not in og.inputs]
        # A[i, j] = 1 if unsolved[i] is a neighbour of cols[j].
        # Then (A x)[i] = parity of neighbours of unsolved[i] in K,
        # i.e. whether unsolved[i] is in Odd(K).
        A = np.array([[1 if G.has_edge(u, v) else 0 for v in cols] for u in unsolved],
                     dtype=np.uint8).reshape(len(unsolved), len(cols))
        new = {}
        for i, u in enumerate(unsolved):
            target = np.zeros(len(unsolved), dtype=np.uint8)
            target[i] = 1                      # we want Odd(K) ∩ unsolved = {u}
            x = gf2_solve(A, target)
            if x is not None:
                new[u] = {cols[j] for j in range(len(cols)) if x[j]}
        if not new:
            return None                        # stuck: no gflow exists
        for u, K in new.items():
            g[u] = K
            layer[u] = k
            solved.add(u)
        k += 1


def verify_gflow(og, g, layer):
    """Check conditions (G1)-(G3). Return True if (g, layer) is a valid gflow."""
    G = og.graph
    before = lambda a, b: layer[a] > layer[b]     # a is measured before b
    for u in og.measured:
        K = g[u]
        if any(v in og.inputs for v in K):
            return False                          # g(u) must avoid inputs
        if u in K:
            return False                          # (G3) first half
        if not all(before(u, v) for v in K):
            return False                          # (G1)
        odd = odd_neighbourhood(G, K)
        if u not in odd:
            return False                          # (G3) second half
        if not all(before(u, w) for w in odd if w != u):
            return False                          # (G2)
    return True


def measurement_order(og, layer):
    """Return the measured vertices in a valid measurement order
    (largest layer first; ties broken by label)."""
    return sorted(og.measured, key=lambda v: (-layer[v], v))
