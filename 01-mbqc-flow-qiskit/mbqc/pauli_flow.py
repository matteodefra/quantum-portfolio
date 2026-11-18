"""Brute-force Pauli flow search for SMALL open graphs.

Reference: Browne, Kashefi, Mhalla, Perdrix (2007), Definition of Pauli flow;
Simmons, "Relating measurement patterns to circuits via Pauli flow" (2021).

Each measured vertex u has a label lam[u] in {'XY', 'X', 'Y', 'Z'}:
'XY' means a generic XY-plane angle; 'X', 'Y', 'Z' mean a Pauli measurement.

A Pauli flow is a map p (measured vertex -> subset of non-inputs) and a
strict order '<' such that for every measured u:
  (P1) v in p(u), v != u, lam[v] not in {X, Y}       =>  u < v
  (P2) w in Odd(p(u)), w != u, lam[w] not in {Y, Z}   =>  u < w
  (P3) not(u < w), w != u, lam[w] = Y                 =>  (w in p(u)) == (w in Odd(p(u)))
  (P4) lam[u] = XY  =>  u not in p(u) and u in Odd(p(u))
  (P5) lam[u] = X   =>  u in Odd(p(u))
  (P6) lam[u] = Y   =>  exactly one of (u in p(u)), (u in Odd(p(u)))
  (P7) lam[u] = Z   =>  u in p(u)

Algorithm: the same 'work backwards in layers' idea as for gflow, but each
candidate set K is found by brute force over all subsets of non-inputs
(2^(n - |I|) subsets). This is fine for n <= 8. For large graphs, use the
polynomial algorithm of Simmons (2021) instead. NOTE: we assume that this
layer-by-layer search is complete for Pauli flow (as it is for gflow); the
speculative script reports any case where this assumption looks wrong.
"""
from .open_graph import odd_neighbourhood


def _check(og, lam, u, K, odd, later):
    """Check conditions (P1)-(P7) for vertex u and candidate set K.
    'later' = set of vertices already known to be measured after u."""
    for v in K:                                                    # (P1)
        if v != u and lam.get(v) not in ("X", "Y") and v not in later:
            return False
    for w in odd:                                                  # (P2)
        if w != u and lam.get(w) not in ("Y", "Z") and w not in later:
            return False
    for w, l in lam.items():                                       # (P3)
        if l == "Y" and w != u and w not in later and ((w in K) != (w in odd)):
            return False
    in_K, in_odd = u in K, u in odd
    return {"XY": (not in_K) and in_odd,                           # (P4)
            "X": in_odd,                                           # (P5)
            "Y": in_K != in_odd,                                   # (P6)
            "Z": in_K}[lam[u]]                                     # (P7)


def find_pauli_flow(og, lam):
    """Return (p, layer) or None. lam: dict measured vertex -> label."""
    non_inputs = [v for v in range(og.n) if v not in og.inputs]
    # Precompute every subset K of non-inputs and its odd neighbourhood.
    subsets = []
    for mask in range(1 << len(non_inputs)):
        K = {non_inputs[i] for i in range(len(non_inputs)) if mask >> i & 1}
        subsets.append((K, odd_neighbourhood(og.graph, K)))
    subsets.sort(key=lambda t: len(t[0]))          # prefer small corrections

    solved = set(og.outputs)
    layer = {v: 0 for v in og.outputs}
    p, k = {}, 1
    while len(solved) < og.n:
        new = {}
        for u in range(og.n):
            if u in solved:
                continue
            for K, odd in subsets:
                if _check(og, lam, u, K, odd, solved):
                    new[u] = K
                    break
        if not new:
            return None
        for u, K in new.items():
            p[u], layer[u] = K, k
            solved.add(u)
        k += 1
    return p, layer
