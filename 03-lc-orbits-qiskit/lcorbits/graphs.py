"""Graphs as bitmask tuples, local complementation and LC-orbit search.

Representation
--------------
A graph on n vertices is a tuple 'adj' of n Python ints. Bit j of adj[i] is
1 if (i, j) is an edge. This is compact and hashable, so it is a good key for
a breadth-first search (BFS) over the orbit.

Local complementation at v (written G * v): complement the subgraph induced
by the neighbourhood N(v). Bouchet (and Van den Nest, Dehaene, De Moor 2004):
two graph states are LC-equivalent (equal up to local Clifford unitaries)
if and only if the graphs are related by a sequence of local complementations.
"""
from collections import deque

import networkx as nx
import numpy as np


# ---------------------------------------------------------------- conversions
def from_networkx(G):
    """networkx graph with vertices 0..n-1 -> bitmask tuple."""
    n = G.number_of_nodes()
    adj = [0] * n
    for u, v in G.edges:
        adj[u] |= 1 << v
        adj[v] |= 1 << u
    return tuple(adj)


def from_matrix(A):
    """0/1 adjacency matrix -> bitmask tuple."""
    A = np.asarray(A)
    return tuple(int(sum(1 << j for j in np.nonzero(A[i])[0])) for i in range(len(A)))


def to_matrix(adj):
    """bitmask tuple -> 0/1 numpy adjacency matrix."""
    n = len(adj)
    return np.array([[(adj[i] >> j) & 1 for j in range(n)] for i in range(n)], dtype=np.uint8)


def to_networkx(adj):
    return nx.from_numpy_array(to_matrix(adj))


# ---------------------------------------------------------------- invariants
def num_edges(adj):
    return sum(bin(a).count("1") for a in adj) // 2


def degrees(adj):
    return [bin(a).count("1") for a in adj]


def max_degree(adj):
    return max(degrees(adj))


# ---------------------------------------------------------------- LC
def local_complement(adj, v):
    """Return G * v. Every pair of neighbours of v toggles its edge."""
    nb = adj[v]
    new = list(adj)
    u_bits = nb
    while u_bits:
        low = u_bits & -u_bits             # lowest set bit
        u = low.bit_length() - 1
        new[u] ^= nb & ~(1 << u)           # toggle edges from u to N(v) \ {u}
        u_bits ^= low
    return tuple(new)


def lc_orbit(adj, max_size=500_000):
    """All labelled graphs reachable from adj by local complementations (BFS).

    Returns a dict graph -> (parent graph, vertex) so that we can rebuild the
    sequence of LCs that reaches any graph in the orbit. Stops at max_size and
    then marks the result as truncated with the key None.
    """
    parent = {adj: (None, None)}
    queue = deque([adj])
    n = len(adj)
    while queue:
        g = queue.popleft()
        for v in range(n):
            if g[v] == 0:
                continue                   # LC at an isolated vertex does nothing
            h = local_complement(g, v)
            if h not in parent:
                parent[h] = (g, v)
                queue.append(h)
                if len(parent) >= max_size:
                    parent[None] = "truncated"
                    return parent
    return parent


def lc_sequence(parent, target):
    """Sequence of vertices [v1, v2, ...] with  start * v1 * v2 ... = target."""
    seq = []
    g = target
    while parent[g][0] is not None:
        g, v = parent[g]
        seq.append(v)
    return seq[::-1]


def orbit_stats(adj, max_size=500_000):
    """Summary of the LC orbit: size, min edges, min max-degree, witnesses."""
    parent = lc_orbit(adj, max_size)
    truncated = parent.pop(None, None) is not None
    graphs = list(parent)
    min_e = min(graphs, key=num_edges)
    min_d = min(graphs, key=lambda g: (max_degree(g), num_edges(g)))
    return {
        "orbit_size": len(graphs),
        "truncated": truncated,
        "edges": num_edges(adj),
        "max_degree": max_degree(adj),
        "min_edges": num_edges(min_e),
        "min_max_degree": max_degree(min_d),
        "min_edges_graph": min_e,
        "min_degree_graph": min_d,
        "min_edges_lc_sequence": lc_sequence(parent, min_e),
    }


def are_lc_equivalent(a, b, max_size=500_000):
    """Brute-force LC-equivalence test (BFS from a). Use only for small graphs.
    (Bouchet's algorithm decides this in polynomial time; this is simpler.)"""
    return b in lc_orbit(a, max_size)
