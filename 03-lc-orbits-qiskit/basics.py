"""Basics demo: local complementation, LC orbits and code states as graphs.

Run:  python basics.py

Steps
1. Local complementation of a star gives the complete graph (GHZ class).
   Qiskit check: the local Clifford circuit maps one state to the other.
2. LC-orbit statistics for small graph families.
3. Code states ([[4,2,2]], [[5,1,3]], Steane [[7,1,3]]) -> LC-equivalent
   graph states; smallest-edge and smallest-degree graphs in the orbit.
   A figure of each smallest-edge graph is saved in results/.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

from lcorbits.graphs import from_networkx, local_complement, num_edges, orbit_stats, to_networkx
from lcorbits.states import (code_state, graph_statevector, lc_unitary_circuit,
                             stabilizer_to_graph)


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


# ---------------------------------------------------------------- 1
section("1. Star -> complete graph by one local complementation")
star = from_networkx(nx.star_graph(4))
comp = local_complement(star, 0)
print(f"star edges = {num_edges(star)}, after LC at centre: edges = {num_edges(comp)}")
ok = graph_statevector(star).evolve(lc_unitary_circuit(star, 0)).equiv(graph_statevector(comp))
print("Qiskit check  RX(pi/2)_0 * prod S^dag_leaves |star> == |K5>  :", ok)
print(lc_unitary_circuit(star, 0).draw("text"))

# ---------------------------------------------------------------- 2
section("2. LC-orbit statistics (labelled graphs)")
families = {
    "path P6": nx.path_graph(6),
    "cycle C6": nx.cycle_graph(6),
    "grid 2x3": nx.convert_node_labels_to_integers(nx.grid_2d_graph(2, 3)),
    "complete K6": nx.complete_graph(6),
    "3-regular, 6 vertices": nx.random_regular_graph(3, 6, seed=1),
}
print(f"{'graph':24s} {'orbit':>6s} {'edges':>6s} {'min edges':>10s} {'maxdeg':>7s} {'min maxdeg':>11s}")
for name, G in families.items():
    s = orbit_stats(from_networkx(G))
    print(f"{name:24s} {s['orbit_size']:6d} {s['edges']:6d} {s['min_edges']:10d} "
          f"{s['max_degree']:7d} {s['min_max_degree']:11d}")

# ---------------------------------------------------------------- 3
section("3. Code states as graph states")
codes = {
    "[[4,2,2]] |00>": ["XXXX", "ZZZZ", "IIZZ", "IZIZ"],
    "[[5,1,3]] |0>": ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ", "ZZZZZ"],
    "Steane [[7,1,3]] |0>": ["IIIXXXX", "IXXIIXX", "XIXIXIX",
                             "IIIZZZZ", "IZZIIZZ", "ZIZIZIZ", "ZZZZZZZ"],
}
fig, axes = plt.subplots(1, len(codes), figsize=(4 * len(codes), 4))
for ax, (name, stabs) in zip(axes, codes.items()):
    adj, hs, ps = stabilizer_to_graph(code_state(stabs))
    s = orbit_stats(adj)
    print(f"{name:22s}: graph edges = {s['edges']}, orbit size = {s['orbit_size']}, "
          f"min edges = {s['min_edges']}, min max-degree = {s['min_max_degree']}")
    print(f"{'':22s}  local ops used: H on {hs}, phase on {ps}; "
          f"LC sequence to min-edge graph: {s['min_edges_lc_sequence']}")
    G = to_networkx(s["min_edges_graph"])
    nx.draw_circular(G, ax=ax, with_labels=True, node_color="#9ecae1")
    ax.set_title(f"{name}\nmin-edge graph ({s['min_edges']} edges)")
fig.tight_layout()
fig.savefig("results/code_state_graphs.png", dpi=150)
print("\nFigure saved to results/code_state_graphs.png")
