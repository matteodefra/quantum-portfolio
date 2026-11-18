"""Tests for LC orbits. Run with:  pytest -q"""
import networkx as nx
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import StabilizerState, random_clifford

from lcorbits.graphs import (are_lc_equivalent, from_networkx, local_complement, lc_orbit,
                             num_edges, orbit_stats)
from lcorbits.states import (code_state, graph_state_circuit, graph_statevector,
                             lc_unitary_circuit, stabilizer_to_graph)


def test_star_to_complete_graph():
    star = from_networkx(nx.star_graph(4))         # centre 0, 4 leaves
    comp = local_complement(star, 0)
    assert num_edges(comp) == 10                   # K5 has 10 edges
    assert are_lc_equivalent(star, comp)


def test_lc_unitary_matches_local_complementation():
    rng = np.random.default_rng(0)
    for seed in range(5):
        adj = from_networkx(nx.gnp_random_graph(5, 0.5, seed=seed))
        v = int(rng.integers(5))
        lhs = graph_statevector(adj).evolve(lc_unitary_circuit(adj, v))
        assert lhs.equiv(graph_statevector(local_complement(adj, v)))


def test_orbit_known_sizes():
    # The LC orbit of the labelled path P3 has 4 graphs: 3 paths + triangle.
    path = from_networkx(nx.path_graph(3))
    assert len(lc_orbit(path)) == 4
    # GHZ class: the orbit of K5 is K5 plus the 5 stars (one per centre).
    stats = orbit_stats(from_networkx(nx.complete_graph(5)))
    assert stats["orbit_size"] == 6
    assert stats["min_edges"] == 4 and stats["min_max_degree"] == 4


def test_stabilizer_to_graph_after_random_local_cliffords():
    for seed in range(5):
        adj = from_networkx(nx.gnp_random_graph(5, 0.5, seed=10 + seed))
        qc = graph_state_circuit(adj)
        for q in range(5):                          # scramble with local Cliffords
            qc.compose(random_clifford(1, seed=100 * seed + q).to_circuit(), [q], inplace=True)
        g, _, _ = stabilizer_to_graph(StabilizerState(qc))
        assert are_lc_equivalent(adj, g)


def test_five_qubit_code_state_is_graph_state():
    state = code_state(["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ", "ZZZZZ"])
    g, _, _ = stabilizer_to_graph(state)
    assert num_edges(g) > 0
