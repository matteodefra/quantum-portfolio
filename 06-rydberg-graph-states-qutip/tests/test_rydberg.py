"""Tests. Run with:  pytest -q"""
import networkx as nx
import numpy as np
import qutip as qt

from rydberg.model import (RydbergArray, fidelity, graph_state, lc_unitary, z_frame)


def test_jaksch_cz_with_strong_blockade():
    arr = RydbergArray(2, V=2 * np.pi * 500)
    G = nx.Graph([(0, 1)])
    rho = arr.prepare_graph(G)
    rho = z_frame(G, 2) * rho * z_frame(G, 2).dag()
    assert fidelity(rho, graph_state(G, 2)) > 0.999


def test_decay_lowers_fidelity():
    G = nx.Graph([(0, 1)])
    rho = RydbergArray(2, gamma_r=0.2).prepare_graph(G)
    rho = z_frame(G, 2) * rho * z_frame(G, 2).dag()
    assert fidelity(rho, graph_state(G, 2)) < 0.99


def test_lc_maps_star_to_complete_graph():
    n = 4
    star, comp = nx.star_graph(n - 1), nx.complete_graph(n)
    psi = lc_unitary(star, 0, n) * graph_state(star, n)
    assert abs(abs(psi.overlap(graph_state(comp, n))) - 1) < 1e-9
