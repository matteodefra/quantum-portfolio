"""Tests. Run with:  pytest -q"""
import networkx as nx
import numpy as np
from scipy.stats import unitary_group

from gstates.core import (cut_entropy_bits, cut_rank, noisy_graph_state_fidelity,
                          train_chain_to_unitary)


def test_cut_rank_equals_entropy():
    G = nx.random_regular_graph(3, 6, seed=2)
    rng = np.random.default_rng(0)
    for _ in range(5):
        A = list(rng.choice(6, 3, replace=False))
        assert abs(cut_entropy_bits(G, A) - cut_rank(G, A)) < 1e-6


def test_noise_reduces_fidelity():
    G = nx.path_graph(4)
    assert noisy_graph_state_fidelity(G, 0.0) > 1 - 1e-9
    assert noisy_graph_state_fidelity(G, 0.05) < 0.95


def test_training_reaches_target():
    U = unitary_group.rvs(2, random_state=3)
    _, hist = train_chain_to_unitary(U, n=5, steps=250, seed=1)
    assert hist[-1] < 1e-2


def test_two_pair_routing_known_cases():
    from gstates.core import graph_state_vector
    from speculative_two_pair_routing import can_route_two_pairs
    C6 = graph_state_vector(nx.cycle_graph(6))
    assert can_route_two_pairs(C6, 6, 0, 1, 3, 4) is not None      # nested pairs: yes
    assert can_route_two_pairs(C6, 6, 0, 3, 1, 4) is None          # crossing pairs: no
    star = graph_state_vector(nx.star_graph(5))                     # GHZ class: never
    assert can_route_two_pairs(star, 6, 1, 2, 3, 4) is None
