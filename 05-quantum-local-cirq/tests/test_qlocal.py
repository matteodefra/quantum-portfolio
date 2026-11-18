"""Tests. Run with:  pytest -q"""
import networkx as nx
import numpy as np

from qlocal.network import QuantumLocalNetwork, max_chsh


def test_light_cone():
    """Changing nodes at distance > r must not change node v's reduced state."""
    G = nx.path_graph(5)
    net = QuantumLocalNetwork(G)
    rng = np.random.default_rng(0)
    r, v = 1, 0
    p1 = net.random_params(r, rng)
    p2 = [dict(layer) for layer in p1]
    dist = nx.single_source_shortest_path_length(G, v)
    for layer in p2:
        for u in G.nodes:
            if dist[u] > r:
                layer[u] = rng.uniform(0, 2 * np.pi, net.params_per_node(u))
    q = net.node_qubits(v)
    rho1 = net.reduced_state(net.final_state(r, p1), q)
    rho2 = net.reduced_state(net.final_state(r, p2), q)
    assert np.allclose(rho1, rho2, atol=1e-6)
    # ...but a node at distance exactly r CAN change it.
    p3 = [dict(layer) for layer in p1]
    p3[0][1] = p3[0][1] + 1.0
    rho3 = net.reduced_state(net.final_state(r, p3), q)
    assert not np.allclose(rho1, rho3, atol=1e-6)


def test_chsh_values():
    bell = np.zeros(4, dtype=complex)
    bell[0] = bell[3] = 1 / np.sqrt(2)
    assert abs(max_chsh(np.outer(bell, bell.conj())) - 2 * np.sqrt(2)) < 1e-9
    prod = np.zeros(4)
    prod[0] = 1
    assert max_chsh(np.outer(prod, prod)) <= 2 + 1e-9


def test_fast_sim_matches_cirq():
    from qlocal.fast_sim import chsh_value, reduced_2q, simulate
    G = nx.path_graph(3)
    net = QuantumLocalNetwork(G, memory=1)
    rng = np.random.default_rng(5)
    x = net.flatten(net.random_params(1, rng))
    psi_cirq = net.final_state(1, x)
    psi_fast = np.asarray(simulate(net.protocol_specs(1), net.index, len(net.qubits), x)).reshape(-1)
    assert abs(abs(np.vdot(psi_cirq, psi_fast)) - 1) < 1e-5
    qa, qb = net.output_qubit(0), net.output_qubit(2)
    rho = net.reduced_state(psi_cirq, [qa, qb])
    rho_fast = reduced_2q(psi_fast.reshape((2,) * len(net.qubits)), net.index[qa], net.index[qb])
    assert abs(max_chsh(rho) - chsh_value(rho_fast)) < 1e-4
