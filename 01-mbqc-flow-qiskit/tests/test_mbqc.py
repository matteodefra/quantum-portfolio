"""Tests for the MBQC toolkit. Run with:  pytest -q"""
import networkx as nx
import numpy as np
from qiskit.quantum_info import random_unitary

from mbqc.flow import find_gflow, verify_gflow
from mbqc.open_graph import OpenGraph, brickwork_like, chain
from mbqc.pattern import (branch_maps, deferred_output_fidelity, deferred_pattern_circuit, is_deterministic,
                          is_isometry, j_gate, xy_basis)

rng = np.random.default_rng(1)


def output_fidelity(og, angles, flow, U_in):
    return deferred_output_fidelity(og, angles, *flow, U_in)


def test_chain_has_flow_and_matches_j_gates():
    og = chain(5)
    flow = find_gflow(og)
    assert flow is not None and verify_gflow(og, *flow)
    angles = {u: rng.uniform(0, 2 * np.pi) for u in og.measured}
    M = branch_maps(og, {u: xy_basis(angles[u]) for u in og.measured})
    U = np.eye(2)
    for u in og.measured:          # first measured vertex acts first
        U = j_gate(angles[u]) @ U
    # Branch 0 is U / 2^{m/2} (each step has norm 1/sqrt2).
    assert np.allclose(M[0] * 2 ** (len(og.measured) / 2), U)


def test_deferred_circuit_is_deterministic_on_chain():
    og = chain(4)
    flow = find_gflow(og)
    angles = {u: rng.uniform(0, 2 * np.pi) for u in og.measured}
    U_in = random_unitary(2, seed=3).data
    assert output_fidelity(og, angles, flow, U_in) > 1 - 1e-9


def test_brickwork_like_graph():
    og = brickwork_like(2, 5)
    flow = find_gflow(og)
    assert flow is not None and verify_gflow(og, *flow)
    angles = {u: rng.uniform(0, 2 * np.pi) for u in og.measured}
    U_in = random_unitary(4, seed=5).data
    assert output_fidelity(og, angles, flow, U_in) > 1 - 1e-9
    # With Pauli angles (multiples of pi/2) no adaptation is needed, so
    # every fixed-angle branch must equal branch 0 up to an output Pauli.
    pauli_angles = {u: rng.integers(4) * np.pi / 2 for u in og.measured}
    maps = branch_maps(og, {u: xy_basis(pauli_angles[u]) for u in og.measured})
    assert is_deterministic(maps) and is_isometry(maps[0])


def test_no_gflow_example():
    # Input = output on a single edge with an extra measured leaf on the
    # input: the leaf can only be corrected through the input -> no gflow.
    G = nx.Graph([(0, 1), (0, 2)])
    og = OpenGraph(G, inputs=[0], outputs=[0, 1])
    assert find_gflow(og) is None


def test_pauli_flow_extends_gflow_and_implies_determinism():
    from mbqc.pattern import PAULI_BASES
    from mbqc.pauli_flow import find_pauli_flow
    og = brickwork_like(2, 4)
    # With all-XY labels, Pauli flow is the same as gflow.
    assert find_pauli_flow(og, {u: "XY" for u in og.measured}) is not None
    # A random graph: every all-Pauli labelling with a Pauli flow is deterministic.
    G = nx.gnp_random_graph(5, 0.6, seed=4)
    og = OpenGraph(G, inputs=[0], outputs=[4])
    import itertools
    for labels in itertools.product("XYZ", repeat=len(og.measured)):
        lam = dict(zip(og.measured, labels))
        if find_pauli_flow(og, lam) is not None:
            maps = branch_maps(og, {u: PAULI_BASES[l] for u, l in lam.items()})
            assert is_deterministic(maps) and is_isometry(maps[0])
