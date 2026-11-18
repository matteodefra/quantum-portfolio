"""Tests for the qLDPC toolkit. Run with:  pytest -q"""
import numpy as np

from qldpc.circuits import css_z_memory_circuit, logical_error_rate_bposd
from qldpc.codes import (hgp_distance, hypergraph_product, random_biregular_tanner, repetition_code,
                         spectral_expansion)
from qldpc.gf2 import nullspace, rank


def test_gf2_nullspace():
    rng = np.random.default_rng(0)
    A = rng.integers(2, size=(5, 9)).astype(np.uint8)
    N = nullspace(A)
    assert not ((A.astype(int) @ N.T) % 2).any()
    assert len(N) == 9 - rank(A)


def test_hgp_of_repetition_code_is_surface_like():
    # HGP(rep_d, rep_d) is the planar surface code [[d^2 + (d-1)^2, 1, d]].
    d = 3
    code = hypergraph_product(repetition_code(d), repetition_code(d))
    assert code.n == d * d + (d - 1) ** 2 and code.k == 1
    assert hgp_distance(repetition_code(d), repetition_code(d)) == d


def test_biregular_graph_and_hgp():
    rng = np.random.default_rng(1)
    H = random_biregular_tanner(12, 3, 4, rng)
    assert (H.sum(axis=0) == 3).all() and (H.sum(axis=1) == 4).all()
    ratio, s2, bound = spectral_expansion(H)
    assert 0 < ratio < 1
    code = hypergraph_product(H, H)
    # k >= (n1 - m1)^2 = (12 - 9)^2 = 9 for HGP(H, H).
    assert code.k >= 9


def test_noiseless_css_circuit_has_no_detection_events():
    code = hypergraph_product(repetition_code(3), repetition_code(3))
    c = css_z_memory_circuit(code, rounds=2, p=0.0)
    dets = c.compile_detector_sampler().sample(10)
    assert not dets.any()
    assert logical_error_rate_bposd(css_z_memory_circuit(code, 2, 0.001), shots=50) < 0.2
