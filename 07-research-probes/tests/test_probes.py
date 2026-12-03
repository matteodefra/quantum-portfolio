"""Tests. Run with:  pytest -q"""
import numpy as np

import peaked_seam_scan as pss
import qec_degenerate_count as qec
import temporal_qsvt as tq
import triangle_network as tri


# ---------------------------------------------------------------- peaked seam scan
def _toy(n=3, seed=0):
    rng = np.random.default_rng(seed)
    A, B = list(range(n)), list(range(n, 2 * n))
    x, y = rng.integers(0, 2, n), rng.integers(0, 2, n)
    C1, C2 = pss.build_C1(A, x, 2, rng), pss.build_C2(A, x, y, 2, rng)
    plain = pss.chunks(C1, 3) + pss.chunks(C2, 3)
    return rng, A, B, y, plain, len(pss.chunks(C1, 3))


def _peak_index(y, n):
    return int("".join(map(str, y)) + "0" * n, 2)


def test_plain_and_braided_keep_the_peak():
    rng, A, B, y, plain, _ = _toy()
    braided = pss.braid(plain, A, B, 1, rng)
    for blocks in (plain, braided):
        psi = pss.run_blocks(blocks, 6)[-1]
        assert abs(abs(psi[_peak_index(y, 3)]) ** 2 - 1) < 1e-9


def test_plain_seam_is_a_product_state():
    _, A, _, _, plain, seam = _toy()
    psi = pss.run_blocks(plain, 6)[seam]
    assert all(pss.contiguous_cut(psi, k, 6)[0] < 1e-9 for k in range(1, 6))


def test_braided_has_no_interior_product_state():
    rng, A, B, _, plain, _ = _toy()
    snaps = pss.run_blocks(pss.braid(plain, A, B, 1, rng), 6)
    assert min(pss.contiguous_cut(p, 3, 6)[0] for p in snaps[1:-1]) > 0.1


# ---------------------------------------------------------------- temporal QSVT
def test_journey_matrix_counts_reachability():
    A1 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], float)   # edge 0-1 at t = 1
    A2 = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], float)   # edge 1-2 at t = 2
    assert tq.journey_matrix([A1, A2])[2, 0] > 0               # 0 -> 2 respects time
    assert tq.journey_matrix([A2, A1])[2, 0] == 0              # wrong time order


def test_qsvt_block_matches_numpy_svt():
    rng = np.random.default_rng(0)
    M = tq.journey_matrix(tq.random_temporal_graph(4, 4, 0.3, rng))
    alpha = np.sqrt(max(np.linalg.norm(M @ M.T, np.inf), np.linalg.norm(M.T @ M, np.inf)))
    A, poly = M / alpha, tq.sign_like_poly(2)
    op = tq.qml.qsvt(A, poly, encoding_wires=[0, 1, 2], block_encoding="embedding")
    block = tq.qml.matrix(op, wire_order=[0, 1, 2])[:4, :4].real
    U, s, Vh = np.linalg.svd(A)
    target = U @ np.diag(tq.Pn.polyval(s, poly)) @ Vh
    assert np.abs(block - target).max() < 1e-8


# ---------------------------------------------------------------- triangle network
def test_quantum_distribution_is_normalized():
    P = tri.quantum_distribution(np.sqrt(0.9))
    assert P.shape == (4, 4, 4) and abs(P.sum() - 1) < 1e-9


def test_product_basis_is_classical():
    P = tri.quantum_distribution(1.0)
    d = tri.best_classical_fit(P, 4, 3, np.random.default_rng(0))
    assert d < 1e-3


# ---------------------------------------------------------------- QEC counting
def test_surface_d3_counts():
    Hx, Hz = qec.build_code("surface", 3)
    Lz = qec.logical_z(Hx, Hz)
    assert Hz.shape[1] == 13 and Lz.shape[0] == 1
    wstar, counts, wmax = qec.count_min_weight(Hz, Lz)
    assert wmax == 3 and len(wstar) == 64
    assert np.bincount(list(wstar.values())).tolist() == [1, 13, 35, 15]


def test_toric_has_two_logicals():
    Hx, Hz = qec.build_code("toric", 3)
    assert not ((Hx @ Hz.T) % 2).any()
    assert qec.logical_z(Hx, Hz).shape[0] == 2
