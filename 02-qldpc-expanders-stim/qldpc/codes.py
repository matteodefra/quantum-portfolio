"""Classical LDPC codes from random biregular (expander) graphs, and quantum
CSS codes from the hypergraph product.

Background
----------
* A classical code is the kernel of a parity-check matrix H (checks x bits).
  H is the biadjacency matrix of the Tanner graph.
* Random (dv, dc)-biregular bipartite graphs are good expanders with high
  probability. We measure expansion with the second singular value of H
  (spectral expansion): small sigma_2 / sigma_1 = good expander.
* Hypergraph product (Tillich-Zemor 2009). For H1 (m1 x n1), H2 (m2 x n2):
      HX = [ H1 (x) I_n2 | I_m1 (x) H2^T ]
      HZ = [ I_n1 (x) H2 | H1^T (x) I_m2 ]
  n = n1 n2 + m1 m2. HX HZ^T = 0 (mod 2), so the X and Z checks commute.
  If H1, H2 are good expanders, the HGP code has distance ~ sqrt(n) and
  constant rate.
"""
from dataclasses import dataclass, field

import numpy as np

from .gf2 import independent_extension, nullspace, rank


def random_biregular_tanner(n_bits, dv, dc, rng, max_tries=1000):
    """Random (dv, dc)-biregular Tanner graph as a parity-check matrix H.

    Each bit has degree dv, each check has degree dc, so the number of checks
    is n_bits * dv / dc. We use the configuration model and reject graphs with
    multi-edges (they would cancel mod 2).
    """
    if (n_bits * dv) % dc:
        raise ValueError("n_bits * dv must be divisible by dc")
    m = n_bits * dv // dc
    for _ in range(max_tries):
        bit_stubs = np.repeat(np.arange(n_bits), dv)     # each bit dv times
        chk_stubs = np.repeat(np.arange(m), dc)           # each check dc times
        rng.shuffle(chk_stubs)                            # random matching
        H = np.zeros((m, n_bits), dtype=np.uint8)
        np.add.at(H, (chk_stubs, bit_stubs), 1)
        if H.max() == 1:                                  # no multi-edge
            return H
    raise RuntimeError("could not sample a simple biregular graph")


def repetition_code(d):
    """Parity checks of the length-d repetition code ((d-1) x d)."""
    H = np.zeros((d - 1, d), dtype=np.uint8)
    for i in range(d - 1):
        H[i, i] = H[i, i + 1] = 1
    return H


def spectral_expansion(H):
    """Return (sigma_2 / sigma_1, sigma_2, ramanujan_bound).

    sigma are singular values of H (as a real matrix). For a (dv, dc)-biregular
    graph, sigma_1 = sqrt(dv dc). The 'Ramanujan' value of sigma_2 is
    sqrt(dv-1) + sqrt(dc-1); random graphs are close to it.
    """
    s = np.linalg.svd(H.astype(float), compute_uv=False)
    dv = int(H.sum(axis=0).max())
    dc = int(H.sum(axis=1).max())
    return s[1] / s[0], s[1], np.sqrt(dv - 1) + np.sqrt(dc - 1)


@dataclass
class CSSCode:
    """CSS code with X-check matrix HX and Z-check matrix HZ."""
    HX: np.ndarray
    HZ: np.ndarray
    n: int = field(init=False)
    k: int = field(init=False)
    LX: np.ndarray = field(init=False)   # X logicals: ker(HZ) mod rowspace(HX)
    LZ: np.ndarray = field(init=False)   # Z logicals: ker(HX) mod rowspace(HZ)

    def __post_init__(self):
        self.HX = np.asarray(self.HX, dtype=np.uint8)
        self.HZ = np.asarray(self.HZ, dtype=np.uint8)
        assert not ((self.HX.astype(int) @ self.HZ.T.astype(int)) % 2).any(), \
            "X and Z checks do not commute"
        self.n = self.HX.shape[1]
        self.k = self.n - rank(self.HX) - rank(self.HZ)
        self.LX = independent_extension(self.HX, nullspace(self.HZ))
        self.LZ = independent_extension(self.HZ, nullspace(self.HX))
        assert len(self.LX) == len(self.LZ) == self.k

    def __repr__(self):
        return (f"CSSCode([[n={self.n}, k={self.k}]], X-checks={self.HX.shape[0]}, "
                f"Z-checks={self.HZ.shape[0]})")


def hypergraph_product(H1, H2):
    """Hypergraph product code of two classical parity-check matrices."""
    m1, n1 = H1.shape
    m2, n2 = H2.shape
    HX = np.hstack([np.kron(H1, np.eye(n2, dtype=np.uint8)),
                    np.kron(np.eye(m1, dtype=np.uint8), H2.T)]) % 2
    HZ = np.hstack([np.kron(np.eye(n1, dtype=np.uint8), H2),
                    np.kron(H1.T, np.eye(m2, dtype=np.uint8))]) % 2
    return CSSCode(HX.astype(np.uint8), HZ.astype(np.uint8))


def classical_distance(H, max_dim=22):
    """Exact minimum distance of the classical code ker(H), by brute force over
    all 2^dim codewords. Returns inf for the trivial code (dim = 0)."""
    N = nullspace(H)
    dim = len(N)
    if dim == 0:
        return np.inf
    if dim > max_dim:
        raise ValueError(f"kernel dimension {dim} too large for brute force")
    # All non-zero combinations of the basis rows, as one matrix product.
    coeffs = ((np.arange(1, 2 ** dim)[:, None] >> np.arange(dim)) & 1).astype(np.uint8)
    words = (coeffs.astype(int) @ N.astype(int)) % 2
    return int(words.sum(axis=1).min())


def hgp_distance(H1, H2):
    """Distance of HGP(H1, H2) (Tillich-Zemor):
    d = min(d(ker H1), d(ker H2), d(ker H1^T), d(ker H2^T)),
    where trivial codes count as infinity."""
    return min(classical_distance(H1), classical_distance(H2),
               classical_distance(H1.T), classical_distance(H2.T))


def sample_good_tanner(n_bits, dv, dc, rng, tries=40):
    """Sample 'tries' random biregular Tanner graphs and keep the one whose
    HGP(H, H) code has the largest distance (ties: smaller sigma2/sigma1).

    Small random graphs often have a short cycle structure that gives a low
    distance; this simple rejection step removes them.
    """
    best, best_key = None, None
    for _ in range(tries):
        H = random_biregular_tanner(n_bits, dv, dc, rng)
        key = (hgp_distance(H, H), -spectral_expansion(H)[0])
        if best_key is None or key > best_key:
            best, best_key = H, key
    return best
