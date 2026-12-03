"""
SPECULATIVE PROBE: temporal graphs: is a QSVT approach realistic?

Technical overview
  QSVT applies a polynomial P to the singular values of a matrix M that is
  block-encoded with a subnormalization alpha: the circuit implements M/alpha.
  Cost ~ deg(P) * (cost of one block encoding) and the useful amplitude scales
  like ||M|| / alpha. If alpha grows much faster than ||M||, amplitude
  amplification costs ~ alpha / ||M|| repetitions and the advantage is lost.

Temporal graph G = (A_1, ..., A_T) (snapshot adjacency matrices, N nodes).
Journey matrix (one edge per snapshot, waiting allowed):
    M_T = (I + A_T) ... (I + A_2)(I + A_1),   (M_T)_{vu} > 0  <=>  u reaches v.
A product of T block encodings has alpha_T = prod_t ||I + A_t||.

Part 1: for random temporal graphs, track vs T
    ||M_T||, alpha_T, amplitude = ||M_T|| / alpha_T, entry resolution
    min_{nonzero}(M_T) / alpha_T, condition number, reachable fraction.
    Compare with the time-expanded static DAG (trivial static translation),
    whose norm stays bounded.
Part 2: PennyLane QSVT on M_T / alpha with an odd sign-like polynomial
    (amplifies small singular values -> polar factor of M_T).
    Check the circuit block against numpy SVD.

Requires: pennylane, numpy, matplotlib
Run:      python temporal_qsvt.py --quick
          python temporal_qsvt.py --N 8 --Tmax 30 --p 0.15
"""
import argparse
import os
import warnings
import numpy as np
import pennylane as qml
from numpy.polynomial import polynomial as Pn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


def random_temporal_graph(N, T, p, rng):
    snaps = []
    for _ in range(T):
        U = np.triu((rng.random((N, N)) < p).astype(float), 1)
        snaps.append(U + U.T)
    return snaps


def journey_matrix(snaps):
    N = snaps[0].shape[0]
    M = np.eye(N)
    for A in snaps:
        M = (np.eye(N) + A) @ M
    return M


def time_expanded(snaps):
    """Static DAG on N*(T+1) nodes: (u,t)->(v,t+1) if u==v or {u,v} in A_t."""
    N, T = snaps[0].shape[0], len(snaps)
    G = np.zeros((N * (T + 1),) * 2)
    for t, A in enumerate(snaps):
        G[(t + 1) * N:(t + 2) * N, t * N:(t + 1) * N] = np.eye(N) + A
    return G


# ----------------------------------------------------------------- part 1
def part1(N, Tmax, p, trials, rng):
    Ts = np.arange(1, Tmax + 1)
    keys = ["norm", "alpha", "amp", "res", "kappa", "reach", "texp"]
    R = {k: np.zeros((trials, len(Ts))) for k in keys}
    for r in range(trials):
        snaps = random_temporal_graph(N, Tmax, p, rng)
        for i, T in enumerate(Ts):
            S = snaps[:T]
            M = journey_matrix(S)
            s = np.linalg.svd(M, compute_uv=False)
            alpha = np.prod([np.linalg.norm(np.eye(N) + A, 2) for A in S])
            R["norm"][r, i] = s[0]
            R["alpha"][r, i] = alpha
            R["amp"][r, i] = s[0] / alpha
            R["res"][r, i] = M[M > 0].min() / alpha
            R["kappa"][r, i] = s[0] / max(s[-1], 1e-300)
            R["reach"][r, i] = (M > 0).mean()
            R["texp"][r, i] = np.linalg.norm(time_expanded(S), 2)
    med = {k: np.median(v, axis=0) for k, v in R.items()}

    print(f"{'T':>3} {'||M||':>10} {'alpha':>10} {'amp':>9} {'resol.':>9} "
          f"{'kappa':>9} {'reach%':>7} {'||G_exp||':>9}")
    for i, T in enumerate(Ts):
        if T in (1, 2, 5) or T % 5 == 0:
            print(f"{T:3d} {med['norm'][i]:10.3e} {med['alpha'][i]:10.3e} {med['amp'][i]:9.2e} "
                  f"{med['res'][i]:9.2e} {med['kappa'][i]:9.2e} {100 * med['reach'][i]:6.1f} "
                  f"{med['texp'][i]:9.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].semilogy(Ts, med["amp"], label="amplitude ||M||/alpha")
    ax[0].semilogy(Ts, med["res"], label="entry resolution min(M>0)/alpha")
    ax[0].semilogy(Ts, med["kappa"], label="condition number")
    ax[0].set(xlabel="T (snapshots)", title=f"product of block encodings, N={N}, p={p}")
    ax[0].legend()
    ax[1].plot(Ts, 100 * med["reach"])
    ax[1].set(xlabel="T", ylabel="reachable pairs (%)", title="temporal reachability")
    fig.tight_layout()
    fig.savefig("results/temporal_qsvt.png", dpi=130)
    print("Plot saved: results/temporal_qsvt.png")
    print("Read: amp ~ exp(-cT) => naive product block-encoding needs exp(T) repetitions,"
          "\n      while classical temporal BFS is O(T*m). Look for structure that keeps amp ~ poly(1/T).")


# ----------------------------------------------------------------- part 2
def sign_like_poly(k=2, scale=0.5):
    """Odd polynomial f^(k), f(x) = 1.5x - 0.5x^3 (|f| <= 1 on [-1,1]), times scale."""
    f = np.polynomial.Polynomial([0, 1.5, 0, -0.5])
    g = f
    for _ in range(k - 1):
        g = f(g)
    c = scale * g.coef
    c[np.abs(c) < 1e-12] = 0.0
    return c


def part2(N, T, p, rng, k):
    assert N & (N - 1) == 0, "N must be a power of 2 for the block encoding"
    M = journey_matrix(random_temporal_graph(N, T, p, rng))
    # qml.BlockEncode divides A by max(||AA^+||_inf, ||A^+A||_inf) when this is > 1.
    # We normalize first so that this value is <= 1 (then ||A||_2 <= 1 and no rescale).
    alpha = np.sqrt(max(np.linalg.norm(M @ M.T, np.inf), np.linalg.norm(M.T @ M, np.inf)))
    A = M / alpha
    nw = int(np.log2(N)) + 1
    wires = list(range(nw))
    poly = sign_like_poly(k)

    for solver in ("root-finding", "iterative"):
        try:
            op = qml.qsvt(A, poly, encoding_wires=wires, block_encoding="embedding",
                          angle_solver=solver)
            break
        except Exception:
            continue
    block = qml.matrix(op, wire_order=wires)[:N, :N].real   # Re(top-left block) = P^(SV)(A)

    U, s, Vh = np.linalg.svd(A)
    target = U @ np.diag(Pn.polyval(s, poly)) @ Vh
    print(f"\nQSVT check: N={N}, T={T}, deg P={len(poly) - 1}, solver={solver}")
    print(f"  alpha/||M||_2 = {alpha / np.linalg.norm(M, 2):.3f}   "
          f"singular values of M/alpha: min={s.min():.2e} max={s.max():.2e}")
    print(f"  max |circuit block - numpy SVT| = {np.abs(block - target).max():.2e}")
    print(f"  P(sigma) values: {np.round(Pn.polyval(s, poly), 3)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=8)
    ap.add_argument("--Tmax", type=int, default=30)
    ap.add_argument("--p", type=float, default=0.15)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--qsvt_T", type=int, default=6)
    ap.add_argument("--k", type=int, default=2, help="composition depth of sign-like poly")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.Tmax, a.trials = 15, 5
    os.makedirs("results", exist_ok=True)
    rng = np.random.default_rng(a.seed)
    part1(a.N, a.Tmax, a.p, a.trials, rng)
    part2(a.N, a.qsvt_T, a.p, rng, a.k)


if __name__ == "__main__":
    main()
