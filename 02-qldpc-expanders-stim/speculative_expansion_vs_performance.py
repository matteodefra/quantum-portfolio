"""SPECULATIVE RESEARCH: does better spectral expansion give better HGP codes
in practice, beyond what the distance explains?

Hypothesis
----------
For hypergraph-product codes HGP(H, H) built from random (3,4)-biregular
Tanner graphs of the SAME size, a smaller second singular value
(sigma2/sigma1, better spectral expansion) predicts a lower logical error rate
under BP+OSD decoding, even among codes with the SAME distance.

Why it may be true: expansion controls the number of low-weight error
configurations that confuse the decoder (small-set expansion), not only the
minimum distance. Why it may be false: for small codes, short cycles in the
Tanner graph (which hurt BP) may matter more than the spectrum.

Method
------
Sample many Tanner graphs. For each: sigma2/sigma1, HGP distance, and the
code-capacity logical error rate at a fixed p. Then compute Spearman rank
correlations, globally and inside each distance class. Also count 4-cycles
and 6-cycles of the Tanner graph as a competing explanation.

Run:  python speculative_expansion_vs_performance.py --quick   (~1 min)
      python speculative_expansion_vs_performance.py           (~10 min)
"""
import argparse
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from qldpc.codes import hgp_distance, hypergraph_product, random_biregular_tanner, spectral_expansion
from qldpc.decoding import code_capacity_logical_error_rate


def short_cycles(H):
    """Return (number of 4-cycles, number of check pairs that share one bit).

    4-cycles: two checks that share t bits make C(t, 2) 4-cycles.
    The second number is a simple proxy for local density (it is not an exact
    6-cycle count). 4-cycles are known to hurt belief propagation.
    """
    O = H.astype(int) @ H.T.astype(int)          # O[a, b] = shared bits of checks a, b
    iu = np.triu_indices(O.shape[0], 1)
    shared = O[iu]
    four_cycles = int((shared * (shared - 1) // 2).sum())
    pairs_sharing_one = int((shared == 1).sum())
    return four_cycles, pairs_sharing_one


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    n_bits, n_graphs, shots, p = (12, 15, 300, 0.05) if args.quick else (16, 60, 1500, 0.05)
    rng = np.random.default_rng(123)

    rows = []
    for i in range(n_graphs):
        H = random_biregular_tanner(n_bits, 3, 4, rng)
        d = hgp_distance(H, H)
        code = hypergraph_product(H, H)
        ratio = spectral_expansion(H)[0]
        c4, c1 = short_cycles(H)
        ler, _ = code_capacity_logical_error_rate(code, p, shots, rng)
        # Per-logical rate: 1 - (1 - LER)^(1/k) puts codes with different k on one scale.
        per_logical = 1 - (1 - ler) ** (1 / code.k)
        rows.append(dict(ratio=ratio, distance=float(d), k=code.k, four_cycles=c4,
                         share_one=c1, ler=ler, per_logical=per_logical))
        print(f"graph {i:3d}: sigma2/sigma1={ratio:.3f}  d={d}  k={code.k}  "
              f"4-cycles={c4}  LER={ler:.3f}  per-logical={per_logical:.4f}")

    def rho(key, subset):
        x = [r[key] for r in subset]
        y = [r["per_logical"] for r in subset]
        if len(set(x)) < 2 or len(set(y)) < 2:
            return float("nan")
        return spearmanr(x, y).statistic

    print("\nSpearman correlation with per-logical error rate (all graphs):")
    for key in ("ratio", "distance", "four_cycles"):
        print(f"  {key:12s}: {rho(key, rows):+.3f}")
    by_d = defaultdict(list)
    for r in rows:
        by_d[r["distance"]].append(r)
    print("\nInside each distance class (controls for distance):")
    for d, sub in sorted(by_d.items()):
        print(f"  d={d}: {len(sub):3d} graphs, rho(sigma2/sigma1) = {rho('ratio', sub):+.3f}, "
              f"rho(4-cycles) = {rho('four_cycles', sub):+.3f}")

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for d, sub in sorted(by_d.items()):
        ax.scatter([r["ratio"] for r in sub], [r["per_logical"] for r in sub], label=f"d={d:g}")
    ax.set_xlabel("sigma2 / sigma1 (smaller = better expander)")
    ax.set_ylabel(f"per-logical error rate at p={p}")
    ax.legend()
    ax.set_title("HGP(H,H): expansion vs performance")
    fig.tight_layout()
    fig.savefig("results/expansion_vs_performance.png", dpi=150)
    with open("results/expansion_vs_performance.json", "w") as f:
        json.dump(rows, f, indent=1)
    print("\nSaved results/expansion_vs_performance.png and .json")
    print("Read it as a hint, not a proof: small sample, small codes, one decoder.")


if __name__ == "__main__":
    main()
