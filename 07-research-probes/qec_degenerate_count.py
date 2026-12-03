"""
SPECULATIVE PROBE: counting minimum-weight corrections (degenerate MW decoding) on small CSS codes

For X errors and Z checks H_z, for every syndrome s we compute:
  w*(s)          minimum weight of an error with syndrome s
  N(s)           number of errors of weight w*(s) with syndrome s   (the #P counting object)
  N_L(s)         the same number, split by logical class L
Then:
  - "MW tie":   min-weight errors exist in >= 2 logical classes (plain MW decoder must guess)
  - "DMW":      degenerate MW decoder = argmax_L N_L(s)
  - "ML":       maximum-likelihood class at physical error rate p (full coset sums,
                only when n <= --ml_max_n)
We report how often DMW and ML disagree, and how often plain MW is ambiguous.

Codes: hypergraph product HGP(H1, H2) of classical codes:
  repetition (open)  -> planar surface code [[d^2+(d-1)^2, 1, d]]
  repetition (cyclic)-> toric code [[2L^2, 2, L]]
You can plug any classical H1, H2 (e.g. small QLDPC) in build_code().

Technical overview: GF(2) linear algebra. Logical Z operators = basis of
ker(H_x) modulo rowspace(H_z); the logical class of an X error e is L_z e (mod 2).
Enumeration is by increasing weight, with errors packed as bit masks.

Requires: numpy
Run:      python qec_degenerate_count.py --quick         (surface d = 3)
          python qec_degenerate_count.py --code toric --d 3 --p 0.1
          python qec_degenerate_count.py --code surface --d 4
"""
import argparse
import json
import os
from itertools import combinations
import numpy as np


# ------------------------------------------------------------ GF(2) tools
def rref(M):
    M = M.copy() % 2
    piv, r = [], 0
    for c in range(M.shape[1]):
        rows = np.nonzero(M[r:, c])[0]
        if len(rows) == 0:
            continue
        p = r + rows[0]
        M[[r, p]] = M[[p, r]]
        for i in range(M.shape[0]):
            if i != r and M[i, c]:
                M[i] ^= M[r]
        piv.append(c); r += 1
        if r == M.shape[0]:
            break
    return M[:r], piv


def rank2(M):
    return len(rref(M)[1])


def nullspace2(M):
    R, piv = rref(M)
    n = M.shape[1]
    free = [c for c in range(n) if c not in piv]
    basis = []
    for f in free:
        v = np.zeros(n, dtype=np.uint8); v[f] = 1
        for i, c in enumerate(piv):
            v[c] = R[i, f]
        basis.append(v)
    return np.array(basis, dtype=np.uint8)


def logical_z(Hx, Hz):
    """Basis of ker(Hx) / rowspace(Hz): Z-type logicals."""
    K = nullspace2(Hx)
    L, base = [], Hz.copy()
    for v in K:
        if rank2(np.vstack([base, v])) > rank2(base):
            L.append(v); base = np.vstack([base, v])
    return np.array(L, dtype=np.uint8)


# ------------------------------------------------------------ codes
def repetition(d, cyclic=False):
    H = np.zeros((d if cyclic else d - 1, d), dtype=np.uint8)
    for i in range(H.shape[0]):
        H[i, i] = H[i, (i + 1) % d] = 1
    return H


def hgp(H1, H2):
    m1, n1 = H1.shape
    m2, n2 = H2.shape
    I = lambda k: np.eye(k, dtype=np.uint8)
    Hx = np.hstack([np.kron(H1, I(n2)), np.kron(I(m1), H2.T)]) % 2
    Hz = np.hstack([np.kron(I(n1), H2), np.kron(H1.T, I(m2))]) % 2
    return Hx.astype(np.uint8), Hz.astype(np.uint8)


def build_code(name, d):
    if name == "surface":
        return hgp(repetition(d), repetition(d))
    if name == "toric":
        return hgp(repetition(d, True), repetition(d, True))
    raise ValueError(name)


# ------------------------------------------------------------ counting
def pack(cols):
    """columns (n, m) of 0/1 -> one int per column."""
    w = 1 << np.arange(cols.shape[1], dtype=np.uint64)
    return (cols.astype(np.uint64) * w).sum(axis=1).astype(np.uint64)


def count_min_weight(Hz, Lz, max_combos=5_000_000):
    n = Hz.shape[1]
    syn_col, cls_col = pack(Hz.T), pack(Lz.T)
    n_syn = 2 ** rank2(Hz)
    k = Lz.shape[0]
    wstar, counts = {}, {}
    for w in range(0, n + 1):
        if w == 0:
            s = c = np.zeros(1, np.uint64)
        else:
            idx = np.array(list(combinations(range(n), w)), dtype=np.int64)
            if len(idx) > max_combos:
                raise RuntimeError(f"weight {w}: too many combinations ({len(idx)})")
            s = np.bitwise_xor.reduce(syn_col[idx], axis=1)
            c = np.bitwise_xor.reduce(cls_col[idx], axis=1)
        for si, ci in zip(s.tolist(), c.tolist()):
            if si in wstar and wstar[si] < w:
                continue
            wstar[si] = w
            counts.setdefault(si, np.zeros(2**k, dtype=np.int64))[ci] += 1
        if len(wstar) == n_syn:
            return wstar, counts, w
    return wstar, counts, n


def coset_probabilities(Hz, Lz, p):
    """Full enumeration over 2^n errors: P(class | syndrome) up to normalization."""
    n, k = Hz.shape[1], Lz.shape[0]
    syn_col, cls_col = pack(Hz.T), pack(Lz.T)
    e = np.arange(2**n, dtype=np.uint64)
    bits = ((e[:, None] >> np.arange(n, dtype=np.uint64)) & np.uint64(1)).astype(bool)
    s = np.bitwise_xor.reduce(np.where(bits, syn_col, np.uint64(0)), axis=1)
    c = np.bitwise_xor.reduce(np.where(bits, cls_col, np.uint64(0)), axis=1)
    wt = bits.sum(axis=1)
    pr = p**wt * (1 - p) ** (n - wt)
    out = {}
    for si, ci, pi in zip(s.tolist(), c.tolist(), pr.tolist()):
        out.setdefault(si, np.zeros(2**k))[ci] += pi
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default="surface", choices=["surface", "toric"])
    ap.add_argument("--d", type=int, default=3)
    ap.add_argument("--p", type=float, default=0.1)
    ap.add_argument("--ml_max_n", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.code, a.d = "surface", 3

    Hx, Hz = build_code(a.code, a.d)
    assert not ((Hx @ Hz.T) % 2).any(), "not a valid CSS code"
    Lz = logical_z(Hx, Hz)
    n, k = Hz.shape[1], Lz.shape[0]
    print(f"{a.code} d={a.d}: n={n}, k={k}, #Z-checks={Hz.shape[0]}, "
          f"#syndromes={2 ** rank2(Hz)}")

    wstar, counts, wmax = count_min_weight(Hz, Lz)
    ties = sum((c > 0).sum() >= 2 for c in counts.values())
    strict_tie = sum(np.sort(c)[-1] == np.sort(c)[-2] for c in counts.values()) if k else 0
    print(f"max min-weight = {wmax}")
    print("histogram of w*(s):", np.bincount(list(wstar.values())).tolist())
    print("max N(s) =", max(c.sum() for c in counts.values()))
    print(f"MW ambiguous (>=2 classes at min weight): {ties} syndromes")
    print(f"DMW ambiguous (equal counts in top classes): {strict_tie} syndromes")

    worst = sorted(counts.items(), key=lambda kv: -kv[1].sum())[:5]
    print("top syndromes by N(s):  w*  N_L(s)")
    for si, c in worst:
        print(f"   s={si:<8d}  {wstar[si]}   {c.tolist()}")

    if n <= a.ml_max_n:
        cos = coset_probabilities(Hz, Lz, a.p)
        dis = sum(np.argmax(counts[s]) != np.argmax(cos[s]) for s in counts)
        lost = sum(cos[s].max() - cos[s][np.argmax(counts[s])] for s in counts)
        print(f"\nML vs DMW at p={a.p}: disagree on {dis}/{len(counts)} syndromes, "
              f"success-probability loss = {lost:.2e}")
    else:
        print(f"\n(n={n} > {a.ml_max_n}: ML comparison skipped)")

    os.makedirs("results", exist_ok=True)
    out = f"results/qec_{a.code}_d{a.d}.json"
    with open(out, "w") as f:
        json.dump({"code": a.code, "d": a.d, "n": int(n), "k": int(k), "max_min_weight": int(wmax),
                   "min_weight_histogram": np.bincount(list(wstar.values())).tolist(),
                   "mw_ambiguous": int(ties), "dmw_ambiguous": int(strict_tie)}, f, indent=2)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
