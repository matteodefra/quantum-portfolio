"""
SPECULATIVE PROBE: seam scan for peaked circuits (plain E = C2*C1 vs braided 2n-qubit version)

Question: does the gate list show a time-cut where the state has low entanglement
(the "seam" that tensor-network attacks look for)?

For each time-cut t (end of block t) and each spatial cut, we compute:
  - von Neumann entropy S (bits) of the state after block t
  - Schmidt rank chi (= MPS bond dimension needed at tolerance EPS)
Cuts = all contiguous cuts of the 2n-qubit chain + the A|B cut + some random bipartitions.

Seam detector: mean (and max) over cuts of S(t). An interior dip to ~0 means the
state is (close to) a product state at that time -> a time-cut an attacker can use.
(The min over cuts is not useful: at the start, untouched qubits give S = 0.)

Toy model (replace build_C1 / build_C2 with your own gate lists):
  C1 = U U^dag X(x*)          on register A  -> |0> to |x*>
  C2 = V V^dag X(x* xor y*)   on register A  -> |x*> to |y*>
Braided version: split C1 and C2 into segments S_1..S_m, and replace S_i with the block
  B_i = K_i S_i K_{i-1}^dag     (time order: K_{i-1}^dag, then S_i, then K_i; K_0 = K_m = I)
K_i = random A-B coupling circuit. The product is still E (so the peak is exact),
and the state after block i is K_i S_i...S_1|0>, not a product state.
IMPORTANT: inside a block, K_{i-1}^dag undoes K_{i-1}, so each block must be compiled
as ONE unitary (re-synthesized) in a real construction. For this reason we only
take snapshots at block boundaries (for both plain and braided).

Requires: qutip, numpy, matplotlib
Run:      python peaked_seam_scan.py --quick          (n = 4, seconds)
          python peaked_seam_scan.py --n 6 --depth 4 --seg 4
"""
import argparse
import json
import os
import numpy as np
import qutip as qt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPS = 1e-10


# ---------------------------------------------------------------- simulator
def apply_gate(psi, U, wires, nq):
    """Apply a k-qubit matrix U to state psi (shape (2,)*nq) on `wires`."""
    k = len(wires)
    Ut = U.reshape((2,) * (2 * k))
    psi = np.tensordot(Ut, psi, axes=(list(range(k, 2 * k)), list(wires)))
    return np.moveaxis(psi, list(range(k)), list(wires))


def run_blocks(blocks, nq):
    """Simulate a list of blocks (each a gate list); snapshot after each block."""
    psi = np.zeros((2,) * nq, dtype=complex)
    psi[(0,) * nq] = 1.0
    snaps = [psi.reshape(-1).copy()]
    for blk in blocks:
        for U, w in blk:
            psi = apply_gate(psi, U, w, nq)
        snaps.append(psi.reshape(-1).copy())
    return snaps


# ---------------------------------------------------------------- gates
X = np.array([[0, 1], [1, 0]], dtype=complex)


def haar2(rng):
    return qt.rand_unitary(4, seed=int(rng.integers(2**31))).full()


def brick(wires, depth, rng):
    ops = []
    for d in range(depth):
        for i in range(d % 2, len(wires) - 1, 2):
            ops.append((haar2(rng), (wires[i], wires[i + 1])))
    return ops


def inverse(ops):
    return [(U.conj().T, w) for U, w in reversed(ops)]


def x_layer(bits, wires):
    return [(X, (w,)) for b, w in zip(bits, wires) if b]


def coupling(A, B, depth, rng):
    """Random A-B coupling circuit: random pairs (a,b) + brick on A and on B."""
    ops = []
    for _ in range(depth):
        perm = rng.permutation(B)
        ops += [(haar2(rng), (a, b)) for a, b in zip(A, perm)]
        ops += brick(A, 1, rng) + brick(B, 1, rng)
    return ops


# ---------------------------------------------------------------- constructions
def build_C1(A, xstar, depth, rng):          # replace with your C1
    U = brick(A, depth, rng)
    return U + inverse(U) + x_layer(xstar, A)


def build_C2(A, xstar, ystar, depth, rng):   # replace with your C2
    V = brick(A, depth, rng)
    return V + inverse(V) + x_layer(xstar ^ ystar, A)


def chunks(ops, seg):
    return [ops[i:i + seg] for i in range(0, len(ops), seg)]


def braid(segs, A, B, kdepth, rng):
    Ks = [[]] + [coupling(A, B, kdepth, rng) for _ in range(len(segs) - 1)] + [[]]
    return [inverse(Ks[i]) + S + Ks[i + 1] for i, S in enumerate(segs)]


# ---------------------------------------------------------------- metrics
def contiguous_cut(psi, k, nq):
    s = np.linalg.svd(psi.reshape(2**k, 2**(nq - k)), compute_uv=False)
    p = s[s > EPS] ** 2
    return float(-(p * np.log2(p)).sum()), int((s > np.sqrt(EPS)).sum())


def bipartition_entropy(psi, keep, nq):
    rho = qt.Qobj(psi, dims=[[2] * nq, [1] * nq]).ptrace(list(keep))
    return float(qt.entropy_vn(rho, base=2))


def scan(snaps, nq, bipartitions):
    S_cont = np.array([[contiguous_cut(p, k, nq)[0] for k in range(1, nq)] for p in snaps])
    chi = np.array([[contiguous_cut(p, k, nq)[1] for k in range(1, nq)] for p in snaps])
    S_bip = np.array([[bipartition_entropy(p, b, nq) for b in bipartitions] for p in snaps])
    S_all = np.clip(np.hstack([S_cont, S_bip]), 0, None)
    return S_cont, chi, S_bip, S_all.mean(axis=1), S_all.max(axis=1)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6, help="qubits per register (total 2n)")
    ap.add_argument("--depth", type=int, default=4, help="brick depth of U and V")
    ap.add_argument("--seg", type=int, default=4, help="gates per segment / block")
    ap.add_argument("--kdepth", type=int, default=2, help="depth of each coupling K_i")
    ap.add_argument("--nbip", type=int, default=6, help="number of random bipartitions")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.n, a.depth = 4, 3
    os.makedirs("results", exist_ok=True)

    rng = np.random.default_rng(a.seed)
    n, nq = a.n, 2 * a.n
    A, B = list(range(n)), list(range(n, nq))
    xstar, ystar = rng.integers(0, 2, n), rng.integers(0, 2, n)

    C1 = build_C1(A, xstar, a.depth, rng)
    C2 = build_C2(A, xstar, ystar, a.depth, rng)
    plain = chunks(C1, a.seg) + chunks(C2, a.seg)      # seam = a block boundary
    seam = len(chunks(C1, a.seg))
    braided = braid(plain, A, B, a.kdepth, rng)

    bips = [tuple(A)] + [tuple(sorted(rng.choice(nq, n, replace=False))) for _ in range(a.nbip)]

    target = np.zeros(2**nq); target[int("".join(map(str, ystar)) + "0" * n, 2)] = 1
    results, summary = {}, {}
    for name, ops in [("plain", plain), ("braided", braided)]:
        snaps = run_blocks(ops, nq)
        peak = abs(snaps[-1] @ target) ** 2
        S_cont, chi, S_bip, Smean, Smax = scan(snaps, nq, bips)
        results[name] = (S_cont, chi, Smean)
        inner = Smax[1:-1]                         # interior block boundaries
        summary[name] = {"peak_prob": float(peak), "interior_min_maxcut_S": float(inner.min()),
                         "max_chi": int(chi.max())}
        ngates = sum(len(b) for b in ops)
        print(f"[{name:8s}] blocks={len(ops):3d} gates={ngates:4d}  peak prob={peak:.6f}  "
              f"interior min_t (max over cuts S) = {inner.min():.3f} bits at t={1 + inner.argmin()}  "
              f"| max chi = {chi.max()}")

    print(f"\nPlain: at the seam t={seam} (end of C1), mean-cut S = {results['plain'][2][seam]:.3f} bits")
    print("Braided: an interior value ~0 would mean a seam is still visible somewhere.")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for name, (S_cont, chi, Smean) in results.items():
        ax[0].plot(np.arange(len(Smean)) / (len(Smean) - 1), Smean, label=name)
    ax[0].axvline(seam / len(plain), ls="--", c="k", lw=0.8)
    ax[0].set(xlabel="block index t / #blocks", ylabel="mean over cuts S (bits)", title="seam detector")
    ax[0].legend()
    for i, name in enumerate(["plain", "braided"]):
        im = ax[1 + i].imshow(results[name][0].T, aspect="auto", origin="lower", cmap="viridis")
        ax[1 + i].set(xlabel="block index t", ylabel="contiguous cut k", title=f"S(t,k) {name}")
        fig.colorbar(im, ax=ax[1 + i])
    fig.tight_layout()
    fig.savefig("results/seam_scan.png", dpi=130)
    with open("results/seam_scan.json", "w") as f:
        json.dump({"args": vars(a), "seam_block": seam, **summary}, f, indent=2)
    print("Saved results/seam_scan.png and results/seam_scan.json")


if __name__ == "__main__":
    main()
