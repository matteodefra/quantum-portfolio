"""Basics demo: expander graphs -> hypergraph-product qLDPC codes -> simulation.

Run:  python basics.py  (about 1-2 minutes)

Steps
1. Sample a random (3,4)-biregular Tanner graph and measure its expansion.
2. Build the hypergraph-product (HGP) code and print [[n, k]].
3. Code-capacity noise: logical error rate with BP+OSD (plot saved).
4. Circuit-level noise with Stim:
     - surface code (d = 3, 5) + PyMatching (the standard baseline),
     - HGP code with a simple Z-check circuit + BP+OSD.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qldpc.circuits import (css_z_memory_circuit, logical_error_rate_bposd,
                            logical_error_rate_matching, surface_code_memory)
from qldpc.codes import (classical_distance, hgp_distance, hypergraph_product,
                         sample_good_tanner, repetition_code, spectral_expansion)
from qldpc.decoding import code_capacity_logical_error_rate

rng = np.random.default_rng(42)


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


# ---------------------------------------------------------------- 1. expander
section("1. Random (3,4)-biregular Tanner graph, 12 bits (best of 40 samples)")
H = sample_good_tanner(12, 3, 4, rng, tries=40)
ratio, s2, bound = spectral_expansion(H)
print(f"H shape = {H.shape}, sigma2/sigma1 = {ratio:.3f}, "
      f"sigma2 = {s2:.3f}, Ramanujan value = {bound:.3f}")

# ---------------------------------------------------------------- 2. HGP code
section("2. Hypergraph product codes")
print(f"classical code ker(H): length 12, distance {classical_distance(H)}")
hgp = hypergraph_product(H, H)
surf = hypergraph_product(repetition_code(5), repetition_code(5))
for name, code, d in [("HGP(expander)", hgp, hgp_distance(H, H)),
                      ("HGP(rep5) = surface d=5", surf,
                       hgp_distance(repetition_code(5), repetition_code(5)))]:
    print(f"{name:26s}: [[n={code.n}, k={code.k}, d={d}]], rate = {code.k / code.n:.3f}")

# ---------------------------------------------------------------- 3. code capacity
section("3. Code-capacity noise (Z errors), BP+OSD decoder")
ps = [0.02, 0.04, 0.06, 0.08, 0.10]
shots = 400
curves = {}
for name, code in [("HGP(expander)", hgp), ("surface d=5", surf)]:
    curves[name] = []
    for p in ps:
        ler, _ = code_capacity_logical_error_rate(code, p, shots, rng)
        curves[name].append(ler)
        print(f"{name:14s} p = {p:.2f}  logical error rate = {ler:.4f}")
plt.figure(figsize=(5, 4))
for name, y in curves.items():
    plt.plot(ps, y, "o-", label=name)
plt.xlabel("physical error rate p")
plt.ylabel("logical error rate (any logical)")
plt.yscale("log")
plt.legend()
plt.title("Code capacity, BP+OSD")
plt.tight_layout()
plt.savefig("results/code_capacity.png", dpi=150)
print("Plot saved to results/code_capacity.png")
print("Note: HGP(expander) protects k logicals at once; per-logical rates differ.")

# ---------------------------------------------------------------- 4. circuit level
section("4. Circuit-level noise with Stim")
for d in (3, 5):
    for p in (0.002, 0.005):
        ler = logical_error_rate_matching(surface_code_memory(d, d, p), shots=20000)
        print(f"surface code d={d}, rounds={d}, p={p}: logical error rate = {ler:.5f}")

small_hgp = hypergraph_product(repetition_code(3), repetition_code(3))
for code, name in [(small_hgp, "HGP(rep3)"), (hgp, "HGP(expander)")]:
    for p in (0.001, 0.003):
        circ = css_z_memory_circuit(code, rounds=3, p=p)
        ler = logical_error_rate_bposd(circ, shots=200)
        print(f"{name:14s} [[{code.n},{code.k}]], 3 rounds, p={p}: "
              f"logical error rate (any of k) = {ler:.3f}")
