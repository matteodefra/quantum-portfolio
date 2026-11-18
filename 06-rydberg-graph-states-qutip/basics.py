"""Basics demo: Rydberg-blockade CZ gates and graph states with QuTiP.

Run:  python basics.py  (about 1 minute)

Steps
1. CZ fidelity vs blockade strength V / Omega (no decoherence).
2. CZ fidelity vs Rydberg decay rate (fixed strong blockade).
3. 4-atom graph states (path, star, cycle, complete graph) with realistic
   noise: fidelity, number of CZ gates and total gate time.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from rydberg.model import RydbergArray, fidelity, graph_state, z_frame

TWO_PI = 2 * np.pi
OMEGA = TWO_PI * 1.0        # 1 MHz Rabi frequency
EDGE = nx.Graph([(0, 1)])


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def graph_fidelity(arr, G):
    """Prepare G, undo the Jaksch Z frame, return fidelity with |G>."""
    n = arr.n
    rho = arr.prepare_graph(G)
    U = z_frame(G, n)
    return fidelity(U * rho * U.dag(), graph_state(G, n))


# ---------------------------------------------------------------- 1
section("1. CZ fidelity vs blockade strength (no decoherence)")
ratios = [5, 10, 20, 50, 100]
f_v = []
for k in ratios:
    f = graph_fidelity(RydbergArray(2, omega=OMEGA, V=k * OMEGA), EDGE)
    f_v.append(f)
    print(f"V / Omega = {k:4d}: fidelity = {f:.6f}   infidelity = {1 - f:.2e}")

# ---------------------------------------------------------------- 2
section("2. CZ fidelity vs Rydberg decay rate (V = 50 Omega)")
gammas = [0.0, 0.005, 0.01, 0.02, 0.05]       # 1 / microsecond
f_g = []
for g in gammas:
    f = graph_fidelity(RydbergArray(2, omega=OMEGA, V=50 * OMEGA, gamma_r=g), EDGE)
    f_g.append(f)
    life = "inf" if g == 0 else f"{1 / g:.0f} us"
    print(f"gamma_r = {g:.3f}/us (lifetime {life:>7s}): fidelity = {f:.5f}")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
ax[0].loglog(ratios, [1 - f for f in f_v], "o-")
ax[0].set_xlabel("V / Omega")
ax[0].set_ylabel("CZ infidelity")
ax[0].set_title("Finite blockade")
ax[1].plot(gammas, f_g, "o-")
ax[1].set_xlabel("Rydberg decay rate (1/us)")
ax[1].set_ylabel("CZ fidelity")
ax[1].set_title("Rydberg decay")
fig.tight_layout()
fig.savefig("results/cz_fidelity.png", dpi=150)
print("Plot saved to results/cz_fidelity.png")

# ---------------------------------------------------------------- 3
section("3. Four-atom graph states, V = 50 Omega, gamma_r = gamma_phi = 0.01/us")
gate_time = 4 * np.pi / OMEGA                  # pi + 2 pi + pi pulses
for name, G in {"path P4": nx.path_graph(4), "star S4": nx.star_graph(3),
                "cycle C4": nx.cycle_graph(4), "complete K4": nx.complete_graph(4)}.items():
    arr = RydbergArray(4, omega=OMEGA, V=50 * OMEGA, gamma_r=0.01, gamma_phi=0.01)
    f = graph_fidelity(arr, G)
    print(f"{name:12s}: CZ gates = {G.number_of_edges()}, "
          f"time = {G.number_of_edges() * gate_time:4.1f} us, fidelity = {f:.4f}")
print("Note: star S4 and complete K4 are LC-equivalent (GHZ class).")
print("speculative_lc_cheaper_preparation.py uses this fact.")
