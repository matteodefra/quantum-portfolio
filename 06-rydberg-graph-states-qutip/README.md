# Rydberg-atom graph states (QuTiP)

## What it does
- 3-level atoms (|0⟩, |1⟩, |r⟩), Rydberg blockade V, Rydberg decay and dephasing (Lindblad, `mesolve`).
- **Jaksch CZ gate** (π – 2π – π). It gives (Z⊗Z)·CZ; a free Z frame correction gives the graph state.
- Basics: CZ fidelity vs V/Ω and vs decay rate; 4-atom graph states (path, star, cycle, K4).

## Files
| File | Content |
|------|---------|
| `rydberg/model.py` | Hamiltonian, noise, pulses, CZ, ideal states, local Cliffords |
| `basics.py` | demo (plot in `results/`) |
| `speculative_lc_cheaper_preparation.py` | research experiment |

## Speculative experiment
Use LC orbits (project 03) to prepare a graph state with fewer CZ gates.
For the target K4 (GHZ class):
- direct preparation, 6 CZ: F = 0.921;
- star (3 CZ) + local complementation: F = 0.960.

The simple model F ≈ F_cz^|E| matches the simulation within 0.002. The script extrapolates it to
100 atoms and asks: if expander graph states are LC-rigid, they get no such saving.

## Typical parameters
Ω = 2π × 1 MHz, V = 50 Ω, Rydberg lifetime 100 µs. Change them in `RydbergArray(...)`.
You can add a Pulser version of the CZ gate (PASQAL's pulse-level library) as an extension.

## Reference
Jaksch et al., PRL 85, 2208 (2000) · Saffman, Walker, Mølmer, RMP 82, 2313 (2010).
