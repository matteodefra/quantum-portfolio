# Expander graph states as MBQC resources (PennyLane)

## What it does
- Prepares graph states in PennyLane and checks **entanglement entropy = cut-rank over GF(2)**.
- Compares graph families (path, cycle, grid, cube, random 3-regular) by balanced-cut entanglement.
- Simulates **noisy preparation** (`default.mixed`, depolarising noise after each CZ).
- **Trainable MBQC**: Adam finds the 4 measurement angles of a 5-qubit chain that implement a
  random single-qubit unitary (loss ≈ 1e-15).

## Files
| File | Content |
|------|---------|
| `gstates/core.py` | preparation, entropy, cut-rank, noise, trainable chain |
| `basics.py` | demo (plots in `results/`) |
| `speculative_two_pair_routing.py` | research experiment |

## Speculative experiment
Can Pauli measurements on the other vertices extract **two Bell pairs at the same time**
(a1–b1 and a2–b2)? This is a vertex-minor question, NP-hard in general. The script decides it by
brute force for random targets and compares expanders (random 3-regular, Petersen) with cycles,
grids and trees. Sanity checks in the tests: nested pairs on C6 work, crossing pairs fail,
GHZ never works.

## References
Hein, Eisert, Briegel, PRA 69, 062311 (2004) · Dahlberg, Helsen, Wehner, "How to transform graph
states using single-qubit operations" (2020).
