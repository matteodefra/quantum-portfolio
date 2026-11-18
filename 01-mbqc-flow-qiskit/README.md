# MBQC patterns, gflow and Pauli flow (Qiskit)

## What it does
- Finds a **gflow** for an open graph with the Mhalla–Perdrix layer algorithm (linear algebra over GF(2)).
- Builds the measurement pattern as a Qiskit circuit in two ways:
  - **deferred measurement**: no mid-circuit measurements, exact check with `Statevector`;
  - **dynamic circuit**: mid-circuit measurements and `if_test` corrections, run on `AerSimulator`.
- Gives a numpy reference (`branch_maps`) that computes the map of every measurement branch.

## Files
| File | Content |
|------|---------|
| `mbqc/gf2.py` | GF(2) solver and rank |
| `mbqc/open_graph.py` | open graphs, odd neighbourhood, example graphs |
| `mbqc/flow.py` | gflow search and check |
| `mbqc/pattern.py` | Qiskit circuits, branch maps, determinism tests |
| `mbqc/pauli_flow.py` | brute-force Pauli flow (small graphs) |
| `basics.py` | demo |
| `speculative_pauli_determinism.py` | research experiment |

## Speculative experiment
For small random open graphs with no XY-gflow:
1. How many vertices can keep a generic angle if the others are Pauli measurements?
2. For all-Pauli measurements: does fixed-basis determinism ever happen **without** a Pauli flow?
   Such cases would be candidates for new flow notions.

Result of the quick run (n ≤ 6): no such case. Pauli flow ⇒ determinism held in every case (theory check).

## Exercise to extend
Add Pauli-flow corrections to `deferred_pattern_circuit` (corrections on earlier X/Y-measured
vertices need "signal shifting") and test generic angles.

## References
Browne, Kashefi, Mhalla, Perdrix, NJP 9, 250 (2007), quant-ph/0702212 ·
Mhalla, Perdrix, ICALP 2008 · Simmons, "Relating measurement patterns to circuits via Pauli flow" (2021).
