# Local complementation orbits of graph states (Qiskit)

## What it does
- Local complementation (LC) on bitmask graphs and a breadth-first search over the LC orbit.
- Qiskit check of the local Clifford unitary: `RX(π/2)` on v and `S†` on N(v) map |G⟩ to |G * v⟩.
- **Stabilizer state → graph state**: any stabilizer state becomes an LC-equivalent graph
  (Van den Nest, Dehaene, De Moor 2004).
- Code states as graphs. Results: [[5,1,3]] |0⟩ ~ 5-cycle; [[4,2,2]] |00⟩ ~ GHZ;
  Steane |0⟩ has the same orbit size (532) as the cube Q3.

## Files
| File | Content |
|------|---------|
| `lcorbits/graphs.py` | LC, orbits, orbit statistics, LC sequences |
| `lcorbits/states.py` | Qiskit graph states, LC unitaries, stabilizer → graph |
| `basics.py` | demo (figure in `results/`) |
| `speculative_lc_rigidity.py` | research experiment |

## Speculative experiment
Are expander graph states **LC-rigid**? The script compares, for each graph family, the number of edges
with the minimum number of edges in the orbit. It also prints the minimum balanced cut-rank (an LC
invariant). Run with n = 8 to see 3-regular expanders that LC cannot sparsify, while grids can be sparsified.

## Extension
Replace the labelled-orbit BFS with Bouchet's polynomial LC-equivalence test, or with a
canonical-form search, to reach n ≥ 12.
