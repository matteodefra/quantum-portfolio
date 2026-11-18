# Quantum LOCAL model simulator (Cirq)

## What it does
- Simulates **r-round quantum LOCAL algorithms** on any graph: each node has one port qubit per edge
  and private memory qubits. A round = a local unitary on each node, then a SWAP of port qubits on each edge.
- The protocol is a list of gate specs. Cirq builds the circuit from it, and a small **autograd** simulator
  (`fast_sim.py`) runs the same specs to give exact gradients. A test checks that the two simulators agree.
- Basics: light-cone check (nodes at distance > r have no influence), and sampling of output correlations.

## Files
| File | Content |
|------|---------|
| `qlocal/network.py` | network model, Cirq circuits, sampling, CHSH tool |
| `qlocal/fast_sim.py` | differentiable simulator |
| `basics.py` | demo |
| `speculative_chsh_separation.py` | research experiment |

## Speculative experiment: a quantum vs classical separation
Path of d edges, private input bits at the two endpoints, r rounds.
- Classical LOCAL, d > r: local hidden variable model ⇒ CHSH ≤ 2.
- Quantum LOCAL, d ≤ 2r: the light cones overlap.

The optimizer does not know the strategy. Result of the quick run:

| d | r | window r < d ≤ 2r | best quantum CHSH |
|---|---|---|---|
| 2 | 0 | no | 2.000 |
| 2 | 1 | yes | 2.828 |
| 3 | 1 | no | 2.000 |
| 3 | 2 | yes | 2.828 |

Note: the optimizer uses the smooth surrogate ‖T‖²_F, because CHSH = 2 is a flat plateau.

**Open extension**: a task on a whole network (for example a constraint on every edge of a cycle)
where the classical bound is not known in closed form.

## Reference
Gavoille, Kosowski, Markiewicz, "What can be observed locally?", DISC 2009.
