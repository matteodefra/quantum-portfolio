# Quantum portfolio: graph states, MBQC, qLDPC codes and distributed quantum computing

Seven small, tested projects. Each project uses one main library and connects to a research
direction: measurement-based quantum computation (MBQC), expander graphs and qLDPC codes,
local complementation (LC) of graph states, and quantum vs classical separations in the
LOCAL model of distributed computing. Project 07 adds probes for peaked circuits, temporal graphs
and QEC decoding complexity.

| # | Project | Library | Basics | Speculative research |
|---|---------|---------|--------|----------------------|
| 01 | [MBQC + flow](01-mbqc-flow-qiskit) | Qiskit, Aer | gflow finder, deferred and dynamic MBQC circuits | Pauli flow vs fixed-basis determinism |
| 02 | [qLDPC from expanders](02-qldpc-expanders-stim) | Stim, PyMatching, ldpc | hypergraph-product codes, BP+OSD, surface-code baseline | does expansion predict decoder performance? |
| 03 | [LC orbits](03-lc-orbits-qiskit) | Qiskit | LC orbits, stabilizer state → graph, code states | are expander graph states LC-rigid? |
| 04 | [Expander graph states](04-expander-graph-states-pennylane) | PennyLane | cut entropy, noise, trainable MBQC angles | routing two Bell pairs with Pauli measurements |
| 05 | [Quantum LOCAL](05-quantum-local-cirq) | Cirq, autograd | network simulator, light cone, sampling | CHSH separation found by optimisation |
| 06 | [Rydberg graph states](06-rydberg-graph-states-qutip) | QuTiP | Jaksch CZ gate with noise, graph states | LC orbits make preparation cheaper |
| 07 | [Research probes](07-research-probes) | QuTiP, PennyLane | seam scan, QSVT check, triangle network, MW counting | peaked-circuit seams, temporal QSVT cost, trilocal gap, degenerate vs ML decoding |

## How to use

Each folder is self-contained (you can publish each one as its own repository).

```bash
cd 01-mbqc-flow-qiskit
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                       # tests
python basics.py                # basics demo
python speculative_*.py --quick # speculative experiment, small version
                                # (07: python <probe>.py --quick)
```

Results (plots, JSON, circuit drawings) go to `results/`.

## Note on the speculative scripts

The speculative scripts are exploration tools. They use small sizes and brute force.
Their output gives hints and candidate examples, not proofs.
