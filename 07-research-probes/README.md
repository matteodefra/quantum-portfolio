# Research probes (QuTiP, PennyLane)

## What it does
Four small numerical probes, one per open research direction. Each script runs in seconds with `--quick`
and gives hints for a research question, not proofs.

| File | Library | Research question |
|------|---------|-------------------|
| `peaked_seam_scan.py` | QuTiP | Does a peaked circuit E = C2·C1 show a low-entanglement "seam" that tensor-network attacks can use? |
| `temporal_qsvt.py` | PennyLane | Is QSVT on temporal-graph journey matrices realistic? |
| `triangle_network.py` | PennyLane, autograd | One-round LOCAL with sources on edges: how far is the quantum triangle from classical models? |
| `qec_degenerate_count.py` | NumPy (GF(2)) | How many minimum-weight corrections per syndrome, and when do degenerate MW and ML disagree? |

## 1. Seam scan for peaked circuits
- Toy model: C1 = U U† X(x\*) maps |0⟩ to |x\*⟩, C2 = V V† X(x\*⊕y\*) maps |x\*⟩ to |y\*⟩.
- Braided version on 2n qubits: block B_i = K_i S_i K_{i-1}† with random A–B couplings K_i. The product is still E,
  so the peak stays exact.
- For each block boundary: von Neumann entropy and Schmidt rank (MPS bond dimension) over all contiguous cuts,
  the A|B cut and random bipartitions.
- Quick run (n = 4): plain circuit has S = 0 at the C1/C2 seam (and at the U U† midpoint, the mirror seam).
  Braided circuit: S ≥ 2.8 bits at all interior block boundaries.
- Note: each braided block must be compiled as one unitary, because K_{i-1}† undoes K_{i-1} inside the block.
- To test your own construction, replace `build_C1` and `build_C2`.

## 2. Temporal graphs and QSVT
- Journey matrix M_T = (I + A_T)…(I + A_1): (M_T)_{vu} > 0 if and only if u reaches v by a time-respecting path.
- A product of T block encodings has subnormalization α_T = ∏ ‖I + A_t‖. The script tracks the amplitude ‖M_T‖/α_T.
- Result: the amplitude decreases exponentially in T (≈ 3·10⁻² at T = 15). The naive approach gives no advantage
  over temporal BFS. The time-expanded static graph keeps a bounded norm, but it is the trivial static translation.
- PennyLane `qml.qsvt` check with an odd sign-like polynomial: the circuit block matches numpy SVT to 1e-13.
  Note: `qml.BlockEncode` divides A by max(‖AA†‖∞, ‖A†A‖∞) when this is > 1; the script normalizes A first.

## 3. Triangle network (sources on edges, one round)
- Bell pair on each edge; each node measures in {|01⟩, |10⟩, u|00⟩+v|11⟩, v|00⟩−u|11⟩} (Renou et al. 2019).
- Classical trilocal model with k-valued sources; best fit found by KL minimization (autograd + L-BFGS).
- Result (k = 4, 6 restarts): u² = 1 gives distance 0 (sanity check); u² ∈ [0.8, 0.95] gives TV ≈ 0.015–0.07.
- The search gives only an upper bound on the classical distance. For a proof, use the `inflation` package.
- Link: project 05 (quantum LOCAL simulator).

## 4. Degenerate minimum-weight decoding
- CSS codes from hypergraph products (planar surface code, toric code); you can plug any classical H1, H2.
- Counts N_L(s), the number of minimum-weight errors in each logical class (the #P counting object).
- Result: surface d = 3, ML and degenerate MW disagree on 4/64 syndromes at p = 0.1;
  toric d = 3, on 42/256 syndromes at p = 0.15.
- Link: project 02 (qLDPC codes).

## Run
```bash
pip install -r requirements.txt
pytest -q
python peaked_seam_scan.py --quick
python temporal_qsvt.py --quick
python triangle_network.py --quick
python qec_degenerate_count.py --quick
```
Each script has `--help`. Results go to `results/`.

## References
Gharibyan et al., Heuristic quantum advantage with peaked circuits · Kremer, Dupuis, arXiv:2604.21908 ·
Gilyén, Su, Low, Wiebe, QSVT, STOC 2019 · Renou et al., PRL 123, 140401 (2019) ·
Gu, Wang, Kubica, arXiv:2603.22064.
