# qLDPC codes from expander graphs (Stim, PyMatching, ldpc)

## What it does
- Samples random (dv, dc)-biregular Tanner graphs and measures spectral expansion.
- Builds **hypergraph-product (HGP)** CSS codes, with exact distance from the classical codes.
- Simulates:
  - code-capacity noise with a **BP+OSD** decoder;
  - circuit-level memory experiments with **Stim**: the rotated surface code + PyMatching, and a
    generic CSS circuit + BP+OSD on the full detector error model.

Example (basics): HGP [[225, 9, 6]] from a (3,4)-biregular graph on 12 bits.

## Files
| File | Content |
|------|---------|
| `qldpc/gf2.py` | rank, null space, logical operators |
| `qldpc/codes.py` | Tanner graphs, expansion, HGP codes, distances |
| `qldpc/decoding.py` | code-capacity simulation with BP+OSD |
| `qldpc/circuits.py` | Stim circuits, DEM → matrices, decoders |
| `basics.py` | demo (plot in `results/`) |
| `speculative_expansion_vs_performance.py` | research experiment |

## Speculative experiment
Hypothesis: with the same code size and the same distance, a better spectral expander gives a lower
logical error rate under BP+OSD. The script also counts 4-cycles as a competing explanation and
reports Spearman correlations inside each distance class.

## Limits
The generic CSS circuit measures only Z checks and has no CNOT scheduling, so its numbers are
pessimistic. It is a teaching example, not a hardware proposal.

## References
Tillich, Zémor, IEEE TIT 60, 1193 (2014) · Roffe et al., "Decoding across the quantum LDPC code
landscape" (2020) · Gidney, "Stim" (2021).
