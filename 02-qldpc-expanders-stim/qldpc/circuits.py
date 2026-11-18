"""Circuit-level memory experiments with Stim.

1. surface_code_memory: Stim's built-in rotated surface code, decoded with
   PyMatching (minimum-weight perfect matching). This is the standard
   baseline.

2. css_z_memory_circuit: a simple Z-basis memory experiment for ANY CSS code
   (for example a hypergraph-product code). Only the Z checks are measured
   (they detect X errors). Each Z check uses one ancilla and CNOTs from its
   data qubits. Noise: depolarising noise after each CNOT, data noise at the
   start of each round, flips before measurement.
   This circuit is NOT optimised (no CNOT scheduling, no X checks), so its
   numbers are pessimistic. It is a teaching example.

3. Decoding a general detector error model (DEM) with BP+OSD: we convert the
   DEM to a check matrix (detectors x error mechanisms), an observable matrix
   and a prior vector.
"""
import numpy as np
import pymatching
import stim
from ldpc import BpOsdDecoder


# ---------------------------------------------------------------------------
# 1. Surface code baseline
# ---------------------------------------------------------------------------
def surface_code_memory(distance, rounds, p):
    """Stim's rotated surface code memory experiment with uniform noise p."""
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance, rounds=rounds,
        after_clifford_depolarization=p,
        after_reset_flip_probability=p,
        before_measure_flip_probability=p,
        before_round_data_depolarization=p)


def logical_error_rate_matching(circuit, shots):
    """Sample the circuit and decode with PyMatching. Return the error rate."""
    dem = circuit.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)
    sampler = circuit.compile_detector_sampler()
    dets, obs = sampler.sample(shots, separate_observables=True)
    pred = matcher.decode_batch(dets)
    return float(np.mean(np.any(pred != obs, axis=1)))


# ---------------------------------------------------------------------------
# 2. Generic CSS memory circuit (Z checks only)
# ---------------------------------------------------------------------------
def css_z_memory_circuit(code, rounds, p):
    """Z-basis memory experiment for a CSS code. See module docstring."""
    n, mz = code.n, code.HZ.shape[0]
    data = list(range(n))
    anc = list(range(n, n + mz))
    c = stim.Circuit()
    c.append("R", data + anc)
    for r in range(rounds):
        c.append("DEPOLARIZE1", data, p)             # idle noise on data
        c.append("R", anc)
        for i, row in enumerate(code.HZ):
            for q in np.nonzero(row)[0]:
                c.append("CX", [int(q), anc[i]])     # parity of Z_q into ancilla
                c.append("DEPOLARIZE2", [int(q), anc[i]], p)
        c.append("X_ERROR", anc, p)                  # measurement error
        c.append("M", anc)
        c.append("TICK")
        for i in range(mz):
            if r == 0:
                # Data starts in |0..0>: every Z check is +1 -> deterministic.
                c.append("DETECTOR", [stim.target_rec(-mz + i)])
            else:
                # Compare with the same check in the previous round.
                c.append("DETECTOR", [stim.target_rec(-mz + i), stim.target_rec(-2 * mz + i)])
    c.append("X_ERROR", data, p)
    c.append("M", data)
    # Final detectors: check parity from data measurements vs last ancilla result.
    for i, row in enumerate(code.HZ):
        targets = [stim.target_rec(-n + int(q)) for q in np.nonzero(row)[0]]
        targets.append(stim.target_rec(-n - mz + i))
        c.append("DETECTOR", targets)
    # Logical observables: Z logicals read from the final data measurement.
    for j, row in enumerate(code.LZ):
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-n + int(q)) for q in np.nonzero(row)[0]], j)
    return c


# ---------------------------------------------------------------------------
# 3. BP+OSD on a detector error model
# ---------------------------------------------------------------------------
def dem_to_matrices(dem):
    """Convert a stim.DetectorErrorModel into (H, L, priors).

    H[d, e] = 1 if error mechanism e flips detector d.
    L[o, e] = 1 if error mechanism e flips logical observable o.
    """
    cols, obs_cols, priors = [], [], []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        dets, obs = [], []
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets.append(t.val)
            elif t.is_logical_observable_id():
                obs.append(t.val)
        cols.append(dets)
        obs_cols.append(obs)
        priors.append(inst.args_copy()[0])
    H = np.zeros((dem.num_detectors, len(cols)), dtype=np.uint8)
    L = np.zeros((dem.num_observables, len(cols)), dtype=np.uint8)
    for e, (ds, os_) in enumerate(zip(cols, obs_cols)):
        H[ds, e] = 1
        L[os_, e] = 1
    return H, L, np.array(priors)


def logical_error_rate_bposd(circuit, shots, osd_order=4):
    """Sample the circuit and decode the full DEM with BP+OSD."""
    dem = circuit.detector_error_model(decompose_errors=False)
    H, L, priors = dem_to_matrices(dem)
    decoder = BpOsdDecoder(H, error_channel=list(priors), max_iter=50,
                           bp_method="minimum_sum", ms_scaling_factor=0.75,
                           osd_method="osd_cs", osd_order=osd_order)
    dets, obs = circuit.compile_detector_sampler().sample(shots, separate_observables=True)
    fails = 0
    for d, o in zip(dets.astype(np.uint8), obs.astype(np.uint8)):
        e_hat = decoder.decode(d)
        if ((L @ e_hat) % 2 != o).any():
            fails += 1
    return fails / shots
