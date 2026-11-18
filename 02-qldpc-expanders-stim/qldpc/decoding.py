"""Code-capacity simulation with a BP+OSD decoder (package 'ldpc', v2 API).

Code-capacity noise: every qubit gets a Z error with probability p, the
syndrome is measured perfectly. We decode Z errors with the X checks.
(X errors and Z checks are the same problem with HX and HZ swapped.)

Failure test: the residual r = error + correction has zero syndrome. It is
a logical error iff it anticommutes with some X logical, i.e. LX r != 0.
"""
import numpy as np
from ldpc import BpOsdDecoder


def make_bposd(H, p, osd_order=4):
    """BP+OSD decoder for parity-check matrix H and bit-flip probability p."""
    return BpOsdDecoder(H, error_rate=float(p), max_iter=max(H.shape[1] // 2, 30),
                        bp_method="minimum_sum", ms_scaling_factor=0.75,
                        osd_method="osd_cs", osd_order=osd_order)


def code_capacity_logical_error_rate(code, p, shots, rng):
    """Return (logical error rate, number of failures) for Z noise of strength p."""
    decoder = make_bposd(code.HX, p)
    failures = 0
    for _ in range(shots):
        error = (rng.random(code.n) < p).astype(np.uint8)
        syndrome = (code.HX @ error) % 2
        correction = decoder.decode(syndrome)
        residual = (error + correction) % 2
        if ((code.LX @ residual) % 2).any():
            failures += 1
    return failures / shots, failures
