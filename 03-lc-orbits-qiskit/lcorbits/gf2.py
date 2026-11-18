"""GF(2) helpers: row reduction with a companion matrix, and inversion."""
import numpy as np


def rref_with(A, B):
    """Row-reduce A over GF(2) and apply the SAME row operations to B.
    Returns (A', B', pivot_columns)."""
    A = np.array(A, dtype=np.uint8) % 2
    B = np.array(B, dtype=np.uint8) % 2
    m, n = A.shape
    pivots, row = [], 0
    for col in range(n):
        if row == m:
            break
        nz = np.nonzero(A[row:, col])[0]
        if len(nz) == 0:
            continue
        pr = row + nz[0]
        A[[row, pr]] = A[[pr, row]]
        B[[row, pr]] = B[[pr, row]]
        for r in np.nonzero(A[:, col])[0]:
            if r != row:
                A[r] ^= A[row]
                B[r] ^= B[row]
        pivots.append(col)
        row += 1
    return A, B, pivots
