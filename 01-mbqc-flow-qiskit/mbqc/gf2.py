"""Linear algebra over GF(2) (the field {0, 1} with XOR as addition).

The gflow algorithm must solve many small linear systems over GF(2).
We use plain numpy arrays of dtype uint8. All values are 0 or 1.
"""
import numpy as np


def gf2_solve(A, b):
    """Solve A x = b over GF(2).

    Parameters
    ----------
    A : array (m, n) with 0/1 entries.
    b : array (m,) with 0/1 entries.

    Returns
    -------
    One solution x (array (n,)) or None if the system has no solution.
    Free variables are set to 0.
    """
    A = np.array(A, dtype=np.uint8) % 2
    b = np.array(b, dtype=np.uint8).reshape(-1) % 2
    m, n = A.shape
    if n == 0:
        # No variables: a solution exists only if b is zero.
        return np.zeros(0, dtype=np.uint8) if not b.any() else None

    # Augmented matrix [A | b]. We do Gauss-Jordan elimination on it.
    M = np.concatenate([A, b.reshape(-1, 1)], axis=1)
    pivot_cols = []
    row = 0
    for col in range(n):
        # Find a row (at or below 'row') with a 1 in this column.
        candidates = np.nonzero(M[row:, col])[0]
        if len(candidates) == 0:
            continue  # no pivot in this column: it is a free variable
        pr = row + candidates[0]
        M[[row, pr]] = M[[pr, row]]          # swap the pivot row up
        # Clear this column in all other rows (XOR is addition in GF(2)).
        for r in np.nonzero(M[:, col])[0]:
            if r != row:
                M[r] ^= M[row]
        pivot_cols.append(col)
        row += 1
        if row == m:
            break

    # Rows below the last pivot have only zeros on the left side.
    # If such a row has a 1 on the right side, the system is inconsistent.
    if M[row:, n].any():
        return None

    x = np.zeros(n, dtype=np.uint8)
    for i, col in enumerate(pivot_cols):
        x[col] = M[i, n]
    return x


def gf2_rank(A):
    """Return the rank of A over GF(2)."""
    M = np.array(A, dtype=np.uint8) % 2
    if M.size == 0:
        return 0
    m, n = M.shape
    rank = 0
    for col in range(n):
        candidates = np.nonzero(M[rank:, col])[0]
        if len(candidates) == 0:
            continue
        pr = rank + candidates[0]
        M[[rank, pr]] = M[[pr, rank]]
        for r in np.nonzero(M[:, col])[0]:
            if r != rank:
                M[r] ^= M[rank]
        rank += 1
        if rank == m:
            break
    return rank
