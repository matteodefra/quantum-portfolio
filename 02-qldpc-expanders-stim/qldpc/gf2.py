"""Linear algebra over GF(2) with numpy (uint8 arrays, values 0/1)."""
import numpy as np


def rref(A):
    """Reduced row echelon form over GF(2).

    Returns (R, pivots): R is the reduced matrix, pivots is the list of pivot
    columns. Row operations are XORs of rows.
    """
    R = np.array(A, dtype=np.uint8) % 2
    m, n = R.shape
    pivots, row = [], 0
    for col in range(n):
        if row == m:
            break
        nz = np.nonzero(R[row:, col])[0]
        if len(nz) == 0:
            continue
        pr = row + nz[0]
        R[[row, pr]] = R[[pr, row]]
        others = np.nonzero(R[:, col])[0]
        others = others[others != row]
        R[others] ^= R[row]                 # clear the column everywhere else
        pivots.append(col)
        row += 1
    return R, pivots


def rank(A):
    """Rank over GF(2)."""
    A = np.asarray(A)
    if A.size == 0:
        return 0
    return len(rref(A)[1])


def nullspace(A):
    """Basis (as rows) of {x : A x = 0} over GF(2)."""
    A = np.asarray(A, dtype=np.uint8)
    n = A.shape[1]
    R, pivots = rref(A)
    free = [c for c in range(n) if c not in pivots]
    basis = []
    for f in free:
        x = np.zeros(n, dtype=np.uint8)
        x[f] = 1
        # Each pivot variable equals the sum of the free variables in its row.
        for i, p in enumerate(pivots):
            x[p] = R[i, f]
        basis.append(x)
    return np.array(basis, dtype=np.uint8).reshape(len(basis), n)


def independent_extension(base, candidates):
    """Pick rows of 'candidates' that are independent of rowspace(base) and of
    each other. Used to find logical operators: ker(H) modulo rowspace(S)."""
    chosen = []
    current = np.array(base, dtype=np.uint8).reshape(-1, candidates.shape[1])
    r = rank(current)
    for c in candidates:
        trial = np.vstack([current, c])
        if rank(trial) > r:
            current, r = trial, r + 1
            chosen.append(c)
    return np.array(chosen, dtype=np.uint8).reshape(len(chosen), candidates.shape[1])
