import numpy as np


def zigzag_order(n, m):
    out = []
    for d in range(n + m - 1):
        i_min = max(0, d - m + 1)
        i_max = min(d, n - 1)
        diag = [(i, d - i) for i in range(i_min, i_max + 1)]
        if d % 2 == 0:
            diag.reverse()
        out.extend(diag)
    return out


def zigzag(block):
    n, m = block.shape
    return np.array([block[i, j] for (i, j) in zigzag_order(n, m)], dtype=block.dtype)


def inverse_zigzag(seq, n, m):
    out = np.zeros((n, m), dtype=np.asarray(seq).dtype)
    for k, (i, j) in enumerate(zigzag_order(n, m)):
        out[i, j] = seq[k]
    return out
