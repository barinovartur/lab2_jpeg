import math
import numpy as np

# Кэш матриц DCT, чтобы не пересчитывать для каждого блока
_matrix_cache = {}


def split_into_blocks(channel, bs=8):
    # Разбиваем канал на блоки bs×bs; крайние блоки дополняем копией последней строки/столбца
    h, w = channel.shape
    n_rows = (h + bs - 1) // bs
    n_cols = (w + bs - 1) // bs
    out = np.zeros((n_rows, n_cols, bs, bs), dtype=np.float64)
    for i in range(n_rows):
        for j in range(n_cols):
            y0, y1 = i * bs, min((i + 1) * bs, h)
            x0, x1 = j * bs, min((j + 1) * bs, w)
            patch = channel[y0:y1, x0:x1].astype(np.float64)
            block = out[i, j]
            block[:y1 - y0, :x1 - x0] = patch
            if y1 - y0 < bs:
                block[y1 - y0:, :x1 - x0] = patch[-1:, :]
            if x1 - x0 < bs:
                block[:, x1 - x0:] = block[:, x1 - x0 - 1:x1 - x0]
    return out, n_rows, n_cols


def merge_blocks(blocks, h, w):
    # Собираем блоки обратно в изображение и обрезаем до исходного размера
    n_rows, n_cols, bs, _ = blocks.shape
    full = np.zeros((n_rows * bs, n_cols * bs), dtype=np.float64)
    for i in range(n_rows):
        for j in range(n_cols):
            full[i*bs:(i+1)*bs, j*bs:(j+1)*bs] = blocks[i, j]
    return full[:h, :w]


def alpha(k, n):
    # Нормировочный коэффициент DCT: 1/sqrt(N) для нулевой частоты, sqrt(2/N) для остальных
    return math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)


def dct2_naive(block):
    # Наивная O(N^2 * M^2) реализация 2D DCT — для понимания формулы
    b = np.asarray(block, dtype=np.float64)
    n, m = b.shape
    out = np.zeros((n, m))
    for v in range(n):
        for u in range(m):
            s = 0.0
            for y in range(n):
                for x in range(m):
                    s += b[y, x] * math.cos((2*y + 1) * v * math.pi / (2*n)) \
                                 * math.cos((2*x + 1) * u * math.pi / (2*m))
            out[v, u] = alpha(v, n) * alpha(u, m) * s
    return out


def idct2_naive(coeffs):
    # Наивная обратная 2D DCT
    c = np.asarray(coeffs, dtype=np.float64)
    n, m = c.shape
    out = np.zeros((n, m))
    for y in range(n):
        for x in range(m):
            s = 0.0
            for v in range(n):
                for u in range(m):
                    s += alpha(v, n) * alpha(u, m) * c[v, u] \
                         * math.cos((2*y + 1) * v * math.pi / (2*n)) \
                         * math.cos((2*x + 1) * u * math.pi / (2*m))
            out[y, x] = s
    return out


def dct_matrix(n):
    # Строим матрицу D размера n×n: DCT блока = D.T @ block @ D
    if n in _matrix_cache:
        return _matrix_cache[n]
    c = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            cj = math.sqrt(1.0 / n) if j == 0 else math.sqrt(2.0 / n)
            c[i, j] = cj * math.cos((2*i + 1) * j * math.pi / (2*n))
    _matrix_cache[n] = c
    return c


def dct2_matrix(block):
    c = dct_matrix(block.shape[0])
    return c.T @ block @ c


def idct2_matrix(coeffs):
    c = dct_matrix(coeffs.shape[0])
    return c @ coeffs @ c.T


def dct_all_blocks(blocks):
    n_rows, n_cols = blocks.shape[:2]
    out = np.empty_like(blocks)
    for i in range(n_rows):
        for j in range(n_cols):
            out[i, j] = dct2_matrix(blocks[i, j])
    return out


def idct_all_blocks(coeffs):
    n_rows, n_cols = coeffs.shape[:2]
    out = np.empty_like(coeffs)
    for i in range(n_rows):
        for j in range(n_cols):
            out[i, j] = idct2_matrix(coeffs[i, j])
    return out
