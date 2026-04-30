import numpy as np


def linear_interp(x1, x2, y1, y2, x):
    # линейная интерполяция между двумя точками
    return y1 + (y2 - y1) * (x - x1) / (x2 - x1)


def linear_spline(xs, ys, x):
    # линейный сплайн: находим нужный отрезок и интерполируем
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            return linear_interp(xs[i], xs[i + 1], ys[i], ys[i + 1], x)


def bilinear_interp(x1, x2, y1, y2, z11, z12, z21, z22, x, y):
    # билинейная интерполяция: сначала по x, потом по y
    fy1 = linear_interp(x1, x2, z11, z21, x)
    fy2 = linear_interp(x1, x2, z12, z22, x)
    return linear_interp(y1, y2, fy1, fy2, y)


def downsample_2x(img):
    # субдискретизация 2×: берём каждый второй пиксель
    return img[::2, ::2].copy()


def upsample_2x(img):
    # апсемпл 2× методом ближайшего соседа
    return np.repeat(np.repeat(img, 2, axis=0), 2, axis=1)


def resize(img, new_h, new_w):
    if img.ndim == 2:
        return _resize_channel(img, new_h, new_w)
    return np.stack([_resize_channel(img[..., k], new_h, new_w)
                     for k in range(img.shape[2])], axis=-1)


def _resize_channel(ch, new_h, new_w):
    # билинейное масштабирование одного канала
    h, w = ch.shape
    if h == new_h and w == new_w:
        return ch.copy()

    ys = np.linspace(0, h - 1, new_h)
    xs = np.linspace(0, w - 1, new_w)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    dy = (ys - y0)[:, None]
    dx = (xs - x0)[None, :]

    src = ch.astype(np.float64)
    a = src[y0[:, None], x0[None, :]]
    b = src[y0[:, None], x1[None, :]]
    c = src[y1[:, None], x0[None, :]]
    d = src[y1[:, None], x1[None, :]]
    out = a*(1-dx)*(1-dy) + b*dx*(1-dy) + c*(1-dx)*dy + d*dx*dy
    return np.clip(out.round(), 0, 255).astype(np.uint8)
