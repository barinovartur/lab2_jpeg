import numpy as np

# Матрица прямого преобразования RGB -> YCbCr (формулы JFIF)
_FWD = np.array([
    [ 0.299,     0.587,     0.114    ],
    [-0.168736, -0.331264,  0.5      ],
    [ 0.5,      -0.418688, -0.081312 ],
], dtype=np.float64)

# Обратная матрица YCbCr -> RGB
_INV = np.array([
    [1.0,  0.0,       1.402    ],
    [1.0, -0.344136, -0.714136 ],
    [1.0,  1.772,     0.0      ],
], dtype=np.float64)


def rgb_to_ycbcr(img_rgb):
    x = img_rgb.astype(np.float64)
    y = x @ _FWD.T
    y[..., 1] += 128.0  # Cb и Cr сдвигаем в [0, 255]
    y[..., 2] += 128.0
    return np.clip(y, 0, 255).round().astype(np.uint8)


def ycbcr_to_rgb(img_ycc):
    x = img_ycc.astype(np.float64)
    x[..., 1] -= 128.0
    x[..., 2] -= 128.0
    r = x @ _INV.T
    return np.clip(r, 0, 255).round().astype(np.uint8)
