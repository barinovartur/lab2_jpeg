import struct
import numpy as np

# формат: MAGIC(4) + тип(1) + высота(2) + ширина(2) + байты пикселей
MAGIC = b"BARI"

TYPE_BW = 0
TYPE_GRAY = 1
TYPE_COLOR = 2


def write_raw(img):
    if img.ndim == 2:
        h, w = img.shape
        unique = np.unique(img)
        kind = TYPE_BW if (unique.size <= 2 and set(unique.tolist()) <= {0, 255}) else TYPE_GRAY
        body = img.astype(np.uint8).tobytes()
    else:
        h, w = img.shape[:2]
        kind = TYPE_COLOR
        body = img.astype(np.uint8).tobytes()

    header = MAGIC + struct.pack(">BHH", kind, h, w)
    return header + body


def read_raw(data):
    kind, h, w = struct.unpack(">BHH", data[4:9])
    body = data[9:]
    if kind == TYPE_COLOR:
        return np.frombuffer(body, dtype=np.uint8).reshape(h, w, 3).copy()
    return np.frombuffer(body, dtype=np.uint8).reshape(h, w).copy()
