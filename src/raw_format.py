import struct
import numpy as np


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
    elif img.ndim == 3 and img.shape[2] == 3:
        h, w = img.shape[:2]
        kind = TYPE_COLOR
        body = img.astype(np.uint8).tobytes()
    else:
        raise ValueError("expected 2D or HxWx3 image")

    header = MAGIC + struct.pack(">BHH", kind, h, w)
    return header + body


def read_raw(data):
    if data[:4] != MAGIC:
        raise ValueError("not a .raw file (bad magic)")
    kind, h, w = struct.unpack(">BHH", data[4:9])
    body = data[9:]
    if kind == TYPE_COLOR:
        expected = 3 * h * w
        if len(body) != expected:
            raise ValueError("body size mismatch")
        return np.frombuffer(body, dtype=np.uint8).reshape(h, w, 3).copy()
    expected = h * w
    if len(body) != expected:
        raise ValueError("body size mismatch")
    return np.frombuffer(body, dtype=np.uint8).reshape(h, w).copy()
