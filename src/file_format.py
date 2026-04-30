import struct
import numpy as np

# формат .myjpg: MAGIC(4) + версия(1) + ширина(2) + высота(2) + субдискр.(1) + quality(1)
#                + qluma(64) + qchroma(64) = 136 байт заголовка
MAGIC = b"MYJP"
VERSION = 1


def write_header(width, height, subsample, quality, qluma, qchroma):
    qluma = np.asarray(qluma, dtype=np.int32)
    qchroma = np.asarray(qchroma, dtype=np.int32)
    return (
        MAGIC
        + struct.pack("<BHHBB", VERSION, width, height, 1 if subsample else 0, int(quality))
        + bytes(int(v) for v in qluma.flatten())
        + bytes(int(v) for v in qchroma.flatten())
    )


def read_header(data):
    pos = 4
    version, width, height, subsample, quality = struct.unpack("<BHHBB", data[pos:pos + 7])
    pos += 7
    qluma = np.frombuffer(data[pos:pos + 64], dtype=np.uint8).astype(np.int32).reshape(8, 8)
    pos += 64
    qchroma = np.frombuffer(data[pos:pos + 64], dtype=np.uint8).astype(np.int32).reshape(8, 8)
    pos += 64
    params = {
        "width": width,
        "height": height,
        "subsample": bool(subsample),
        "quality": int(quality),
        "qluma": qluma,
        "qchroma": qchroma,
    }
    return params, pos
