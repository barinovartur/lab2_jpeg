import struct
import numpy as np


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
    if data[:4] != MAGIC:
        raise ValueError("not a .myjpg file")
    pos = 4
    version, width, height, subsample, quality = struct.unpack("<BHHBB", data[pos:pos + 7])
    pos += 7
    if version != VERSION:
        raise ValueError(f"unsupported version: {version}")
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
