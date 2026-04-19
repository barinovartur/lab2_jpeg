import os
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.raw_format import write_raw


INPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "input")


def convert(name):
    src = os.path.join(INPUT_DIR, name + ".png")
    if not os.path.exists(src):
        print(f"skip: {src} not found")
        return
    img = Image.open(src)
    if name.endswith("_color") or name in ("lena", "cats"):
        arr = np.array(img.convert("RGB"))
    else:
        arr = np.array(img.convert("L"))
    dst = os.path.join(INPUT_DIR, name + ".raw")
    with open(dst, "wb") as f:
        f.write(write_raw(arr))
    print(f"{name}.png -> {name}.raw ({os.path.getsize(dst)} bytes)")


def main():
    stems = [
        "lena", "lena_color", "lena_gray", "lena_bw_round", "lena_bw_dither",
        "cats", "cats_color", "cats_gray", "cats_bw_round", "cats_bw_dither",
    ]
    for stem in stems:
        convert(stem)


if __name__ == "__main__":
    main()
