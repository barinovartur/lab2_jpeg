import os
import sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.encoder import encode_image
from src.decoder import decode_image


INPUT_DIR = os.path.join(ROOT, "data/input")
DEC_DIR = os.path.join(ROOT, "data/decoded")
PLOTS_DIR = os.path.join(ROOT, "report/plots")

GROUPS = {
    "lena": ["lena_color", "lena_gray", "lena_bw_round", "lena_bw_dither"],
    "cats": ["cats_color", "cats_gray", "cats_bw_round", "cats_bw_dither"],
}
QUALITIES = list(range(10, 101, 10))


def psnr(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)


def load_rgb(name):
    return np.array(Image.open(os.path.join(INPUT_DIR, name + ".png")).convert("RGB"), dtype=np.uint8)


def plot(group, data, ylabel, fname, transform=lambda v: v):
    plt.figure(figsize=(8, 5))
    for name in GROUPS[group]:
        plt.plot(QUALITIES, [transform(v) for v in data[name]], marker="o", label=name)
    plt.xlabel("quality")
    plt.ylabel(ylabel)
    plt.title(f"{group}: {ylabel} от quality")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, fname), dpi=120)
    plt.close()


def main():
    sizes, psnrs = {}, {}
    for names in GROUPS.values():
        for name in names:
            sizes[name], psnrs[name] = [], []

    for names in GROUPS.values():
        for name in names:
            img = load_rgb(name)
            print(name)
            for q in QUALITIES:
                enc = encode_image(img, quality=q, subsample=True)
                dec = decode_image(enc)
                p = psnr(img, dec)
                sizes[name].append(len(enc))
                psnrs[name].append(p)
                print(f"  q={q} {len(enc)} байт psnr={p:.2f}")
                Image.fromarray(dec).save(os.path.join(DEC_DIR, f"{name}_q{q}.png"))

    for group in GROUPS:
        plot(group, sizes, "размер .myjpg, КБ", f"{group}_size_vs_quality.png",
             transform=lambda v: v / 1024.0)
        plot(group, psnrs, "PSNR, дБ", f"{group}_psnr_vs_quality.png")


if __name__ == "__main__":
    main()
