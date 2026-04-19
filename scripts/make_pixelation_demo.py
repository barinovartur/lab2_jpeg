import os
import sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src import resampling


def main():
    img = np.array(Image.open(os.path.join(ROOT, "data/input/lena_gray.png")))
    cur = img.copy()
    stages = [("original", cur.copy())]
    for _ in range(3):
        cur = resampling.downsample_2x(cur)
    stages.append((f"down x3 -> {cur.shape[0]}x{cur.shape[1]}", cur.copy()))
    for _ in range(3):
        cur = resampling.upsample_2x(cur)
    stages.append(("down x3 + up x3", cur.copy()))

    mse = np.mean((img.astype(np.float64) - cur.astype(np.float64)) ** 2)
    psnr = 10 * np.log10(255 ** 2 / mse)

    fig, axs = plt.subplots(1, 3, figsize=(12, 4.5))
    for ax, (title, arr) in zip(axs, stages):
        ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"Пикселизация после 3x down + 3x up, PSNR = {psnr:.2f} дБ")
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT, "report/plots/pixelation_demo.png"), dpi=120)
    plt.close()


if __name__ == "__main__":
    main()
