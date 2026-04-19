import os
import sys
import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src import colorspace, resampling, dct, zigzag, rle, vlc, huffman, bitio, quant
from src.encoder import encode_image
from src.decoder import decode_image


def psnr(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)


def check_colorspace():
    img = np.array(Image.open(os.path.join(ROOT, "data/input/lena_color.png")).convert("RGB"))
    back = colorspace.ycbcr_to_rgb(colorspace.rgb_to_ycbcr(img))
    assert int(np.max(np.abs(img.astype(int) - back.astype(int)))) <= 2


def check_resampling():
    img = np.array(Image.open(os.path.join(ROOT, "data/input/lena_gray.png")))
    d = img.copy()
    for _ in range(3):
        d = resampling.downsample_2x(d)
    for _ in range(3):
        d = resampling.upsample_2x(d)
    assert d.shape == img.shape


def check_dct_blocks():
    rng = np.random.default_rng(0)
    ch = rng.integers(0, 256, size=(13, 19)).astype(np.float64)
    blocks, nr, nc = dct.split_into_blocks(ch, 8)
    assert blocks.shape == (nr, nc, 8, 8)
    merged = dct.merge_blocks(blocks, 13, 19)
    assert np.allclose(merged, ch)


def check_dct_naive_vs_matrix():
    rng = np.random.default_rng(1)
    block = rng.standard_normal((8, 8)) * 50
    a = dct.dct2_naive(block)
    b = dct.dct2_matrix(block)
    assert np.max(np.abs(a - b)) < 1e-9
    assert np.max(np.abs(dct.idct2_naive(a) - block)) < 1e-9
    assert np.max(np.abs(dct.idct2_matrix(b) - block)) < 1e-9


def check_zigzag():
    order = zigzag.zigzag_order(8, 8)
    assert len(order) == 64
    assert order[:5] == [(0, 0), (0, 1), (1, 0), (2, 0), (1, 1)]
    rng = np.random.default_rng(0)
    m = rng.integers(-100, 100, size=(4, 6)).astype(np.int32)
    assert np.array_equal(zigzag.inverse_zigzag(zigzag.zigzag(m), 4, 6), m)


def check_rle_vlc():
    dcs = [128, 130, 127, 127, 200]
    assert rle.dc_differential_decode(rle.dc_differential_encode(dcs)) == dcs
    ac = [3, 0, 0, -2] + [0] * 20 + [7] + [0] * 38
    assert rle.rle_decode_ac(rle.rle_encode_ac(ac)) == ac
    for v in [0, 1, -1, 5, -5, 100, -100, 2047, -2047]:
        cat = vlc.get_category(v)
        assert vlc.decode_value(vlc.encode_value(v, cat), cat) == v


def check_bitio():
    w = bitio.BitWriter()
    w.write_bits(0b101, 3)
    w.write_bits(0b11110000, 8)
    w.write_bits(0b1, 1)
    r = bitio.BitReader(w.flush())
    assert r.read_bits(3) == 0b101
    assert r.read_bits(8) == 0b11110000
    assert r.read_bit() == 1


def check_huffman():
    assert len(huffman.ENC_DC_LUMA) == 12
    assert len(huffman.ENC_AC_LUMA) == 162
    assert huffman.ENC_AC_LUMA[0x00] == (0b1010, 4)


def check_quant():
    assert np.array_equal(quant.scale_table(quant.Q_LUMA_50, 50), quant.Q_LUMA_50)
    assert (quant.scale_table(quant.Q_LUMA_50, 100) == 1).all()


def check_full_encode_decode():
    img = np.array(Image.open(os.path.join(ROOT, "data/input/lena_color.png")).convert("RGB"))
    enc = encode_image(img, quality=90, subsample=False)
    dec = decode_image(enc)
    assert psnr(img, dec) > 35.0


def main():
    check_colorspace()
    check_resampling()
    check_dct_blocks()
    check_dct_naive_vs_matrix()
    check_zigzag()
    check_rle_vlc()
    check_bitio()
    check_huffman()
    check_quant()
    check_full_encode_decode()
    print("ok")


if __name__ == "__main__":
    main()
