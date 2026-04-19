import numpy as np

from . import colorspace, dct, quant, zigzag, rle, vlc, huffman, bitio, file_format, resampling


def _encode_channel(ch, qtable, dc_table, ac_table, writer):
    blocks, n_rows, n_cols = dct.split_into_blocks(ch, 8)
    blocks = blocks - 128.0
    coeffs = dct.dct_all_blocks(blocks)
    qcoeffs = quant.quantize_all(coeffs, qtable)

    prev_dc = 0
    for i in range(n_rows):
        for j in range(n_cols):
            seq = zigzag.zigzag(qcoeffs[i, j])
            dc = int(seq[0])
            ac63 = [int(x) for x in seq[1:]]

            diff = dc - prev_dc
            prev_dc = dc
            cat = vlc.get_category(diff)
            code, length = dc_table[cat]
            writer.write_bits(code, length)
            if cat > 0:
                writer.write_bits(vlc.encode_value(diff, cat), cat)

            for run, val in rle.rle_encode_ac(ac63):
                size = vlc.get_category(val)
                code, length = ac_table[(run << 4) | size]
                writer.write_bits(code, length)
                if size > 0:
                    writer.write_bits(vlc.encode_value(val, size), size)


def _pad_even(img):
    h, w = img.shape[:2]
    pad_h, pad_w = h % 2, w % 2
    if pad_h == 0 and pad_w == 0:
        return img, h, w
    pad_width = ((0, pad_h), (0, pad_w), (0, 0)) if img.ndim == 3 else ((0, pad_h), (0, pad_w))
    return np.pad(img, pad_width, mode="edge"), h + pad_h, w + pad_w


def encode_image(img_rgb, quality=50, subsample=True):
    h_orig, w_orig = img_rgb.shape[:2]

    if subsample:
        padded, _, _ = _pad_even(img_rgb)
    else:
        padded = img_rgb

    ycc = colorspace.rgb_to_ycbcr(padded)
    y  = ycc[..., 0].astype(np.float64)
    cb = ycc[..., 1].astype(np.float64)
    cr = ycc[..., 2].astype(np.float64)

    if subsample:
        cb = resampling.downsample_2x(cb.astype(np.uint8)).astype(np.float64)
        cr = resampling.downsample_2x(cr.astype(np.uint8)).astype(np.float64)

    qluma   = quant.scale_table(quant.Q_LUMA_50,   quality)
    qchroma = quant.scale_table(quant.Q_CHROMA_50, quality)

    writer = bitio.BitWriter()
    _encode_channel(y,  qluma,   huffman.ENC_DC_LUMA,   huffman.ENC_AC_LUMA,   writer)
    _encode_channel(cb, qchroma, huffman.ENC_DC_CHROMA, huffman.ENC_AC_CHROMA, writer)
    _encode_channel(cr, qchroma, huffman.ENC_DC_CHROMA, huffman.ENC_AC_CHROMA, writer)
    stream = writer.flush()

    header = file_format.write_header(w_orig, h_orig, subsample, quality, qluma, qchroma)
    return header + stream
