import numpy as np

from . import colorspace, dct, quant, zigzag, vlc, huffman, bitio, file_format, resampling


def _decode_symbol(reader, dec_table):
    # читаем биты по одному, пока не совпадёт с кодом в таблице хаффмана
    code = 0
    for length in range(1, 17):
        code = (code << 1) | reader.read_bit()
        sym = dec_table.get((code, length))
        if sym is not None:
            return sym


def _decode_channel(reader, n_rows, n_cols, qtable, dc_table, ac_table):
    qcoeffs = np.zeros((n_rows, n_cols, 8, 8), dtype=np.int32)
    prev_dc = 0
    for i in range(n_rows):
        for j in range(n_cols):
            seq = [0] * 64

            # DC: разность относительно предыдущего блока (DPCM)
            cat = _decode_symbol(reader, dc_table)
            if cat > 0:
                diff = vlc.decode_value(reader.read_bits(cat), cat)
            else:
                diff = 0
            prev_dc += diff
            seq[0] = prev_dc

            # AC: пары (run, value) до EOB или конца 63 позиций
            pos = 1
            while pos < 64:
                sym = _decode_symbol(reader, ac_table)
                if sym == 0x00:   # EOB — остаток блока нули
                    break
                if sym == 0xF0:   # ZRL — 16 нулей подряд
                    pos += 16
                    continue
                run = sym >> 4
                size = sym & 0x0F
                pos += run
                seq[pos] = vlc.decode_value(reader.read_bits(size), size)
                pos += 1

            qcoeffs[i, j] = zigzag.inverse_zigzag(np.array(seq, dtype=np.int32), 8, 8)

    deq = quant.dequantize_all(qcoeffs, qtable)
    return dct.idct_all_blocks(deq) + 128.0


def decode_image(data):
    params, pos = file_format.read_header(data)
    h, w = params["height"], params["width"]
    subsample = params["subsample"]
    qluma, qchroma = params["qluma"], params["qchroma"]

    if subsample:
        h_pad, w_pad = h + (h % 2), w + (w % 2)
        h_c, w_c = h_pad // 2, w_pad // 2
    else:
        h_pad, w_pad = h, w
        h_c, w_c = h, w

    n_rows_y, n_cols_y = (h_pad + 7) // 8, (w_pad + 7) // 8
    n_rows_c, n_cols_c = (h_c + 7) // 8, (w_c + 7) // 8

    reader = bitio.BitReader(data[pos:])

    y_blocks  = _decode_channel(reader, n_rows_y, n_cols_y, qluma,   huffman.DEC_DC_LUMA,   huffman.DEC_AC_LUMA)
    cb_blocks = _decode_channel(reader, n_rows_c, n_cols_c, qchroma, huffman.DEC_DC_CHROMA, huffman.DEC_AC_CHROMA)
    cr_blocks = _decode_channel(reader, n_rows_c, n_cols_c, qchroma, huffman.DEC_DC_CHROMA, huffman.DEC_AC_CHROMA)

    y_ch  = np.clip(np.round(dct.merge_blocks(y_blocks,  h_pad, w_pad)), 0, 255).astype(np.uint8)
    cb_ch = np.clip(np.round(dct.merge_blocks(cb_blocks, h_c,   w_c)),   0, 255).astype(np.uint8)
    cr_ch = np.clip(np.round(dct.merge_blocks(cr_blocks, h_c,   w_c)),   0, 255).astype(np.uint8)

    if subsample:
        cb_ch = resampling.resize(cb_ch, h_pad, w_pad)
        cr_ch = resampling.resize(cr_ch, h_pad, w_pad)

    ycc = np.stack([y_ch, cb_ch, cr_ch], axis=-1)
    rgb = colorspace.ycbcr_to_rgb(ycc)
    return rgb[:h, :w]
