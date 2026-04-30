# Специальные символы для AC-кодирования
ZRL = (15, 0)   # 16 нулей подряд (run=15, val=0)
EOB = (0, 0)    # конец блока — остальные коэффициенты нули


def dc_differential_encode(values):
    # DPCM: кодируем не сами DC-значения, а разности между соседними блоками
    out = []
    prev = 0
    for v in values:
        out.append(int(v) - prev)
        prev = int(v)
    return out


def dc_differential_decode(diffs):
    out = []
    prev = 0
    for d in diffs:
        prev += int(d)
        out.append(prev)
    return out


def rle_encode_ac(ac63):
    # Кодируем 63 AC-коэффициента как пары (количество нулей, значение)
    out = []
    zeros = 0
    for v in ac63:
        v = int(v)
        if v == 0:
            zeros += 1
        else:
            while zeros >= 16:
                out.append(ZRL)
                zeros -= 16
            out.append((zeros, v))
            zeros = 0
    if zeros > 0 or len(out) == 0:
        out.append(EOB)
    return out


def rle_decode_ac(pairs):
    out = []
    for run, val in pairs:
        if (run, val) == EOB:
            break
        if (run, val) == ZRL:
            out.extend([0] * 16)
            continue
        out.extend([0] * run)
        out.append(int(val))
    if len(out) < 63:
        out.extend([0] * (63 - len(out)))
    return out
