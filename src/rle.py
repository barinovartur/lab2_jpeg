ZRL = (15, 0)
EOB = (0, 0)


def dc_differential_encode(values):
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
