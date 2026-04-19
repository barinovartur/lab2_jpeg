import argparse
import os
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.encoder import encode_image
from src.decoder import decode_image


def cmd_encode(args):
    img = np.array(Image.open(args.input).convert("RGB"))
    data = encode_image(img, quality=args.quality, subsample=not args.no_subsample)
    with open(args.output, "wb") as f:
        f.write(data)


def cmd_decode(args):
    with open(args.input, "rb") as f:
        data = f.read()
    rgb = decode_image(data)
    Image.fromarray(rgb).save(args.output)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_enc = sub.add_parser("encode")
    p_enc.add_argument("input")
    p_enc.add_argument("output")
    p_enc.add_argument("--quality", type=int, default=50)
    p_enc.add_argument("--no-subsample", action="store_true")
    p_enc.set_defaults(func=cmd_encode)

    p_dec = sub.add_parser("decode")
    p_dec.add_argument("input")
    p_dec.add_argument("output")
    p_dec.set_defaults(func=cmd_decode)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
