#!/usr/bin/env python
"""Run all methods on a single blurred image and save a comparison strip.

  python scripts/demo.py path/to/blurred.jpg [--ref sharp.jpg] [--wg-ckpt ckpt.pth] [--out demo_out]
"""
import argparse
from pathlib import Path

import _common  # noqa: F401
from _common import load_wiener_params
from deblur.io_utils import colorize, imread, imwrite, make_grid
from deblur.metrics import psnr
from deblur.wiener import wiener_global, wiener_patchwise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--out", default="demo_out")
    ap.add_argument("--nafnet-ckpt", default="weights/NAFNet-GoPro-width64.pth")
    ap.add_argument("--wg-ckpt", default=None)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--tile", type=int, default=0)
    ap.add_argument("--max-side", type=int, default=1920, help="downscale larger inputs (speed)")
    args = ap.parse_args()
    import cv2
    b = imread(args.image)
    s = args.max_side / max(b.shape[:2])
    if s < 1:
        b = cv2.resize(b, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    params = load_wiener_params(None)
    outs = {"blurred": b}
    outs["wiener_global"], est = wiener_global(b, params)
    print(f"global PSF: L={est.length:.1f}px theta={est.theta:.0f}deg conf={est.confidence:.2f}")
    pr = wiener_patchwise(b, params)
    outs["wiener_patch"] = pr.restored
    if Path(args.nafnet_ckpt).exists() or args.wg_ckpt:
        from deblur.nafnet import build_nafnet, build_wg_nafnet, nafnet_infer, pick_device, wg_nafnet_infer
        dev = pick_device()
        if Path(args.nafnet_ckpt).exists():
            net = build_nafnet(args.width, args.nafnet_ckpt).eval().to(dev).enable_tlc()
            outs["nafnet"] = nafnet_infer(net, b, dev, args.tile)
        if args.wg_ckpt:
            net = build_wg_nafnet(args.width, ckpt=args.wg_ckpt).eval().to(dev).enable_tlc()
            outs["wg_nafnet"] = wg_nafnet_infer(net, b, pr.restored, pr.confidence, dev, args.tile)
    out = Path(args.out)
    for k, v in outs.items():
        imwrite(out / f"{Path(args.image).stem}_{k}.png", v)
    imwrite(out / f"{Path(args.image).stem}_confidence.png", colorize(pr.confidence))
    ims, labs = list(outs.values()), list(outs)
    if args.ref:
        ref = cv2.resize(imread(args.ref), (b.shape[1], b.shape[0]), interpolation=cv2.INTER_AREA)
        for k, v in outs.items():
            print(f"{k:14s} PSNR vs ref: {psnr(v, ref):.2f} dB (unaligned)")
        ims.append(ref)
        labs.append("reference")
    ims.append(colorize(pr.confidence))
    labs.append("confidence C")
    imwrite(out / f"{Path(args.image).stem}_grid.jpg", make_grid(ims, labs))
    print(f"saved to {out}/")


if __name__ == "__main__":
    main()
