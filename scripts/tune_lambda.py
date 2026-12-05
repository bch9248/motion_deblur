#!/usr/bin/env python
"""Grid-search the Wiener regulariser lambda (~1/SNR) on GoPro *train* images (never test),
for both the global baseline and the patch-wise method, and write configs/wiener.json.

  python scripts/tune_lambda.py --root data/GOPRO_Large --n 40
"""
import argparse
import json
import os
from multiprocessing import get_context

import numpy as np

import _common  # noqa: F401
from _common import ROOT, load_wiener_params

LAMS = [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1]


def job(args):
    bpath, spath, params = args
    from deblur.io_utils import imread
    from deblur.metrics import psnr
    from deblur.wiener import WienerParams, wiener_global, wiener_patchwise
    b, s = imread(bpath, exif=False), imread(spath, exif=False)
    res = {"blurred": psnr(b, s)}
    for lam in LAMS:
        p = WienerParams.from_dict({**params, "lam": lam})
        res[("global", lam)] = psnr(wiener_global(b, p)[0], s)
        res[("patch", lam)] = psnr(wiener_patchwise(b, p).restored, s)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default=str(ROOT / "configs" / "wiener.json"))
    args = ap.parse_args()
    from deblur.datasets import gopro_pairs, subsample
    base = load_wiener_params(args.out)
    pairs = subsample(gopro_pairs(args.root, "train"), args.n)
    os.environ["DEBLUR_FFT_WORKERS"] = "1"
    with get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(job, [(str(b), str(s), base.__dict__) for b, s in pairs])
    print(f"blurred input: {np.mean([r['blurred'] for r in results]):.3f} dB")
    best = {}
    for kind in ("global", "patch"):
        scores = {lam: float(np.mean([r[(kind, lam)] for r in results])) for lam in LAMS}
        for lam, v in scores.items():
            print(f"{kind:6s} lambda={lam:<6} PSNR={v:.3f}")
        best[kind] = max(scores, key=scores.get)
    print(f"best lambda: {best}")
    cfg = {**base.__dict__, "lam": best["patch"], "lam_global": best["global"]}
    with open(args.out, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
