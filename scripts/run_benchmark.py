#!/usr/bin/env python
"""Benchmark the motion-deblurring methods (unmodified vs. modified, classical vs. learned).

Methods
  blurred        : input, no restoration (reference row)
  wiener_global  : unmodified Wiener, one blind PSF for the whole frame       (classical baseline)
  wiener_patch   : Blind Patch-Wise Wiener + confidence map                    (classical, proposed)
  wiener_oracle  : Wiener with the ground-truth PSF   (only --dataset gopro_synth, upper bound)
  nafnet         : pretrained GoPro NAFNet                                     (learned baseline)
  wg_nafnet      : Wiener-Guided NAFNet, needs --wg-ckpt                       (learned, proposed)

Datasets
  gopro       : GoPro test split, real blur                      (--root data/GOPRO_Large)
  gopro_synth : GoPro test sharp frames re-blurred with Eq. (2)  (--root data/GOPRO_Large)
  self        : processed self-collected pairs                   (--root data/self_collected/processed)

Examples
  python scripts/run_benchmark.py --dataset gopro --root data/GOPRO_Large --max-images 100
  python scripts/run_benchmark.py --dataset self --root data/self_collected/processed \
         --wg-ckpt checkpoints/wg_nafnet/best.pth --save-images
"""
import argparse
import csv
import json
import os
import time
from collections import defaultdict, deque
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import _common  # noqa: F401  (sys.path)
from _common import load_wiener_params

ALL = ["blurred", "wiener_global", "wiener_patch", "wiener_oracle", "nafnet", "wg_nafnet"]
_PARAMS = None


def _init_worker(params):
    global _PARAMS
    _PARAMS = params


def bounded_imap(pool, fn, jobs, window):
    """Ordered pool.imap that keeps at most `window` jobs in flight. Plain imap queues every
    job up front, so fast workers pile up full-size result images in the parent's memory."""
    jobs = iter(jobs)
    pending = deque()
    for j in jobs:
        pending.append(pool.apply_async(fn, (j,)))
        if len(pending) >= window:
            break
    while pending:
        res = pending.popleft().get()
        for j in jobs:
            pending.append(pool.apply_async(fn, (j,)))
            break
        yield res


def classical_job(args):
    """Runs in a worker process: load sample + classical methods."""
    sample, methods = args
    from deblur.datasets import load_sample
    from deblur.psf import motion_psf
    from deblur.wiener import wiener_global, wiener_patchwise
    s = load_sample(sample)
    res = {"sample": s, "out": {}, "time": {}, "info": {}}
    b = s["blurred"]
    res["out"]["blurred"] = b
    res["time"]["blurred"] = 0.0
    need_patch = "wiener_patch" in methods or "wg_nafnet" in methods
    if "wiener_global" in methods:
        t = time.perf_counter()
        out, est = wiener_global(b, _PARAMS)
        res["time"]["wiener_global"] = time.perf_counter() - t
        res["out"]["wiener_global"] = out
        res["info"]["global_L"], res["info"]["global_theta"] = est.length, est.theta
        res["info"]["global_conf"] = est.confidence
    if need_patch:
        t = time.perf_counter()
        pr = wiener_patchwise(b, _PARAMS)
        res["time"]["wiener_patch"] = time.perf_counter() - t
        res["out"]["wiener_patch"] = pr.restored
        res["conf"] = pr.confidence
        res["info"]["patch_conf_mean"] = float(pr.confidence.mean())
        res["info"]["frac_patch_psf"] = float(np.mean([r[5] == "patch" for r in pr.patches]))
        if "global_L" not in res["info"]:
            res["info"]["global_L"], res["info"]["global_theta"] = pr.global_est.length, pr.global_est.theta
    if "wiener_oracle" in methods and "psf_length" in s:
        t = time.perf_counter()
        out, _ = wiener_global(b, _PARAMS, psf=motion_psf(s["psf_length"], s["psf_theta"]))
        res["time"]["wiener_oracle"] = time.perf_counter() - t
        res["out"]["wiener_oracle"] = out
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["gopro", "gopro_synth", "self"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--methods", nargs="+", default=None, help=f"subset of {ALL}")
    ap.add_argument("--max-images", type=int, default=0, help="0 = all (evenly spaced subset otherwise)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--wiener-config", default=None, help="json with WienerParams (default configs/wiener.json)")
    ap.add_argument("--lam", type=float, default=None, help="override Wiener lambda")
    ap.add_argument("--nafnet-ckpt", default="weights/NAFNet-GoPro-width64.pth")
    ap.add_argument("--wg-ckpt", default=None, help="fine-tuned Wiener-Guided NAFNet checkpoint")
    ap.add_argument("--width", type=int, default=64, choices=[32, 64])
    ap.add_argument("--no-tlc", action="store_true", help="disable NAFNet test-time local converter")
    ap.add_argument("--tile", type=int, default=0, help="NN tile size (e.g. 512) to save GPU memory")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--lpips", action="store_true", help="also compute LPIPS (pip install lpips)")
    ap.add_argument("--align-eval", choices=["auto", "on", "off"], default="auto",
                    help="ECC-translate reference to output before metrics (auto: on for self)")
    ap.add_argument("--crop", type=int, default=0, help="ignore this many border pixels in metrics")
    ap.add_argument("--save-images", action="store_true")
    ap.add_argument("--n-grids", type=int, default=8, help="save comparison strips for the first N images")
    ap.add_argument("--synth-seed", type=int, default=0)
    ap.add_argument("--synth-lrange", type=float, nargs=2, default=(5.0, 35.0))
    args = ap.parse_args()

    from deblur import datasets as D
    from deblur.io_utils import colorize, imwrite, make_grid
    from deblur.metrics import full_reference, sharpness
    from deblur.psf import angle_error

    methods = args.methods or [m for m in ALL if m != "wiener_oracle" or args.dataset == "gopro_synth"]
    if "wg_nafnet" in methods and not args.wg_ckpt:
        print("[warn] wg_nafnet requested but no --wg-ckpt given -> skipping it "
              "(train it with scripts/train_wg_nafnet.py)")
        methods = [m for m in methods if m != "wg_nafnet"]
    if "wiener_oracle" in methods and args.dataset != "gopro_synth":
        methods = [m for m in methods if m != "wiener_oracle"]
    align = args.align_eval == "on" or (args.align_eval == "auto" and args.dataset == "self")

    params = load_wiener_params(args.wiener_config)
    if args.lam is not None:
        params.lam = args.lam
    out_dir = Path(args.out or f"results/{args.dataset}")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "gopro":
        samples = list(D.iter_gopro(args.root, args.split, args.max_images))
    elif args.dataset == "gopro_synth":
        samples = list(D.iter_gopro_synth(args.root, args.split, args.max_images, args.synth_seed,
                                          tuple(args.synth_lrange)))
    else:
        samples = list(D.iter_self(args.root, args.max_images))
    print(f"{len(samples)} images, methods = {methods}, metric alignment = {align}")

    # ---- networks ----------------------------------------------------------------------
    nets = {}
    if "nafnet" in methods or "wg_nafnet" in methods:
        from deblur.nafnet import build_nafnet, build_wg_nafnet, pick_device
        device = pick_device(args.device)
        print(f"[nn] device = {device}")
        if "nafnet" in methods:
            if not Path(args.nafnet_ckpt).exists():
                raise SystemExit(f"{args.nafnet_ckpt} not found - run `python scripts/download_weights.py`")
            nets["nafnet"] = build_nafnet(args.width, args.nafnet_ckpt)
        if "wg_nafnet" in methods:
            nets["wg_nafnet"] = build_wg_nafnet(args.width, ckpt=args.wg_ckpt)
        for n in nets.values():
            n.eval().to(device)
            if not args.no_tlc:
                n.enable_tlc()
    import torch
    from deblur.nafnet import nafnet_infer, wg_nafnet_infer

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            torch.mps.synchronize()

    # ---- main loop -----------------------------------------------------------------------
    rows, psf_rows = [], []
    jobs = [(s, methods) for s in samples]
    if args.workers > 1:
        os.environ["DEBLUR_FFT_WORKERS"] = "1"  # inherited by the spawned workers
        pool = get_context("spawn").Pool(args.workers, initializer=_init_worker, initargs=(params,))
        it = bounded_imap(pool, classical_job, jobs, window=2 * args.workers)
    else:
        _init_worker(params)
        pool, it = None, map(classical_job, jobs)
    try:
        from tqdm import tqdm
        it = tqdm(it, total=len(jobs))
    except ImportError:
        pass

    for k, res in enumerate(it):
        s = res["sample"]
        name, ref, b = s["name"], s["sharp"], s["blurred"]
        outs, times = res["out"], res["time"]
        with torch.no_grad():
            if "nafnet" in nets:
                sync(); t = time.perf_counter()
                outs["nafnet"] = nafnet_infer(nets["nafnet"], b, device, args.tile)
                sync(); times["nafnet"] = time.perf_counter() - t
            if "wg_nafnet" in nets:
                sync(); t = time.perf_counter()
                outs["wg_nafnet"] = wg_nafnet_infer(nets["wg_nafnet"], b, outs["wiener_patch"], res["conf"],
                                                    device, args.tile)
                sync(); times["wg_nafnet"] = time.perf_counter() - t + times.get("wiener_patch", 0.0)
        for m in methods:
            if m not in outs:
                continue
            met = full_reference(outs[m], ref, args.crop, align, args.lpips)
            row = dict(name=name, method=m, **{kk: round(v, 5) for kk, v in met.items()},
                       sharpness=round(sharpness(outs[m]), 4), time_s=round(times.get(m, 0.0), 4))
            if "level" in s:
                row["level"] = s["level"]
            rows.append(row)
            if args.save_images and m != "blurred":
                imwrite(out_dir / "images" / m / f"{name}.png", outs[m])
        info = dict(name=name, **{kk: round(float(v), 4) for kk, v in res["info"].items()})
        if "psf_length" in s:
            info.update(gt_L=round(s["psf_length"], 3), gt_theta=round(s["psf_theta"], 3))
            if "global_L" in res["info"]:
                info["L_err"] = round(abs(res["info"]["global_L"] - s["psf_length"]), 3)
                info["theta_err"] = round(angle_error(res["info"]["global_theta"], s["psf_theta"]), 3)
        psf_rows.append(info)
        if args.save_images and "conf" in res:
            imwrite(out_dir / "images" / "confidence" / f"{name}.png", colorize(res["conf"]))
        if k < args.n_grids:
            order = [m for m in methods if m in outs]
            ims = [outs[m] for m in order] + [ref]
            labs = order + ["reference"]
            if "conf" in res:
                ims.append(colorize(res["conf"]))
                labs.append("confidence C")
            imwrite(out_dir / "grids" / f"{name}.jpg", make_grid(ims, labs))
    if pool:
        pool.close()

    # ---- write results -------------------------------------------------------------------
    def write_csv(path, rs):
        if not rs:
            return
        keys = list(dict.fromkeys(k for r in rs for k in r))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rs)

    write_csv(out_dir / "per_image.csv", rows)
    write_csv(out_dir / "psf_estimates.csv", psf_rows)

    def summarize(rs, key=None):
        groups = defaultdict(list)
        for r in rs:
            groups[(r["method"], r.get(key, "")) if key else (r["method"], "")].append(r)
        out = []
        for (m, g), lst in groups.items():
            d = {"method": m}
            if key:
                d[key] = g
            d["n"] = len(lst)
            for metric in ("psnr", "ssim", "lpips", "sharpness", "time_s"):
                vals = [r[metric] for r in lst if metric in r and r[metric] == r[metric]]
                if vals:
                    d[metric] = round(float(np.mean(vals)), 4)
            out.append(d)
        order = {m: i for i, m in enumerate(ALL)}
        return sorted(out, key=lambda d: (d.get(key, ""), order.get(d["method"], 99)))

    summary = summarize(rows)
    write_csv(out_dir / "summary.csv", summary)
    with open(out_dir / "summary.md", "w") as f:
        f.write(f"# {args.dataset} ({len(samples)} images)\n\n")
        cols = [c for c in ("method", "n", "psnr", "ssim", "lpips", "sharpness", "time_s") if any(c in d for d in summary)]
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for d in summary:
            f.write("| " + " | ".join(str(d.get(c, "")) for c in cols) + " |\n")
        if any("level" in r for r in rows):
            f.write("\n## by blur level\n\n")
            lv = summarize([r for r in rows if "level" in r], "level")
            f.write("| level | method | n | psnr | ssim |\n|---|---|---|---|---|\n")
            for d in lv:
                f.write(f"| {d['level']} | {d['method']} | {d['n']} | {d.get('psnr', '')} | {d.get('ssim', '')} |\n")
        if psf_rows and "L_err" in psf_rows[0]:
            le = np.array([r["L_err"] for r in psf_rows])
            te = np.array([r["theta_err"] for r in psf_rows])
            f.write(f"\nGlobal PSF estimation: median |L err| = {np.median(le):.2f} px, "
                    f"median |theta err| = {np.median(te):.2f} deg, "
                    f"accurate (|dL|<2 & |dtheta|<3) = {np.mean((le < 2) & (te < 3)) * 100:.1f}%\n")
    (out_dir / "run_config.json").write_text(json.dumps(
        {**vars(args), "methods": methods, "wiener": params.__dict__}, indent=2, default=str))
    print(open(out_dir / "summary.md").read())
    print(f"results written to {out_dir}/")


if __name__ == "__main__":
    main()
