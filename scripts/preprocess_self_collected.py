#!/usr/bin/env python
"""Pre-process the self-collected road-sign pairs into an evaluation-ready dataset.

Input  (data/self_collected/raw/), either layout works:
   A) flat:   01_sharp.jpg  01_blur.jpg        (one blurred shot per sign)
              02_sharp.jpg  02_walk.jpg  02_run.jpg   (optional several blur levels)
   B) split:  raw/sharp/01.jpg   raw/blur/01.jpg
   Any file whose suffix after the last '_' is not 'sharp' is treated as a blurred shot and the
   suffix is kept as its blur-level tag (blur / walk / run / ...).  JPG, PNG, HEIC accepted.

Steps per pair
   1. load with EXIF orientation, RGB, float
   2. resize so the short side is 1080 px ("standardized to 1080p", Sec. 4.3)
   3. register the sharp reference onto the blurred frame (SIFT+RANSAC homography -> ECC)
   4. photometric match (per-channel gain/offset) to cancel auto-exposure / WB differences
   5. crop both to the common valid region (even size)
   6. quality checks; flagged pairs are excluded unless --keep-flagged

Output (data/self_collected/processed/):
   blur/<id>_<tag>.png, sharp/<id>_<tag>.png, preview/<id>_<tag>.jpg, manifest.csv

Usage
   python scripts/preprocess_self_collected.py
   python scripts/preprocess_self_collected.py --raw data/self_collected/raw --out data/self_collected/processed
"""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import _common  # noqa: F401
from deblur.align import align_pair
from deblur.io_utils import IMG_EXT, imread, imwrite, make_grid
from deblur.metrics import sharpness
from deblur.wiener import _welch, to_gray
from deblur.psf import estimate_psf_from_power


def exif_info(path):
    try:
        im = Image.open(path)
        ex = im.getexif()
        sub = ex.get_ifd(0x8769)
        et = sub.get(33434)  # ExposureTime
        iso = sub.get(34855)
        return (float(et) if et else None), (int(iso) if iso else None), ex.get(272)  # model
    except Exception:
        return None, None, None


def find_pairs(raw: Path):
    groups = defaultdict(dict)
    if (raw / "sharp").is_dir() and (raw / "blur").is_dir():
        for p in (raw / "sharp").iterdir():
            if p.suffix.lower() in IMG_EXT:
                groups[p.stem]["sharp"] = p
        for p in (raw / "blur").iterdir():
            if p.suffix.lower() in IMG_EXT:
                m = re.match(r"(.+?)(?:_(\w+))?$", p.stem)
                sid = m.group(1) if m.group(1) in groups else p.stem
                tag = m.group(2) if m.group(1) in groups and m.group(2) else "blur"
                groups[sid][tag] = p
    else:
        for p in sorted(raw.iterdir()):
            if p.suffix.lower() not in IMG_EXT:
                continue
            if "_" not in p.stem:
                print(f"[skip] {p.name}: expected <id>_sharp / <id>_blur naming")
                continue
            sid, tag = p.stem.rsplit("_", 1)
            groups[sid][tag.lower()] = p
    pairs = []
    for sid, d in sorted(groups.items()):
        if "sharp" not in d:
            print(f"[skip] id '{sid}': no sharp reference ({list(d)})")
            continue
        blurs = {k: v for k, v in d.items() if k != "sharp"}
        if not blurs:
            print(f"[skip] id '{sid}': no blurred shot")
            continue
        for tag, bp in sorted(blurs.items()):
            pairs.append((sid, tag, bp, d["sharp"]))
    return pairs


def resize_short(img, short):
    h, w = img.shape[:2]
    s = short / min(h, w)
    if abs(s - 1) < 1e-3:
        return img
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=interp)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/self_collected/raw")
    ap.add_argument("--out", default="data/self_collected/processed")
    ap.add_argument("--short-side", type=int, default=1080)
    ap.add_argument("--margin", type=int, default=16, help="extra crop margin (px) inside the valid region")
    ap.add_argument("--no-photometric", action="store_true")
    ap.add_argument("--min-ncc", type=float, default=0.85)
    ap.add_argument("--keep-flagged", action="store_true", help="keep pairs that failed the checks")
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    pairs = find_pairs(raw)
    if not pairs:
        raise SystemExit(f"no pairs found in {raw} - see the naming convention in this file's docstring")
    print(f"found {len(pairs)} blurred/sharp pairs ({len({p[0] for p in pairs})} signs)")

    rows = []
    for sid, tag, bp, sp in pairs:
        name = f"{sid}_{tag}"
        b = resize_short(imread(bp), args.short_side)
        s = resize_short(imread(sp), args.short_side)
        if b.shape[:2] != s.shape[:2]:
            # different orientation / aspect: bring the reference to the blurred frame size
            if (b.shape[0] > b.shape[1]) != (s.shape[0] > s.shape[1]):
                print(f"[warn] {name}: orientation differs between shots (portrait vs landscape)")
            s = cv2.resize(s, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_AREA)
        r = align_pair(b, s, margin=args.margin, photometric=not args.no_photometric, min_ncc=args.min_ncc)
        et_b, iso_b, model = exif_info(bp)
        et_s, iso_s, _ = exif_info(sp)
        try:
            est = estimate_psf_from_power(_welch(to_gray(r.blurred), 256, 128))
            L, th, c = est.length, est.theta, est.confidence
        except ValueError:
            L = th = c = float("nan")
        sh_b, sh_s = sharpness(r.blurred), sharpness(r.sharp_aligned)
        status = "ok" if r.ok else ("ok" if args.keep_flagged else "flagged")
        imwrite(out / "blur" / f"{name}.png", r.blurred)
        imwrite(out / "sharp" / f"{name}.png", r.sharp_aligned)
        diff = np.clip(np.abs(cv2.GaussianBlur(r.blurred, (0, 0), 3) - cv2.GaussianBlur(r.sharp_aligned, (0, 0), 3)) * 4, 0, 1)
        imwrite(out / "preview" / f"{name}.jpg",
                make_grid([r.blurred, r.sharp_aligned, diff], ["blurred", "sharp (aligned)", "low-pass diff x4"]))
        rows.append(dict(
            name=name, id=sid, level=tag, blur=f"blur/{name}.png", sharp=f"sharp/{name}.png",
            status=status, msg=r.msg, width=r.blurred.shape[1], height=r.blurred.shape[0],
            inliers=r.n_inliers, ecc=round(r.ecc, 4) if r.ecc == r.ecc else "", ncc_lowpass=round(r.ncc_lowpass, 4),
            gains=";".join(f"{g}/{o}" for g, o in r.gains), crop="%d,%d,%d,%d" % r.crop,
            est_L=round(L, 2), est_theta=round(th, 1), est_conf=round(c, 3),
            sharpness_blur=round(sh_b, 3), sharpness_ref=round(sh_s, 3),
            exposure_blur=et_b or "", exposure_sharp=et_s or "", iso_blur=iso_b or "", iso_sharp=iso_s or "",
            camera=model or "", src_blur=bp.name, src_sharp=sp.name))
        flag = "" if r.ok else f"   <-- {r.msg}"
        print(f"{name:20s} inliers={r.n_inliers:4d} ecc={r.ecc:.3f} ncc={r.ncc_lowpass:.3f} "
              f"L~{L:.1f}px theta~{th:.0f} sharp(blur/ref)={sh_b:.2f}/{sh_s:.2f}{flag}")
        if sh_b >= sh_s:
            print(f"   [warn] {name}: the 'blurred' shot is not blurrier than the reference - swapped files?")

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n_ok = sum(r["status"] == "ok" for r in rows)
    print(f"\n{n_ok}/{len(rows)} pairs usable -> {out}/manifest.csv   (check {out}/preview/*.jpg by eye!)")
    if n_ok < len(rows):
        print("flagged pairs are excluded from the benchmark; re-shoot them or pass --keep-flagged")


if __name__ == "__main__":
    main()
