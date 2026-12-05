#!/usr/bin/env python
"""Downstream validation (Sec. 5.5): YOLOv8m on blurred / restored / reference frames.

Ground truth, in order of preference:
  --labels DIR  : YOLO-format txt per image (<name>.txt, lines "cls cx cy w h" normalised,
                  COCO class ids, drawn on the *processed* blurred image), e.g. made with
                  labelImg / Roboflow / CVAT.
  otherwise     : pseudo-GT = YOLOv8m detections (conf >= --gt-conf) on the aligned sharp
                  reference.  Measures how much detection the blur destroys and how much
                  restoration recovers it.  (Note: COCO only has 'stop sign' and 'traffic
                  light' among signs, so speed-limit / crosswalk signs need manual labels
                  and a sign detector; the script reports whatever classes are present.)

Run run_benchmark.py with --save-images first, then:
  python scripts/eval_detection.py --data data/self_collected/processed --results results/self
"""
import argparse
import csv
from pathlib import Path

import numpy as np

import _common  # noqa: F401

GROUPS = {"pedestrian": {0}, "bicycle": {1}, "vehicle": {2, 3, 5, 7}, "traffic_sign": {9, 11}}
C2G = {c: g for g, cs in GROUPS.items() for c in cs}


def iou(a, b):
    x0, y0 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x1, y1 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def ap50(dets, gts):
    """dets: list of (img, score, box); gts: {img: boxes}. VOC all-point AP at IoU 0.5."""
    npos = sum(len(v) for v in gts.values())
    if npos == 0:
        return float("nan"), float("nan")
    dets = sorted(dets, key=lambda d: -d[1])
    used = {k: np.zeros(len(v), bool) for k, v in gts.items()}
    tp = np.zeros(len(dets))
    for i, (img, _, box) in enumerate(dets):
        g = gts.get(img, np.zeros((0, 4)))
        if len(g):
            o = iou(box[None], g)[0]
            j = int(np.argmax(o))
            if o[j] >= 0.5 and not used[img][j]:
                tp[i], used[img][j] = 1, True
    ctp = np.cumsum(tp)
    rec = ctp / npos
    prec = ctp / np.arange(1, len(dets) + 1)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])), float(rec[-1] if len(rec) else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/self_collected/processed")
    ap.add_argument("--results", default="results/self")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--model", default="yolov8m.pt")
    ap.add_argument("--gt-conf", type=float, default=0.5)
    ap.add_argument("--det-conf", type=float, default=0.25, help="threshold for the recall numbers")
    ap.add_argument("--imgsz", type=int, default=1280)
    args = ap.parse_args()
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("pip install ultralytics")
    model = YOLO(args.model)
    data, res = Path(args.data), Path(args.results)
    rows = list(csv.DictReader(open(data / "manifest.csv")))
    rows = [r for r in rows if r.get("status", "ok") == "ok"]
    names = [r["name"] for r in rows]

    def detect(path):
        r = model.predict(str(path), imgsz=args.imgsz, conf=0.001, verbose=False)[0]
        b = r.boxes
        return b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int), r.orig_shape

    # ---- ground truth ---------------------------------------------------------------------
    gts = {g: {} for g in GROUPS}
    for n in names:
        if args.labels:
            from PIL import Image
            W, H = Image.open(data / "blur" / f"{n}.png").size
            f = Path(args.labels) / f"{n}.txt"
            lines = [l.split() for l in open(f)] if f.exists() else []
            for g in GROUPS:
                gts[g][n] = np.array([[(float(cx) - float(w) / 2) * W, (float(cy) - float(h) / 2) * H,
                                       (float(cx) + float(w) / 2) * W, (float(cy) + float(h) / 2) * H]
                                      for c, cx, cy, w, h in lines if C2G.get(int(c)) == g]).reshape(-1, 4)
        else:
            xyxy, conf, cls, _ = detect(data / "sharp" / f"{n}.png")
            for g in GROUPS:
                sel = (conf >= args.gt_conf) & np.isin(cls, list(GROUPS[g]))
                gts[g][n] = xyxy[sel]
    print("GT objects:", {g: sum(len(v) for v in d.values()) for g, d in gts.items()},
          "(pseudo-GT from sharp reference)" if not args.labels else "(manual labels)")

    # ---- evaluate every variant -------------------------------------------------------------
    variants = {"blurred": data / "blur"}
    for d in sorted((res / "images").glob("*")):
        if d.is_dir() and d.name != "confidence":
            variants[d.name] = d
    if args.labels:
        variants["reference"] = data / "sharp"
    out_rows = []
    for vname, folder in variants.items():
        dets = {g: [] for g in GROUPS}
        for n in names:
            p = folder / f"{n}.png"
            if not p.exists():
                continue
            xyxy, conf, cls, _ = detect(p)
            for b, s, c in zip(xyxy, conf, cls):
                if c in C2G:
                    dets[C2G[c]].append((n, float(s), b))
        row = {"variant": vname}
        aps = []
        for g in GROUPS:
            a, _ = ap50(dets[g], gts[g])
            _, r = ap50([d for d in dets[g] if d[1] >= args.det_conf], gts[g])
            if a == a:
                row[f"AP50_{g}"], row[f"recall_{g}"] = round(a, 4), round(r, 4)
                aps.append(a)
        row["mAP50"] = round(float(np.mean(aps)), 4) if aps else ""
        out_rows.append(row)
        print(row)
    keys = list(dict.fromkeys(k for r in out_rows for k in r))
    with open(res / "detection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(out_rows)
    print(f"-> {res / 'detection.csv'}")


if __name__ == "__main__":
    main()
