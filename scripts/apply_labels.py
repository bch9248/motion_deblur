#!/usr/bin/env python
"""Rename raw self-collected photos according to data/self_collected/labels.csv.

labels.csv columns: src,id,tag,note
  src  original file stem (e.g. 3H6A1260)
  id   sign id (01, 02, ...), shared by the sharp shot and its blurred shots
  tag  sharp | walk | run | any other word (= blur-level tag) | delete
Rows with tag=delete are moved to raw/_unused/ (not erased). Every move is logged to
raw/_rename_log.csv, so `--undo` restores the original names.

  python scripts/apply_labels.py            # dry run: print what would happen
  python scripts/apply_labels.py --apply    # do it
  python scripts/apply_labels.py --undo     # put everything back
"""
import argparse
import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "self_collected"
EXTS = (".JPG", ".jpg", ".jpeg", ".JPEG", ".HEIC", ".heic", ".png", ".PNG")


def find(raw, stem):
    for e in EXTS:
        if (raw / f"{stem}{e}").exists():
            return raw / f"{stem}{e}"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=str(ROOT / "labels.csv"))
    ap.add_argument("--raw", default=str(ROOT / "raw"))
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--undo", action="store_true")
    a = ap.parse_args()
    raw = Path(a.raw)
    log = raw / "_rename_log.csv"

    if a.undo:
        if not log.exists():
            sys.exit("nothing to undo")
        for r in csv.DictReader(open(log)):
            dst, src = raw / r["dst"], raw / r["src"]
            if dst.exists() and not src.exists():
                src.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(dst, src)
        log.unlink()
        print("restored original names")
        return

    rows = [r for r in csv.DictReader(open(a.labels)) if r["src"].strip()]
    # checks
    errs, moves = [], []
    keep = [r for r in rows if r["tag"].strip().lower() != "delete"]
    names = Counter((r["id"].strip().zfill(2), r["tag"].strip().lower()) for r in keep)
    for k, n in names.items():
        if n > 1:
            errs.append(f"duplicate {k[0]}_{k[1]} ({n} files)")
    ids = {r["id"].strip().zfill(2) for r in keep}
    for i in sorted(ids):
        tags = [r["tag"].strip().lower() for r in keep if r["id"].strip().zfill(2) == i]
        if "sharp" not in tags:
            errs.append(f"id {i} has no sharp shot")
        if len(tags) < 2:
            errs.append(f"id {i} has no blurred shot")
    for r in rows:
        tag = r["tag"].strip().lower()
        if tag != "delete" and ("_" in tag or not tag.isalnum()):
            errs.append(f"{r['src']}: tag '{tag}' must be one word, no '_'")
        if tag != "delete" and not r["id"].strip():
            errs.append(f"{r['src']}: missing id")
        p = find(raw, r["src"].strip())
        if p is None:
            errs.append(f"{r['src']}: file not found in {raw}")
            continue
        if tag == "delete":
            dst = raw / "_unused" / p.name
        else:
            dst = raw / f"{r['id'].strip().zfill(2)}_{tag}{p.suffix.lower()}"
        moves.append((p, dst))
    listed = {r["src"].strip() for r in rows}
    for p in raw.iterdir():
        if p.is_file() and p.suffix in EXTS and p.stem not in listed:
            print(f"[warn] {p.name} not in labels.csv - left untouched")
    if errs:
        sys.exit("fix labels.csv first:\n  " + "\n  ".join(errs))

    n_del = sum(d.parent.name == "_unused" for _, d in moves)
    for s, d in moves:
        print(f"{s.name:16s} -> {d.relative_to(raw)}")
    print(f"\n{len(ids)} signs, {len(moves) - n_del - len(ids)} blurred shots, {n_del} moved to _unused/")
    if not a.apply:
        print("dry run - add --apply to rename")
        return
    (raw / "_unused").mkdir(exist_ok=True)
    with open(log, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["src", "dst"])
        for s, d in moves:
            shutil.move(s, d)
            w.writerow([s.relative_to(raw), d.relative_to(raw)])
    print(f"done (undo with: python scripts/apply_labels.py --undo)")


if __name__ == "__main__":
    main()
