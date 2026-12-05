#!/usr/bin/env python
"""Download the official NAFNet GoPro checkpoints (Google Drive files linked from
github.com/megvii-research/NAFNet) into weights/.

  python scripts/download_weights.py            # width64 (33.71 dB on GoPro), ~270 MB
  python scripts/download_weights.py --width 32 # smaller / faster (32.87 dB),  ~65 MB

If the download is blocked (Drive quota), open the 'view' link printed on failure in a
browser and save the .pth file into weights/.
"""
import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINKS = {
    64: ("NAFNet-GoPro-width64.pth", "1S0PVRbyTakYY9a82kujgZLbMihfNBLfC"),
    32: ("NAFNet-GoPro-width32.pth", "1Fr2QadtDCEXg6iwWX8OzeZLbHOx2t5Bj"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=64, choices=[32, 64])
    args = ap.parse_args()
    name, fid = LINKS[args.width]
    dst = ROOT / "weights" / name
    dst.parent.mkdir(exist_ok=True)
    view = f"https://drive.google.com/file/d/{fid}/view"
    if not dst.exists():
        url = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
        tmp = dst.with_suffix(".part")
        print(f"downloading {name} ...")
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
        except Exception as e:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            sys.exit(f"download failed ({e}). Get it manually: {view} -> {dst}")
        if tmp.stat().st_size < 1_000_000:  # got an HTML quota page instead of the file
            tmp.unlink()
            sys.exit(f"Drive refused the download. Get it manually: {view} -> {dst}")
        tmp.rename(dst)
    sys.path.insert(0, str(ROOT))
    from deblur.nafnet import build_nafnet
    build_nafnet(args.width, str(dst))  # strict key check
    print(f"OK: {dst} loads into NAFNet-width{args.width}")


if __name__ == "__main__":
    main()
