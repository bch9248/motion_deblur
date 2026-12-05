"""Datasets: GoPro (real), GoPro re-blurred with the linear PSF model (synthetic),
self-collected pairs, and the Wiener-guided fine-tuning dataset."""
from __future__ import annotations

import csv
import random
from pathlib import Path

import cv2
import numpy as np

from .io_utils import imread, list_images
from .psf import motion_psf
from .wiener import WienerParams, wiener_patchwise


# --------------------------------------------------------------------------------------
# GoPro
# --------------------------------------------------------------------------------------
def gopro_pairs(root: str, split: str = "test", blur_dir: str = "blur") -> list[tuple[Path, Path]]:
    """Supports both layouts:
       GOPRO_Large/<split>/<sequence>/{blur,blur_gamma,sharp}/*.png   (official zip)
       <root>/<split>/{input,target}/*.png                             (flattened)"""
    base = Path(root) / split
    if not base.exists():
        raise FileNotFoundError(f"{base} not found. Download GoPro first (see README / scripts/download_data.sh).")
    if (base / "input").exists():
        bl = list_images(base / "input")
        return [(b, base / "target" / b.name) for b in bl]
    pairs = []
    for seq in sorted(p for p in base.iterdir() if p.is_dir()):
        bdir, sdir = seq / blur_dir, seq / "sharp"
        if not bdir.exists():
            continue
        for b in list_images(bdir):
            s = sdir / b.name
            if s.exists():
                pairs.append((b, s))
    if not pairs:
        raise RuntimeError(f"No GoPro pairs found under {base}")
    return pairs


def subsample(items: list, n: int) -> list:
    """Evenly spaced subset (keeps every sequence represented)."""
    if n <= 0 or n >= len(items):
        return items
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[i] for i in idx]


def synth_params(index: int, seed: int = 0, l_range=(5.0, 35.0), noise=0.005):
    rng = np.random.default_rng(seed * 100003 + index)
    return dict(length=float(rng.uniform(*l_range)), theta=float(rng.uniform(0, 180)),
                noise=float(noise), noise_seed=int(rng.integers(1 << 31)))


def apply_linear_blur(sharp: np.ndarray, length: float, theta: float, noise: float = 0.0,
                      noise_seed: int = 0, jpeg_q: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """B = K * I + n  (Eq. 2)."""
    k = motion_psf(length, theta)
    b = cv2.filter2D(sharp, -1, k, borderType=cv2.BORDER_REFLECT)
    if noise > 0:
        b = b + np.random.default_rng(noise_seed).normal(0, noise, b.shape).astype(np.float32)
    b = np.clip(b, 0, 1).astype(np.float32)
    if jpeg_q:
        u8 = cv2.cvtColor((b * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_q)])
        b = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    return b, k


class EvalSample(dict):
    """keys: name, blurred, sharp, (optional) psf_length, psf_theta"""


def iter_gopro(root, split="test", max_images=0, blur_dir="blur"):
    for b, s in subsample(gopro_pairs(root, split, blur_dir), max_images):
        yield EvalSample(name=f"{b.parent.parent.name}_{b.stem}", blurred_path=str(b), sharp_path=str(s))


def iter_gopro_synth(root, split="test", max_images=0, seed=0, l_range=(5.0, 35.0), noise=0.005):
    for i, (_, s) in enumerate(subsample(gopro_pairs(root, split), max_images)):
        p = synth_params(i, seed, l_range, noise)
        yield EvalSample(name=f"{s.parent.parent.name}_{s.stem}", sharp_path=str(s), synth=p)


def iter_self(root, max_images=0):
    """Processed self-collected pairs written by scripts/preprocess_self_collected.py."""
    root = Path(root)
    man = root / "manifest.csv"
    if not man.exists():
        raise FileNotFoundError(f"{man} missing - run scripts/preprocess_self_collected.py first")
    rows = list(csv.DictReader(open(man)))
    rows = [r for r in rows if r.get("status", "ok") == "ok"]
    for r in subsample(rows, max_images):
        yield EvalSample(name=r["name"], blurred_path=str(root / r["blur"]),
                         sharp_path=str(root / r["sharp"]), level=r.get("level", ""))


def load_sample(s: EvalSample) -> EvalSample:
    s = EvalSample(s)
    s["sharp"] = imread(s["sharp_path"])
    if "synth" in s:
        p = s["synth"]
        s["blurred"], _ = apply_linear_blur(s["sharp"], p["length"], p["theta"], p["noise"], p["noise_seed"])
        s["psf_length"], s["psf_theta"] = p["length"], p["theta"]
    else:
        s["blurred"] = imread(s["blurred_path"])
    return s


# --------------------------------------------------------------------------------------
# Fine-tuning dataset for Wiener-Guided NAFNet
# --------------------------------------------------------------------------------------
class WienerGuidedTrainSet:
    """GoPro *train* sharp frames re-blurred with random linear PSFs at smartphone-like
    lengths (+ noise + JPEG), mixed with a fraction of real GoPro blurred pairs.

    The guidance I_W and confidence C are computed with the *estimated* PSF (blind
    patch-wise Wiener), never the ground-truth PSF, so the network learns to correct the
    same estimation errors it sees at test time (Sec. 5.2)."""

    def __init__(self, gopro_root: str, crop: int = 256, context: int = 384,
                 l_range=(5.0, 35.0), noise_range=(0.0, 0.01), jpeg_range=(70, 95),
                 jpeg_prob: float = 0.7, real_ratio: float = 0.3,
                 wiener: WienerParams | None = None, length: int = 0):
        self.pairs = gopro_pairs(gopro_root, "train")
        self.crop, self.context = crop, max(context, crop)
        self.l_range, self.noise_range = l_range, noise_range
        self.jpeg_range, self.jpeg_prob = jpeg_range, jpeg_prob
        self.real_ratio = real_ratio
        self.wiener = wiener or WienerParams()
        self.length = length or len(self.pairs)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        rng = random.Random()
        bpath, spath = self.pairs[rng.randrange(len(self.pairs))]
        sharp = imread(spath, exif=False)
        H, W = sharp.shape[:2]
        C = self.context
        if rng.random() < self.real_ratio:
            blurred_full = imread(bpath, exif=False)
            y, x = rng.randrange(H - C + 1), rng.randrange(W - C + 1)
            s_ctx = sharp[y:y + C, x:x + C]
            b_ctx = blurred_full[y:y + C, x:x + C]
        else:
            L = rng.uniform(*self.l_range)
            th = rng.uniform(0, 180)
            m = int(np.ceil(L)) + 2  # margin so the blur near the crop border is physical
            y = rng.randrange(m, H - C - m + 1)
            x = rng.randrange(m, W - C - m + 1)
            big = sharp[y - m:y + C + m, x - m:x + C + m]
            q = rng.randint(*self.jpeg_range) if rng.random() < self.jpeg_prob else 0
            b_big, _ = apply_linear_blur(big, L, th, rng.uniform(*self.noise_range),
                                         rng.randrange(1 << 31), q)
            s_ctx = big[m:m + C, m:m + C]
            b_ctx = b_big[m:m + C, m:m + C]
        res = wiener_patchwise(b_ctx, self.wiener)
        stack = np.concatenate([b_ctx, res.restored, res.confidence[..., None], s_ctx], axis=2)
        cy, cx = rng.randrange(C - self.crop + 1), rng.randrange(C - self.crop + 1)
        stack = stack[cy:cy + self.crop, cx:cx + self.crop]
        if rng.random() < 0.5:
            stack = stack[:, ::-1]
        if rng.random() < 0.5:
            stack = stack[::-1]
        if rng.random() < 0.5:
            stack = stack.transpose(1, 0, 2)
        stack = np.ascontiguousarray(stack.transpose(2, 0, 1)).astype(np.float32)
        return stack[:7], stack[7:]
