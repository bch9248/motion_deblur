"""Registration of the standing-still sharp reference to the hand-held blurred shot.

The blurred frame is the observation (its PSF lives in its own coordinates), so it is never
warped; the sharp reference is warped onto it:

  1. SIFT matches between the blurred image and a Gaussian-blurred copy of the reference
     (blurring the reference makes the descriptors comparable), ratio test, RANSAC homography.
  2. ECC refinement (homography) on low-passed grey images - low frequencies are barely
     affected by motion blur, so this converges even for strong blur.
  3. Photometric matching: per-channel affine gain/bias fitted on low-passed images
     (smartphone auto-exposure / white balance differs between the two shots).
  4. Crop to the largest axis-aligned rectangle where the warped reference is valid.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class AlignResult:
    sharp_aligned: np.ndarray
    blurred: np.ndarray
    H: np.ndarray
    n_inliers: int
    ecc: float
    ncc_lowpass: float
    gains: tuple
    crop: tuple  # x0, y0, x1, y1 in the blurred frame
    ok: bool
    msg: str


def _gray_u8(img):
    return cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)


def _homography_sift(blurred, sharp, work=1000, ref_sigma=2.0):
    s = min(1.0, work / max(blurred.shape[:2]))
    gb = cv2.resize(_gray_u8(blurred), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gs = cv2.resize(_gray_u8(sharp), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gs = cv2.GaussianBlur(gs, (0, 0), ref_sigma)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    gb, gs = clahe.apply(gb), clahe.apply(gs)
    sift = cv2.SIFT_create(nfeatures=8000, contrastThreshold=0.01)
    kb, db = sift.detectAndCompute(gb, None)
    ks, ds = sift.detectAndCompute(gs, None)
    if db is None or ds is None or len(kb) < 8 or len(ks) < 8:
        return None, 0
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
    knn = matcher.knnMatch(ds, db, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < 0.8 * n.distance]
    if len(good) < 8:
        return None, len(good)
    src = np.float32([ks[m.queryIdx].pt for m in good]) / s
    dst = np.float32([kb[m.trainIdx].pt for m in good]) / s
    H, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 4.0 / s, maxIters=10000, confidence=0.999)
    if H is None:
        return None, 0
    return H, int(mask.sum())


def _ecc_refine(blurred, sharp, H0, work=960, sigma=3.0):
    s = min(1.0, work / max(blurred.shape[:2]))
    S = np.diag([s, s, 1.0])
    gb = cv2.resize(cv2.cvtColor(blurred, cv2.COLOR_RGB2GRAY), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gs = cv2.resize(cv2.cvtColor(sharp, cv2.COLOR_RGB2GRAY), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gb = cv2.GaussianBlur(gb, (0, 0), sigma)
    gs = cv2.GaussianBlur(gs, (0, 0), sigma)
    # ECC warp maps template(=blurred) coords -> input(=sharp) coords, i.e. inverse of H
    Hs = S @ H0 @ np.linalg.inv(S)
    warp = np.linalg.inv(Hs).astype(np.float32)
    warp /= warp[2, 2]
    try:
        cc, warp = cv2.findTransformECC(gb, gs, warp, cv2.MOTION_HOMOGRAPHY,
                                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6), None, 5)
    except cv2.error:
        return H0, float("nan")
    Hr = np.linalg.inv(S) @ np.linalg.inv(warp.astype(np.float64)) @ S
    return Hr / Hr[2, 2], float(cc)


def _inner_rect(H, w_src, h_src, w_dst, h_dst, margin):
    corners = np.float32([[0, 0], [w_src, 0], [w_src, h_src], [0, h_src]]).reshape(-1, 1, 2)
    q = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    x0 = max(q[0, 0], q[3, 0], 0) + margin
    x1 = min(q[1, 0], q[2, 0], w_dst) - margin
    y0 = max(q[0, 1], q[1, 1], 0) + margin
    y1 = min(q[2, 1], q[3, 1], h_dst) - margin
    x0, y0 = int(np.ceil(x0)), int(np.ceil(y0))
    x1, y1 = int(np.floor(x1)), int(np.floor(y1))
    # even sizes
    x1 -= (x1 - x0) % 2
    y1 -= (y1 - y0) % 2
    return x0, y0, x1, y1


def _photometric(sharp_w, blurred, valid, sigma=6.0):
    a = cv2.GaussianBlur(sharp_w, (0, 0), sigma)
    b = cv2.GaussianBlur(blurred, (0, 0), sigma)
    out = sharp_w.copy()
    gains = []
    for c in range(3):
        x = a[..., c][valid]
        y = b[..., c][valid]
        sel = (x > 0.02) & (x < 0.98) & (y > 0.02) & (y < 0.98)  # ignore clipped pixels
        if sel.sum() < 100:
            gains.append((1.0, 0.0))
            continue
        A = np.stack([x[sel], np.ones(sel.sum())], 1)
        g, o = np.linalg.lstsq(A, y[sel], rcond=None)[0]
        g = float(np.clip(g, 0.5, 2.0))
        o = float(np.clip(o, -0.2, 0.2))
        out[..., c] = sharp_w[..., c] * g + o
        gains.append((round(g, 4), round(o, 4)))
    return np.clip(out, 0, 1), tuple(gains)


def align_pair(blurred: np.ndarray, sharp: np.ndarray, margin: int = 16,
               photometric: bool = True, min_inliers: int = 25, min_ncc: float = 0.85) -> AlignResult:
    h, w = blurred.shape[:2]
    H0, n_in = _homography_sift(blurred, sharp)
    if H0 is None:
        # fall back to identity + ECC (works if the two shots are already close)
        H0, n_in = np.eye(3), 0
    H, cc = _ecc_refine(blurred, sharp, H0)
    sharp_w = cv2.warpPerspective(sharp, H, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    valid = cv2.warpPerspective(np.ones(sharp.shape[:2], np.uint8), H, (w, h), flags=cv2.INTER_NEAREST) > 0
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    gains = ((1, 0),) * 3
    if photometric:
        sharp_w, gains = _photometric(sharp_w, blurred, valid)
    x0, y0, x1, y1 = _inner_rect(H, sharp.shape[1], sharp.shape[0], w, h, margin)
    ok, msg = True, "ok"
    if x1 - x0 < w * 0.5 or y1 - y0 < h * 0.5:
        ok, msg = False, "overlap too small (re-shoot from the same spot)"
        x0, y0, x1, y1 = 0, 0, w - w % 2, h - h % 2
    sw = sharp_w[y0:y1, x0:x1]
    bl = blurred[y0:y1, x0:x1]
    a = cv2.GaussianBlur(cv2.cvtColor(sw, cv2.COLOR_RGB2GRAY), (0, 0), 4).ravel()
    b = cv2.GaussianBlur(cv2.cvtColor(bl, cv2.COLOR_RGB2GRAY), (0, 0), 4).ravel()
    ncc = float(np.corrcoef(a, b)[0, 1])
    if ok and n_in < min_inliers and not (cc == cc and cc > 0.9):
        ok, msg = False, f"few feature matches ({n_in}) and weak ECC"
    if ok and ncc < min_ncc:
        ok, msg = False, f"low-pass NCC {ncc:.3f} < {min_ncc} (misaligned / scene changed)"
    return AlignResult(sw, bl, H, n_in, cc, ncc, gains, (x0, y0, x1, y1), ok, msg)
