from __future__ import annotations

import cv2
import numpy as np
from skimage.metrics import structural_similarity

_LPIPS = None


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((np.clip(a, 0, 1) - np.clip(b, 0, 1)) ** 2))
    return 99.0 if mse < 1e-12 else 10.0 * np.log10(1.0 / mse)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    return float(structural_similarity(np.clip(a, 0, 1), np.clip(b, 0, 1), channel_axis=2,
                                       data_range=1.0, gaussian_weights=True, sigma=1.5,
                                       use_sample_covariance=False))


def lpips_dist(a: np.ndarray, b: np.ndarray, device: str = "cpu") -> float:
    """LPIPS (AlexNet). Returns NaN if the `lpips` package is not installed."""
    global _LPIPS
    try:
        import lpips
        import torch
    except ImportError:
        return float("nan")
    if _LPIPS is None:
        _LPIPS = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    ta = torch.from_numpy(a.transpose(2, 0, 1))[None].float().to(device) * 2 - 1
    tb = torch.from_numpy(b.transpose(2, 0, 1))[None].float().to(device) * 2 - 1
    with torch.no_grad():
        return float(_LPIPS(ta, tb).item())


def sharpness(img: np.ndarray) -> float:
    """No-reference sharpness: variance of the Laplacian of the luminance."""
    g = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_32F).var() * 1e3)


def align_translation(ref: np.ndarray, img: np.ndarray, max_iter: int = 100) -> np.ndarray:
    """Sub-pixel translational ECC alignment of ``ref`` to ``img`` (RealBlur-style
    evaluation, tolerates the residual misalignment of self-collected references)."""
    g1 = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY)
    g0 = cv2.cvtColor(ref.astype(np.float32), cv2.COLOR_RGB2GRAY)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(g1, g0, warp, cv2.MOTION_TRANSLATION,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iter, 1e-5),
                                       None, 5)
    except cv2.error:
        return ref
    if np.abs(warp[:, 2]).max() > 8:  # implausible -> keep as is
        return ref
    h, w = img.shape[:2]
    return cv2.warpAffine(ref, warp, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT)


def full_reference(out: np.ndarray, ref: np.ndarray, crop: int = 0, align: bool = False,
                   use_lpips: bool = False, device: str = "cpu") -> dict:
    if align:
        ref = align_translation(ref, out)
    if crop > 0:
        out = out[crop:-crop, crop:-crop]
        ref = ref[crop:-crop, crop:-crop]
    d = {"psnr": psnr(out, ref), "ssim": ssim(out, ref)}
    if use_lpips:
        d["lpips"] = lpips_dist(out, ref, device)
    return d
