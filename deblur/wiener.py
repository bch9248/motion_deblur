"""Wiener deconvolution: the unmodified global baseline and the proposed
Blind Patch-Wise Wiener Deconvolution (Sec. 5.2, classical method).

    I_hat(u, v) = K*(u, v) / (|K(u, v)|^2 + lambda) * B(u, v)            (Eq. 5)

Baseline  : one PSF for the whole image (estimated blindly from the whole frame, since
            the true PSF is never observed) and one global FFT.
Proposed  : a separate blind PSF per overlapping patch; patch borders tapered before
            deconvolution; restored patches blended with Hann windows; a per-patch
            confidence c blended into a dense confidence map C.

Implementation choices beyond the proposal text (all switchable in WienerParams):
  * low-confidence patches fall back to the frame-level PSF (``low_conf_mode``),
  * the per-patch (L, theta) field is smoothed with a confidence-weighted 3x3 median
    (blur varies smoothly across the frame; this removes isolated wrong estimates),
  * if the whole frame shows no reliable linear blur (global confidence < ``no_blur_conf``)
    and a patch is also unreliable, that patch is left untouched (do no harm).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import scipy.fft as sfft

from .psf import FFT_WORKERS, PSFEstimate, estimate_psf_from_power, motion_psf, power_spectrum


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.astype(np.float32)
    return (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.float32)


def _otf(psf: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """rfft2 OTF of a centred PSF zero-padded to ``shape`` (centre moved to the origin)."""
    h, w = psf.shape
    pad = np.zeros(shape, np.float32)
    pad[:h, :w] = psf
    pad = np.roll(pad, (-(h // 2), -(w // 2)), axis=(0, 1))
    return sfft.rfft2(pad, workers=FFT_WORKERS)


def _ramp(n: int, k: int) -> np.ndarray:
    k = max(min(k, n // 2 - 1), 1)
    r = np.ones(n, np.float32)
    t = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, k, dtype=np.float32)))
    r[:k] = t
    r[-k:] = t[::-1]
    return r


def edgetaper(img: np.ndarray, psf: np.ndarray, K: np.ndarray | None = None) -> np.ndarray:
    """MATLAB-style edgetaper: blend the image with its circularly blurred version near the
    borders so the circular-convolution assumption of the FFT holds (no boundary ringing)."""
    h, w = img.shape[:2]
    if K is None:
        K = _otf(psf, (h, w))
    alpha = np.outer(_ramp(h, psf.shape[0]), _ramp(w, psf.shape[1]))
    x = img if img.ndim == 3 else img[..., None]
    F = sfft.rfft2(x, axes=(0, 1), workers=FFT_WORKERS)
    blurred = sfft.irfft2(F * K[..., None], s=(h, w), axes=(0, 1), workers=FFT_WORKERS)
    out = alpha[..., None] * x + (1 - alpha[..., None]) * blurred
    return out.astype(np.float32) if img.ndim == 3 else out[..., 0].astype(np.float32)


def wiener_deconv(img: np.ndarray, psf: np.ndarray, lam: float, taper: bool = True) -> np.ndarray:
    """Frequency-domain Wiener filter (Eq. 5).  The mean is removed first so the DC level
    (brightness) is preserved exactly."""
    h, w = img.shape[:2]
    K = _otf(psf, (h, w))
    if taper:
        img = edgetaper(img, psf, K)
    x = img if img.ndim == 3 else img[..., None]
    m = x.mean(axis=(0, 1), keepdims=True)
    G = np.conj(K) / (np.abs(K) ** 2 + lam)
    out = sfft.irfft2(sfft.rfft2(x - m, axes=(0, 1), workers=FFT_WORKERS) * G[..., None],
                      s=(h, w), axes=(0, 1), workers=FFT_WORKERS) + m
    out = out.astype(np.float32)
    return out if img.ndim == 3 else out[..., 0]


# --------------------------------------------------------------------------------------
# parameters
# --------------------------------------------------------------------------------------
@dataclass
class WienerParams:
    lam: float = 0.02            # ~ 1/SNR; tune on GoPro *train* with scripts/tune_lambda.py
    lam_global: float | None = None  # lambda for the global baseline (None -> lam)
    patch: int = 256             # patch size for PSF estimation / deconvolution
    stride: int = 128            # 50 % overlap -> periodic Hann windows sum to 1
    l_min: float = 3.0           # estimated L below this -> treated as sharp
    l_max: float = 64.0
    conf_min: float = 0.25       # patches below this use the fallback PSF
    low_conf_mode: str = "global"  # 'global' | 'identity' | 'keep'
    no_blur_conf: float = 0.3    # global confidence below this -> frame has no linear blur
    smooth_field: bool = True    # confidence-weighted 3x3 median of the (L, theta) field
    consistency: bool = True     # reject patch PSFs that disagree with a more confident frame PSF
    theta_tol: float = 10.0      # degrees
    length_tol: float = 0.3      # relative
    consistency_margin: float = 0.2  # patch may be this much less confident than the frame
    texture_min: float = 0.02    # gradient-magnitude std below this -> flat patch, c := 0

    @classmethod
    def from_dict(cls, d: dict) -> "WienerParams":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def _welch(gray: np.ndarray, P: int, S: int) -> np.ndarray:
    h, w = gray.shape
    if min(h, w) < P:
        raise ValueError(f"image smaller than patch size {P}")
    acc = np.zeros((P, P), np.float64)
    k = 0
    for y in range(0, h - P + 1, S):
        for x in range(0, w - P + 1, S):
            acc += power_spectrum(gray[y:y + P, x:x + P])
            k += 1
    return acc / k


# --------------------------------------------------------------------------------------
# baseline: global (spatially uniform) Wiener
# --------------------------------------------------------------------------------------
def wiener_global(img: np.ndarray, params: WienerParams | None = None,
                  est: PSFEstimate | None = None, psf: np.ndarray | None = None):
    """Unmodified Wiener: one PSF for the whole frame.  If ``psf`` is given it is used as-is
    (oracle / non-blind); otherwise it is estimated blindly from the whole frame (Welch-
    averaged spectrum).  No confidence gating - this is the unmodified method."""
    p = params or WienerParams()
    if psf is None:
        if est is None:
            est = estimate_psf_from_power(_welch(to_gray(img), p.patch, p.stride), p.l_min, p.l_max)
        if est.length < p.l_min:
            return img.copy(), est
        psf = est.psf()
    lam = p.lam_global if p.lam_global is not None else p.lam
    out = wiener_deconv(img, psf, lam, taper=True)
    return np.clip(out, 0, 1), est


# --------------------------------------------------------------------------------------
# proposed: blind patch-wise Wiener with Hann blending + confidence map
# --------------------------------------------------------------------------------------
@dataclass
class PatchResult:
    restored: np.ndarray                 # (H, W, 3) float32 in [0, 1]
    confidence: np.ndarray               # (H, W) float32 in [0, 1]
    global_est: PSFEstimate
    patches: list = field(default_factory=list)  # (y, x, L, theta, c, used)


def _periodic_hann(n: int) -> np.ndarray:
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)


def _smooth_field(Ls, Ts, Cs):
    """Confidence-weighted 3x3 median of L and (circular) median of theta."""
    gh, gw = Ls.shape
    L2, T2 = Ls.copy(), Ts.copy()
    for i in range(gh):
        for j in range(gw):
            sl = (slice(max(i - 1, 0), i + 2), slice(max(j - 1, 0), j + 2))
            l, t, c = Ls[sl].ravel(), Ts[sl].ravel(), Cs[sl].ravel() + 1e-3
            L2[i, j] = _wmedian(l, c)
            d = (t - Ts[i, j] + 90) % 180 - 90  # angles relative to the centre patch
            T2[i, j] = (Ts[i, j] + _wmedian(d, c)) % 180
    return L2, T2


def _wmedian(x, w):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][min(np.searchsorted(cw, cw[-1] / 2), len(x) - 1)])


def wiener_patchwise(img: np.ndarray, params: WienerParams | None = None) -> PatchResult:
    p = params or WienerParams()
    P, S = p.patch, p.stride
    h, w = img.shape[:2]
    pad = P // 2
    ph = (int(np.ceil((h + 2 * pad - P) / S)) * S + P) - (h + 2 * pad)
    pw = (int(np.ceil((w + 2 * pad - P) / S)) * S + P) - (w + 2 * pad)
    imp = cv2.copyMakeBorder(img, pad, pad + ph, pad, pad + pw, cv2.BORDER_REFLECT_101)
    gp = to_gray(imp)
    gmag = cv2.magnitude(cv2.Sobel(gp, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gp, cv2.CV_32F, 0, 1, ksize=3))
    Hp, Wp = gp.shape
    ys = list(range(0, Hp - P + 1, S))
    xs = list(range(0, Wp - P + 1, S))
    gh, gw = len(ys), len(xs)

    # ---- pass 1: per-patch spectra -> per-patch estimates; Welch mean -> frame PSF ------
    spectra = np.zeros((gh, gw, P, P), np.float32)
    acc = np.zeros((P, P), np.float64)
    nacc = 0
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            # the PSF is estimated from the analysis window shifted to lie fully inside the
            # real image (mirror padding would create fake spectral structure); the tile that
            # gets deconvolved is still the padded one at (y, x)
            yc = int(np.clip(y, pad, max(pad + h - P, pad)))
            xc = int(np.clip(x, pad, max(pad + w - P, pad)))
            spectra[i, j] = power_spectrum(gp[yc:yc + P, xc:xc + P])
            # Welch average only over patches fully inside the original image
            if pad <= y <= pad + h - P and pad <= x <= pad + w - P:
                acc += spectra[i, j]
                nacc += 1
    if nacc == 0:
        acc = spectra.reshape(-1, P, P).sum(0)
        nacc = gh * gw
    global_est = estimate_psf_from_power(acc / nacc, p.l_min, p.l_max)
    frame_blurred = global_est.confidence >= p.no_blur_conf

    Ls = np.zeros((gh, gw))
    Ts = np.zeros((gh, gw))
    Cs = np.zeros((gh, gw))
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            est = estimate_psf_from_power(spectra[i, j], p.l_min, p.l_max)
            c = est.confidence
            yc = int(np.clip(y, pad, max(pad + h - P, pad)))
            xc = int(np.clip(x, pad, max(pad + w - P, pad)))
            if float(gmag[yc:yc + P, xc:xc + P].std()) < p.texture_min:
                c = 0.0  # flat patch: its spectral stripes are noise
            Ls[i, j], Ts[i, j], Cs[i, j] = est.length, est.theta, c

    # ---- fallback for unreliable patches + spatial consistency --------------------------
    used = np.full((gh, gw), "patch", dtype=object)
    low = Cs < p.conf_min
    if p.low_conf_mode == "global":
        if frame_blurred:
            Ls[low], Ts[low], used[low] = global_est.length, global_est.theta, "global"
        else:
            Ls[low], used[low] = 0.0, "identity"
    elif p.low_conf_mode == "identity":
        Ls[low], used[low] = 0.0, "identity"
    if p.consistency and frame_blurred:
        # a patch PSF that disagrees with the frame PSF is only trusted if the patch is
        # more confident than the frame-level estimate (true spatially-varying blur lowers
        # the frame confidence, so genuine local PSFs still pass)
        dth = np.abs(((Ts - global_est.theta) + 90) % 180 - 90)
        dL = np.abs(Ls - global_est.length) / max(global_est.length, 1.0)
        bad = (~low) & ((dth > p.theta_tol) | (dL > p.length_tol)) & (Cs < global_est.confidence - p.consistency_margin)
        Ls[bad], Ts[bad], used[bad] = global_est.length, global_est.theta, "global"
    if p.smooth_field and gh * gw > 1:
        keep = Ls <= 0
        Ls_s, Ts_s = _smooth_field(np.where(keep, 0.0, Ls), Ts, np.where(keep, 0.0, Cs))
        Ls = np.where(keep, 0.0, Ls_s)
        Ts = Ts_s

    # ---- pass 2: deconvolve each patch and blend with periodic Hann windows -------------
    win = np.outer(_periodic_hann(P), _periodic_hann(P))
    out = np.zeros(imp.shape, np.float32)
    conf = np.zeros(imp.shape[:2], np.float32)
    wsum = np.zeros(imp.shape[:2], np.float32)
    psf_cache: dict = {}
    records = []
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            L, th, c = float(Ls[i, j]), float(Ts[i, j]), float(Cs[i, j])
            tile = imp[y:y + P, x:x + P]
            if L < p.l_min:
                rest = tile
            else:
                key = (round(L * 2) / 2, float(round(th)))
                if key not in psf_cache:
                    psf_cache[key] = motion_psf(*key)
                rest = wiener_deconv(tile, psf_cache[key], p.lam, taper=True)
            out[y:y + P, x:x + P] += rest * win[..., None]
            conf[y:y + P, x:x + P] += c * win
            wsum[y:y + P, x:x + P] += win
            records.append((y - pad, x - pad, L, th, c, used[i, j]))
    wsum = np.maximum(wsum, 1e-6)
    out = (out / wsum[..., None])[pad:pad + h, pad:pad + w]
    conf = (conf / wsum)[pad:pad + h, pad:pad + w]
    return PatchResult(np.clip(out, 0, 1).astype(np.float32),
                       np.clip(conf, 0, 1).astype(np.float32), global_est, records)
