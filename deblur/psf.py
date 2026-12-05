"""Linear motion PSF model and blind PSF estimation from the log-magnitude spectrum.

Conventions
-----------
* Images are float32 in [0, 1], shape (H, W) or (H, W, 3).
* Motion angle ``theta`` is in degrees, measured counter-clockwise from the +x axis
  as seen on screen (y axis pointing up), in [0, 180).
* A linear motion PSF of length L is a line segment of L pixels through the kernel
  centre, value ~1/L on the segment (anti-aliased), summing to 1.

Blind estimation (Sec. 5.2 of the proposal)
-------------------------------------------
A linear motion PSF has spectrum K(w) = sinc-like along the motion direction and
constant across it, so log|B(u,v)| shows parallel dark stripes perpendicular to the
motion.  We

1. compute a (Welch-averaged) log power spectrum of a Hann-windowed patch,
2. take its Radon transform (mean along lines) over 180 angles.  Projecting along
   the stripes gives the profile with the largest variance -> motion angle theta,
   and the normalised height of that Radon peak is the confidence c in [0, 1],
3. along the motion direction the profile is log|K(s)| + smooth terms; log|sin(pi L s / N)|
   is periodic with period d = N / L, so the 1-D cepstrum of the profile has a negative
   peak at quefrency L  (i.e. L = N / d, the stripe spacing relation of the proposal).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from functools import lru_cache

import numpy as np
import scipy.fft as sfft
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter1d

# threads per FFT; set DEBLUR_FFT_WORKERS=1 when running several processes in parallel
FFT_WORKERS = int(os.environ.get("DEBLUR_FFT_WORKERS", "-1"))


# --------------------------------------------------------------------------------------
# PSF construction
# --------------------------------------------------------------------------------------
def motion_psf(length: float, theta_deg: float, size: int | None = None,
               oversample: int = 8) -> np.ndarray:
    """Anti-aliased linear motion PSF (odd-sized, centred, sums to 1)."""
    length = float(max(length, 1.0))
    if size is None:
        size = int(np.ceil(length)) + 2
        size += 1 - size % 2  # make odd
    c = size // 2
    if length <= 1.0 + 1e-6:
        k = np.zeros((size, size), np.float32)
        k[c, c] = 1.0
        return k
    t = np.deg2rad(theta_deg)
    # sample the continuous segment [-L/2, L/2] at its cell midpoints, so a horizontal PSF of
    # integer length L is (almost) a discrete box of L pixels with DFT zeros at N/L
    n = max(int(np.ceil(length * oversample)), 2)
    s = (np.arange(n) + 0.5) * (length / n) - length / 2.0
    xs = c + s * np.cos(t)
    ys = c - s * np.sin(t)  # image rows grow downwards
    k = np.zeros((size, size), np.float64)
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    fx = xs - x0
    fy = ys - y0
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                      (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi = np.clip(x0 + dx, 0, size - 1)
        yi = np.clip(y0 + dy, 0, size - 1)
        np.add.at(k, (yi, xi), w)
    k /= k.sum()
    return k.astype(np.float32)


def psf2otf(psf: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Zero-pad a centred PSF to ``shape`` and circularly shift its centre to (0, 0)."""
    h, w = psf.shape
    pad = np.zeros(shape, np.float64)
    pad[:h, :w] = psf
    pad = np.roll(pad, (-(h // 2), -(w // 2)), axis=(0, 1))
    return np.fft.fft2(pad)


# --------------------------------------------------------------------------------------
# Radon transform of a square spectrum (sparse "mean along lines" operator)
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _radon_operator(n: int, n_angles: int = 180, r_min: float = 3.0, r_frac: float = 0.75):
    """Sparse operator R: (n*n,) spectrum -> (n_angles, n_bins) line means.

    For angle theta (motion direction), bin s = round(u cos(theta) - v sin(theta)),
    i.e. we average the spectrum along lines *perpendicular* to the motion direction
    (parallel to the stripes).  u = column offset, v = row offset (fftshifted).
    """
    c = n // 2
    v, u = np.mgrid[0:n, 0:n]
    u = (u - c).astype(np.float64)
    v = (v - c).astype(np.float64)
    r = np.hypot(u, v)
    mask = (r >= r_min) & (r <= r_frac * c)
    pix = np.flatnonzero(mask)
    uu, vv = u.ravel()[pix], v.ravel()[pix]
    n_bins = n + 1  # s in [-c, c]
    thetas = np.deg2rad(np.arange(n_angles) * (180.0 / n_angles))
    rows, cols = [], []
    for a, t in enumerate(thetas):
        s = np.rint(uu * np.cos(t) - vv * np.sin(t)).astype(np.int64) + c
        rows.append(a * n_bins + s)
        cols.append(pix)
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    data = np.ones_like(rows, dtype=np.float32)
    R = sp.csr_matrix((data, (rows, cols)), shape=(n_angles * n_bins, n * n))
    counts = np.asarray(R.sum(axis=1)).ravel()
    inv = np.where(counts > 0, 1.0 / np.maximum(counts, 1), 0.0).astype(np.float32)
    R = sp.diags(inv) @ R
    return R.tocsr(), counts.reshape(n_angles, n_bins), n_bins


@lru_cache(maxsize=8)
def _hann2d(n: int) -> np.ndarray:
    w = np.hanning(n)
    return np.outer(w, w).astype(np.float32)


@lru_cache(maxsize=8)
def _radius_index(n: int) -> np.ndarray:
    c = n // 2
    v, u = np.mgrid[0:n, 0:n]
    return np.rint(np.hypot(u - c, v - c)).astype(np.int64)


def power_spectrum(gray_patch: np.ndarray) -> np.ndarray:
    """|FFT|^2 of a mean-removed, Hann-windowed square patch (fftshifted)."""
    n = gray_patch.shape[0]
    p = gray_patch.astype(np.float32) - gray_patch.mean()
    f = sfft.fft2(p * _hann2d(n), workers=FFT_WORKERS)
    return np.fft.fftshift(np.abs(f) ** 2)


# --------------------------------------------------------------------------------------
# Blind estimation
# --------------------------------------------------------------------------------------
@dataclass
class PSFEstimate:
    length: float          # pixels
    theta: float           # degrees in [0, 180)
    confidence: float      # [0, 1]
    radon_score: np.ndarray | None = None

    def psf(self) -> np.ndarray:
        return motion_psf(self.length, self.theta)


def estimate_psf_from_power(power: np.ndarray, l_min: float = 3.0, l_max: float = 64.0,
                            n_angles: int = 180, eps: float = 1e-8,
                            c_lo: float = 0.6, c_hi: float = 0.9) -> PSFEstimate:
    """Estimate (L, theta, confidence) from a (possibly Welch-averaged) power spectrum."""
    n = power.shape[0]
    assert power.shape == (n, n), "spectrum must be square"
    logS = np.log(power + eps * power.mean() + 1e-12).astype(np.float32)
    # remove the isotropic (radial) trend so only anisotropy remains for the angle search
    r = _radius_index(n)
    radial_mean = np.bincount(r.ravel(), logS.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    aniso = logS - radial_mean[r]

    R, counts, n_bins = _radon_operator(n, n_angles)
    proj = (R @ aniso.ravel()).reshape(n_angles, n_bins)
    valid = counts > 0
    # variance of each projection over its valid bins (weighted by line length)
    w = np.where(valid, counts, 0).astype(np.float64)
    mu = (proj * w).sum(1) / w.sum(1)
    score = ((proj - mu[:, None]) ** 2 * w).sum(1) / w.sum(1)
    # circular smoothing over angle (1 degree steps) for robustness
    score = gaussian_filter1d(score, 1.0, mode="wrap")
    a_best = int(np.argmax(score))
    theta = a_best * 180.0 / n_angles
    med = float(np.median(score))
    peak = float(score[a_best])
    # normalised Radon peak height in [0, 1]; isotropic (sharp / flat) spectra give ~0.5-0.65,
    # clean linear blur ~0.8-0.9, so re-map [c_lo, c_hi] -> [0, 1]
    peak_height = (peak - med) / (peak + 1e-12)
    confidence = float(np.clip((peak_height - c_lo) / (c_hi - c_lo), 0.0, 1.0))

    # ---- length from the cepstrum of the profile along the motion direction ----------
    # length profile uses (almost) the full disk so the stripe pattern spans a whole period
    RL, counts_l, _ = _radon_operator(n, n_angles, 1.0, 0.98)
    prof = RL[a_best * n_bins:(a_best + 1) * n_bins] @ logS.ravel()
    cnt = counts_l[a_best]
    good = cnt > 0
    s_idx = np.arange(n_bins)
    # fill empty bins (only possible at the very ends) by interpolation
    prof = np.interp(s_idx, s_idx[good], prof[good])
    prof = prof[:n]  # s = -c .. c-1  -> one full period of the DFT
    prof = np.fft.ifftshift(prof - prof.mean())  # put s = 0 at index 0 (no (-1)^q factor)
    ceps = np.fft.rfft(prof).real
    q_lo = max(int(np.floor(l_min)), 2)
    q_hi = min(int(np.ceil(l_max)), len(ceps) - 2)
    if q_hi <= q_lo:
        return PSFEstimate(1.0, theta, confidence, score)
    seg = ceps[q_lo:q_hi + 1]
    q = int(np.argmin(seg)) + q_lo
    # parabolic sub-sample refinement
    if q_lo < q < q_hi:
        y0, y1, y2 = ceps[q - 1], ceps[q], ceps[q + 1]
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0
        length = q + float(np.clip(off, -0.5, 0.5))
    else:
        length = float(q)
    return PSFEstimate(length, theta, confidence, score)


def estimate_psf(gray: np.ndarray, patch: int = 256, l_min: float = 3.0, l_max: float = 64.0,
                 stride: int | None = None) -> PSFEstimate:
    """Global blind estimate: Welch average of power spectra of overlapping patches."""
    h, w = gray.shape
    if min(h, w) < patch:
        patch = 1 << int(np.floor(np.log2(min(h, w))))
    stride = stride or patch // 2
    acc = np.zeros((patch, patch), np.float64)
    k = 0
    for y in range(0, h - patch + 1, stride):
        for x in range(0, w - patch + 1, stride):
            acc += power_spectrum(gray[y:y + patch, x:x + patch])
            k += 1
    return estimate_psf_from_power(acc / max(k, 1), l_min, l_max)


def angle_error(a: float, b: float) -> float:
    """Smallest absolute difference between two undirected angles (degrees)."""
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)
