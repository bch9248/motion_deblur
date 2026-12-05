"""Sanity tests (no dataset needed).  Run:  python -m pytest tests -q   or   python tests/test_pipeline.py"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deblur.datasets import apply_linear_blur  # noqa: E402
from deblur.metrics import psnr  # noqa: E402
from deblur.nafnet import build_nafnet, build_wg_nafnet  # noqa: E402
from deblur.psf import angle_error, estimate_psf, motion_psf  # noqa: E402
from deblur.wiener import WienerParams, to_gray, wiener_deconv, wiener_global, wiener_patchwise  # noqa: E402


def _test_image(h=512, w=768, seed=0):
    """Random 'natural-ish' image: smoothed noise + rectangles + text-like bars."""
    rng = np.random.default_rng(seed)
    import cv2
    img = cv2.GaussianBlur(rng.random((h, w, 3)).astype(np.float32), (0, 0), 6) * 0.5 + 0.25
    img = (img * 255).astype(np.uint8)  # OpenCV drawing needs uint8
    for _ in range(40):
        x, y = rng.integers(0, w - 60), rng.integers(0, h - 60)
        cv2.rectangle(img, (int(x), int(y)), (int(x + rng.integers(5, 60)), int(y + rng.integers(5, 60))),
                      (rng.random(3) * 255).tolist(), -1)
    for i in range(10):
        cv2.putText(img, "STOP 35 MPH", (20, 40 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    return img.astype(np.float32) / 255.0


def test_psf_sums_to_one():
    for L, th in [(1, 0), (5, 30), (17.5, 120)]:
        k = motion_psf(L, th)
        assert abs(k.sum() - 1) < 1e-5 and k.shape[0] % 2 == 1


def test_blind_estimate():
    img = _test_image()
    for L, th in [(9, 0), (15, 45), (25, 100), (35, 160)]:
        b, _ = apply_linear_blur(img, L, th, 0.003, 1)
        e = estimate_psf(to_gray(b))
        assert abs(e.length - L) < 2.0, (L, e.length)
        assert angle_error(e.theta, th) < 3.0, (th, e.theta)


def test_wiener_improves_psnr():
    img = _test_image()
    b, k = apply_linear_blur(img, 15, 30, 0.003, 1)
    oracle = np.clip(wiener_deconv(b, k, 0.01), 0, 1)
    glob, _ = wiener_global(b, WienerParams(lam=0.01))
    patch = wiener_patchwise(b, WienerParams(lam=0.01))
    p0 = psnr(b, img)
    assert psnr(oracle, img) > p0 + 1
    assert psnr(glob, img) > p0 + 1
    assert psnr(patch.restored, img) > p0 + 1
    assert patch.confidence.shape == img.shape[:2]


def test_wg_nafnet_zero_init_equals_nafnet(tmp_path=Path("/tmp")):
    torch.manual_seed(0)
    base = build_nafnet(32)
    for p in base.parameters():  # random non-zero weights (beta/gamma are zero by default)
        torch.nn.init.normal_(p, std=0.02)
    ck = tmp_path / "_tmp_nafnet.pth"
    torch.save({"params": base.state_dict()}, ck)
    wg = build_wg_nafnet(32, pretrained=str(ck))
    x = torch.rand(1, 3, 64, 96)
    extra = torch.rand(1, 4, 64, 96)
    with torch.no_grad():
        a = base(x)
        b = wg(torch.cat([x, extra], 1))
    assert torch.allclose(a, b, atol=1e-5)
    base.enable_tlc()
    with torch.no_grad():
        assert base(torch.rand(1, 3, 600, 520)).shape == (1, 3, 600, 520)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
