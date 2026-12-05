from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".heic", ".heif"}


def imread(path: str | os.PathLike, exif: bool = True) -> np.ndarray:
    """Read an image as float32 RGB in [0, 1], honouring the EXIF orientation tag
    (smartphone portrait shots are stored rotated + a tag)."""
    path = str(path)
    if path.lower().endswith((".heic", ".heif")):
        try:
            import pillow_heif  # noqa: F401
            pillow_heif.register_heif_opener()
        except ImportError as e:
            raise RuntimeError("HEIC input needs `pip install pillow-heif` (or export as JPG)") from e
    im = Image.open(path)
    if exif:
        im = ImageOps.exif_transpose(im)
    im = im.convert("RGB")
    return np.asarray(im, dtype=np.float32) / 255.0


def imwrite(path: str | os.PathLike, img: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), arr)


def list_images(folder: str | os.PathLike) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)


def colorize(x: np.ndarray) -> np.ndarray:
    """[0,1] map -> RGB float image (viridis-like via OpenCV)."""
    u8 = np.clip(x * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(u8, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB) / 255.0


def make_grid(images: list[np.ndarray], labels: list[str], max_width: int = 2400) -> np.ndarray:
    """Horizontal labelled strip of equally sized images."""
    h, w = images[0].shape[:2]
    scale = min(1.0, max_width / (w * len(images)))
    tiles = []
    for im, lab in zip(images, labels):
        if im.ndim == 2:
            im = np.repeat(im[..., None], 3, 2)
        t = cv2.resize(im, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        t = (np.clip(t, 0, 1) * 255).astype(np.uint8).copy()
        cv2.rectangle(t, (0, 0), (min(t.shape[1], 12 + 11 * len(lab)), 26), (0, 0, 0), -1)
        cv2.putText(t, lab, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    return np.concatenate(tiles, axis=1).astype(np.float32) / 255.0
