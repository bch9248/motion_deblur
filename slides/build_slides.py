"""Build the motion-deblur progress deck (native, editable PowerPoint shapes; drawing kit in pptkit.py).

  .venv/bin/python slides/build_slides.py            # project venv + `pip install python-pptx`
  .venv/bin/python slides/check_layout.py slides/motion_deblur_progress.pptx

Writes slides/motion_deblur_progress.pptx (4 slides) and its speaker notes to slides/motion_deblur_progress_notes.md:
  1. the artifact     : what motion blur is (B = K * I + n) and why it matters (a real sign, sharp vs. blurred)
  2. data & setup     : GoPro + self-collected pairs, capture protocol, preprocessing, sample pictures
  3. methods          : existing (global Wiener, NAFNet) vs. ours (patch-wise Wiener + C, Wiener-Guided NAFNet)
  4. current results  : blind patch-wise Wiener on GoPro and on the self-collected pairs (table + qualitative strips)

Everything is read at build time, so re-running after new experiments refreshes the deck:
  * GoPro numbers / grids    : results/gopro__*/summary.csv + grids/   (newest run that has wiener_patch)
  * self-collected numbers   : results/self__*/summary.csv + grids/    (placeholders until it exists)
  * self-collected samples   : data/self_collected/raw/<NN>_{sharp,walk,run}.jpg for SAMPLE_SIGNS (3 x 3 grid);
                               capture settings on slide 2 are read from their EXIF
Generated figures go to slides/media/deblur/.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from pptkit import (  # noqa: E402
    GREY,
    INK,
    MSO_SHAPE,
    PALE,
    PP_ALIGN,
    RED,
    STRONG,
    TEAL,
    arrow,
    link,
    Deck,
    box,
    bullets,
    rgb,
    table,
    text,
)

from deblur.io_utils import imread, imwrite  # noqa: E402
from deblur.psf import motion_psf  # noqa: E402

OUT = HERE / "motion_deblur_progress.pptx"
NOTES_OUT = HERE / "motion_deblur_progress_notes.md"  # speaker notes (kept out of the pptx, see KeynoteDeck)
MEDIA = HERE / "media" / "deblur"
RESULTS = ROOT / "results"
GOPRO = ROOT / "data" / "GOPRO_Large"
SELF_RAW = ROOT / "data" / "self_collected" / "raw"
SELF_PROC = ROOT / "data" / "self_collected" / "processed"
DECK_TITLE = "ECE 253 · Robust Visual Perception — motion-blur restoration"
GOPRO_SAMPLE = "GOPR0384_11_00/000001.png"  # scene used for the slide-1 illustration
DEMO_L, DEMO_THETA = 25.0, 30.0  # synthetic linear PSF drawn on slide 1
IMG_EXT = (".jpg", ".jpeg", ".png", ".heic", ".heif")
SAMPLE_SIGNS = ["10", "11", "13"]  # rows of the slide-2 sample grid
ARTIFACT_SIGN, ARTIFACT_CROP = "13_run", ((0.3, 0.72), (0.2, 0.8))  # slide-1 pair: x / y fractions
WG_SELF_EXAMPLE = "05_walk"  # self-collected example on the WG slide (a case with a clear gain)
SELF_EXAMPLE = "13_walk"  # self-collected example on slide 3 (a typical case: +0.55 dB)
METHOD_SIGN, METHOD_CROP = "11_walk", ((0.3, 0.7), (0.2, 0.8))  # methods-slide example: x / y fractions of crops
W_SLIDE = 13.333


# =====================================================================================================================
# results + media discovery
# =====================================================================================================================
def latest_run(dataset: str) -> Path | None:
    """Newest results/<dataset>__*/ (or results/<dataset>/) that has a summary.csv with a wiener_patch row."""
    runs = [p for p in RESULTS.glob(f"{dataset}*") if (p / "summary.csv").exists()
            and re.fullmatch(rf"{dataset}(__.*)?", p.name)]
    runs = [p for p in runs if any(r["method"] == "wiener_patch" for r in read_csv(p / "summary.csv"))]
    # prefer the run with the most methods (it has baselines to compare against), then the newest
    return max(runs, key=lambda p: (len(read_csv(p / "summary.csv")), p.stat().st_mtime), default=None)


def read_csv(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def summary(run: Path | None) -> dict[str, dict]:
    return {r["method"]: r for r in read_csv(run / "summary.csv")} if run else {}


def run_methods(run: Path) -> list[str]:
    cfg = run / "run_config.json"
    ms = json.loads(cfg.read_text()).get("methods") if cfg.exists() else None
    return ms or [r["method"] for r in read_csv(run / "summary.csv")]


def to_jpg(src: Path, name: str, max_side: int = 1400) -> Path:
    """EXIF-rotated, down-sized JPG copy in MEDIA (phone photos are 10+ MB, HEIC is not embeddable)."""
    dst = MEDIA / name
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
        im = imread(src)
        s = max_side / max(im.shape[:2])
        if s < 1:
            im = cv2.resize(im, (round(im.shape[1] * s), round(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        imwrite(dst, im)
    return dst


def grid_strip(run: Path, name: str, keep: list[str], example: str | None = None, zoom: tuple[float, float] = (0.5, 0.85)) -> Path | None:
    """Re-cut one benchmark grid (method panels | reference | confidence C) to the `keep` panels, centre-cropped by
    `zoom` = (width, height) fractions: tall crops keep detail visible and fill the slide height."""
    grids = sorted((run / "grids").glob("*.jpg"))
    if not grids:
        return None
    labels = run_methods(run) + ["reference"]
    if "wiener_patch" in labels or "wg_nafnet" in labels:
        labels.append("confidence C")
    pick = next((p for p in grids if p.stem == example), grids[min(1, len(grids) - 1)])
    g = cv2.cvtColor(cv2.imread(str(pick)), cv2.COLOR_BGR2RGB)
    pw = g.shape[1] // len(labels)
    tiles = []
    for lab in keep:
        if lab not in labels:
            continue
        i = labels.index(lab)
        t = g[:, i * pw:(i + 1) * pw]
        h, w = t.shape[:2]
        ch, cw = int(h * zoom[1]), int(w * zoom[0])
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        t = np.ascontiguousarray(t[y0:y0 + ch, x0:x0 + cw])
        _label(t, {"blurred": "blurred input", "wiener_patch": "patch-wise Wiener", "confidence C": "confidence C",
                   "reference": "sharp reference", "wg_nafnet": "WG-NAFNet (ours)",
                   "nafnet": "NAFNet"}.get(lab, lab))
        tiles.append(t)
        tiles.append(np.full((ch, 6, 3), 255, np.uint8))
    dst = MEDIA / name
    imwrite(dst, np.concatenate(tiles[:-1], axis=1).astype(np.float32) / 255)
    return dst


def _label(t: np.ndarray, lab: str):
    scale = max(t.shape[1] / 420, 0.5)
    (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale, 1)
    cv2.rectangle(t, (0, 0), (tw + int(10 * scale), th + int(12 * scale)), (0, 0, 0), -1)
    cv2.putText(t, lab, (int(5 * scale), th + int(5 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale,
                (255, 255, 255), max(1, int(scale)), cv2.LINE_AA)


def artifact_figures() -> dict[str, Path]:
    """Slide-1 figures: sharp crop I, PSF K, synthetic B = K * I + n (GoPro frame), and the aligned sharp / blurred
    crop of one self-collected sign (ARTIFACT_SIGN) to show what blur does to a real sign."""
    MEDIA.mkdir(parents=True, exist_ok=True)
    sharp = imread(GOPRO / "test" / GOPRO_SAMPLE.replace("/", "/sharp/"))
    y0, x0, n = 120, 480, 360
    k = motion_psf(DEMO_L, DEMO_THETA)
    rng = np.random.default_rng(0)
    b = np.clip(cv2.filter2D(sharp, -1, k, borderType=cv2.BORDER_REFLECT) + rng.normal(0, 0.005, sharp.shape), 0, 1)
    kk = cv2.resize(k / k.max(), (n, n), interpolation=cv2.INTER_NEAREST)
    out = {"I": sharp[y0:y0 + n, x0:x0 + n], "K": np.repeat(kk[..., None], 3, 2), "B": b[y0:y0 + n, x0:x0 + n]}
    for tag in ("sharp", "blur"):  # processed pairs are aligned, so one crop window fits both
        src = SELF_PROC / tag / f"{ARTIFACT_SIGN}.png"
        if src.exists():
            im = imread(src)
            h, w = im.shape[:2]
            (fx0, fx1), (fy0, fy1) = ARTIFACT_CROP
            out[f"sign_{tag}"] = im[int(fy0 * h):int(fy1 * h), int(fx0 * w):int(fx1 * w)]
    paths = {}
    for key, im in out.items():
        paths[key] = MEDIA / f"artifact_{key}.png"
        imwrite(paths[key], im)
    return paths


def method_figures() -> dict[str, Path]:
    """Methods-slide figures.
    global / patch: concept panels on a GoPro frame with synthetic camera-rotation blur (true PSF varies over the
    image); a line segment per grid cell shows the PSF used there (one PSF everywhere vs. a PSF per patch).
    B / IW / C: crops of one self-collected photo (METHOD_SIGN), its patch-wise Wiener result Î_W and confidence C,
    i.e. the three inputs of the Wiener-Guided NAFNet."""
    from deblur.wiener import WienerParams, wiener_patchwise

    src = SELF_PROC / "blur" / f"{METHOD_SIGN}.png"
    names = ("method_global", "method_patch", "method_B", "method_IW", "method_C")
    paths = {k[7:]: MEDIA / f"{k}.png" for k in names}
    if not src.exists():
        return {}
    if all(p.exists() and p.stat().st_mtime > max(src.stat().st_mtime, Path(__file__).stat().st_mtime)
           for p in paths.values()):
        return paths
    img = imread(src)
    params = WienerParams.from_dict(json.loads((ROOT / "configs" / "wiener.json").read_text()))
    res = wiener_patchwise(img, params)

    # concept panels: a GoPro frame with synthetic camera-rotation blur, so the true PSF really varies over the
    # image (tangential direction, length grows with distance from the rotation centre)
    sharp = imread(GOPRO / "test" / GOPRO_SAMPLE.replace("/", "/sharp/"))
    H, W = sharp.shape[:2]
    P, S = 128, 64
    cy, cx = H * 0.5, W * 0.5
    win = np.outer(np.hanning(P + 1)[:-1], np.hanning(P + 1)[:-1]).astype(np.float32)
    pad = P
    sp = cv2.copyMakeBorder(sharp, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    acc, wsum = np.zeros_like(sp), np.zeros(sp.shape[:2], np.float32)
    def true_psf(yc, xc):  # centre of a patch in image coords -> (L, θ)
        dy, dx = yc - cy, xc - cx
        r = np.hypot(dx, dy)
        return max(r * 0.045, 1.0), (np.degrees(np.arctan2(-dy, dx)) + 90) % 180
    for y in range(0, sp.shape[0] - P + 1, S // 2):
        for x in range(0, sp.shape[1] - P + 1, S // 2):
            L, th = true_psf(y - pad + P / 2, x - pad + P / 2)
            t = cv2.filter2D(sp[y:y + P, x:x + P], -1, motion_psf(L, th), borderType=cv2.BORDER_REFLECT)
            acc[y:y + P, x:x + P] += t * win[..., None]
            wsum[y:y + P, x:x + P] += win
    blur = (acc / np.maximum(wsum, 1e-6)[..., None])[pad:pad + H, pad:pad + W]
    base = cv2.addWeighted((np.clip(blur, 0, 1) * 255).astype(np.uint8), 0.7,
                           np.full((H, W, 3), 255, np.uint8), 0.3, 0)

    def seg(im, x, y, L, th, col, t):
        half = 6 + L * 1.6
        dx, dy = half * np.cos(np.deg2rad(th)), -half * np.sin(np.deg2rad(th))
        cv2.line(im, (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy)), col, t, cv2.LINE_AA)

    G = 160  # grid cell drawn on the panels
    centres = [(y, x) for y in range(G // 2, H, G) for x in range(G // 2, W, G)]
    Ls_all = [true_psf(y, x)[0] for y in range(G // 2, H, G) for x in range(G // 2, W, G)]
    Lg, Tg = float(np.median(Ls_all)), 0.0  # one frame-level PSF: a single length and direction for all cells
    g, pimg = base.copy(), base.copy()
    for im in (g, pimg):
        for y in range(G, H, G):
            cv2.line(im, (0, y), (W, y), (203, 213, 225), 1)
        for x in range(G, W, G):
            cv2.line(im, (x, 0), (x, H), (203, 213, 225), 1)
    for (y, x) in centres:
        seg(g, x, y, Lg, Tg, (220, 38, 38), 7)
        seg(pimg, x, y, *true_psf(y, x), (13, 148, 136), 7)
    imwrite(paths["global"], g.astype(np.float32) / 255)
    imwrite(paths["patch"], pimg.astype(np.float32) / 255)

    # crops for the network-input illustration
    h, w = img.shape[:2]
    (fx0, fx1), (fy0, fy1) = METHOD_CROP
    cy0, cy1, cx0, cx1 = int(fy0 * h), int(fy1 * h), int(fx0 * w), int(fx1 * w)
    cmap = cv2.applyColorMap((res.confidence * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[..., ::-1]
    for k, im in (("B", img), ("IW", res.restored), ("C", cmap.astype(np.float32) / 255)):
        imwrite(paths[k], im[cy0:cy1, cx0:cx1])
    return paths


# =====================================================================================================================
# drawing helpers
# =====================================================================================================================
def picture(s, path: Path, x: float, y: float, w: float | None = None, h: float | None = None):
    """Place an image at width w or height h (aspect kept); returns (w, h) in inches."""
    with Image.open(path) as im:
        a = im.height / im.width
    w, h = (w, w * a) if w is not None else (h / a, h)
    s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    return w, h


def fit(s, path: Path, x: float, y: float, w: float, h: float):
    """Image letter-boxed (centred, aspect kept) into the slot x, y, w, h."""
    with Image.open(path) as im:
        a = im.height / im.width
    pw, ph = (w, w * a) if w * a <= h else (h / a, h)
    s.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


def placeholder(s, x, y, w, h, title, hint):
    """Dashed slot for a picture or number that is not there yet."""
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.06
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb("F8FAFC")
    sh.line.color.rgb = rgb("94A3B8")
    sh.line.width = Pt(1.25)
    sh.line.dash_style = 4  # MSO_LINE.DASH
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, (t, size, col) in enumerate(((title, 12, GREY), (hint, 9, rgb("94A3B8")))):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text, r.font.size, r.font.bold, r.font.color.rgb, r.font.name = t, Pt(size), i == 0, col, "Arial"
    return sh


def caption(s, x, y, w, t, size=10, color=GREY, bold=False):
    return text(s, x, y, w, 0.28, t, size, color, bold=bold, align=PP_ALIGN.CENTER)


def card(s, x, y, w, h, color, head, items, size=12):
    bg = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    bg.adjustments[0] = 0.05
    bg.fill.solid()
    bg.fill.fore_color.rgb = PALE[color]
    bg.line.color.rgb = STRONG[color]
    bg.line.width = Pt(1.25)
    bg.shadow.inherit = False
    text(s, x + 0.15, y + 0.08, w - 0.3, 0.36, head, 15, INK, bold=True)
    bullets(s, x + 0.12, y + 0.48, w - 0.24, h - 0.55, items, size=size, gap=3)


def fmt(v, nd):
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "—"


# =====================================================================================================================
# slides
# =====================================================================================================================
def slide_artifact(d: Deck, fig: dict[str, Path]):
    s = d.slide("The artifact: motion blur", "Camera or object moves while the shutter is open → the image is "
                "smeared along the motion", section="1 · artifact",
                notes="Motion blur is one of the adverse conditions in our proposal. While the shutter is open the "
                      "camera moves, so every point is recorded as a short streak. Mathematically the blurred image "
                      "is the sharp image convolved with a motion kernel, plus noise. It matters because handheld and "
                      "vehicle cameras blur easily, and blur wipes out exactly the fine edges that sign reading and "
                      "object detection depend on: the example on the right is the same sign, standing still vs. "
                      "running past it.")
    xl, wl = 0.45, 5.6
    text(s, xl, 1.25, wl, 0.42, "What it is", 20, TEAL, bold=True)
    bullets(s, xl, 1.72, wl, 1.6, [
        "The camera (or the object) **moves during the exposure**, so every point is recorded as a short streak.",
        "In short: blurred image = **sharp image convolved with a motion kernel**, plus noise (right).",
    ], size=16, gap=8)
    text(s, xl, 3.45, wl, 0.42, "Why it matters", 20, TEAL, bold=True)
    bullets(s, xl, 3.92, wl, 2.8, [
        "Handheld and vehicle cameras blur easily: walking, driving, longer shutters in shade.",
        "It erases fine edges, so **sign text and shapes become unreadable** and detectors miss them.",
        "It happens at capture time, so **every later vision step** inherits the damage.",
    ], size=16, gap=8)

    # right, top: B = K * I + n
    x0, y0, t = 6.55, 1.3, 1.75
    for i, (key, lab) in enumerate((("I", "sharp image I"), ("K", "motion kernel K"), ("B", "blurred image B"))):
        x = x0 + i * (t + 0.5)
        picture(s, fig[key], x, y0, w=t)
        caption(s, x - 0.2, y0 + t + 0.04, t + 0.4, lab, size=11)
        if i < 2:
            text(s, x + t + 0.03, y0 + t / 2 - 0.3, 0.44, 0.5, "*" if i == 0 else "=", 30, TEAL, bold=True,
                 align=PP_ALIGN.CENTER)

    # right, bottom: the same real sign, sharp vs. blurred
    if "sign_sharp" in fig and "sign_blur" in fig:
        y1, w2 = 3.85, 2.85
        ci = capture_info()
        for j, (key, lab) in enumerate((("sign_sharp", "standing still"), ("sign_blur", "running past"))):
            x = x0 + j * (w2 + 0.3)
            _, h2 = picture(s, fig[key], x, y1, w=w2)
            caption(s, x, y1 + h2 + 0.04, w2, lab, size=11)
        text(s, x0, y1 - 0.36, 2 * w2 + 0.3, 0.32, f"Our photos: same sign, same {ci['shutter']} shutter", 12, INK,
             bold=True, align=PP_ALIGN.CENTER)
    return s


def capture_info() -> dict:
    """What the self-collected raw photos actually are (from the files + EXIF), so slide 2 never states the plan."""
    from PIL.ExifTags import IFD
    shots = [p for p in sorted(SELF_RAW.glob("*")) if p.suffix.lower() in IMG_EXT and re.match(r"\d+_", p.name)]
    ids = {p.name.split("_")[0] for p in shots}
    tags: dict[str, int] = {}
    cams, exps, isos, focals = set(), set(), set(), set()
    for p in shots:
        tag = p.stem.split("_", 1)[1]
        tags[tag] = tags.get(tag, 0) + 1
        with Image.open(p) as im:
            e = im.getexif()
            ex = e.get_ifd(IFD.Exif)
        cams.add(f"{e.get(271, '')} {e.get(272, '')}".strip())
        if ex.get(33434):
            exps.add(float(ex[33434]))
        if ex.get(34855):
            isos.add(int(ex[34855]))
        if ex.get(37386):
            focals.add(float(ex[37386]))
    model = sorted(cams)[0] if cams else ""
    if model.lower().startswith("canon canon"):
        model = model[6:]
    return dict(n_signs=len(ids), n_shots=len(shots), tags=tags, camera=model,
                shutter=", ".join(f"1/{round(1 / t)} s" for t in sorted(exps)) or "?",
                iso=", ".join(map(str, sorted(isos))) or "?",
                focal=(f"{min(focals):.0f}–{max(focals):.0f} mm" if focals else "?"))


def slide_data(d: Deck, fig: dict[str, Path]):
    s = d.slide("Data collection & setup", "A public benchmark with real blur + our own paired road-sign photos",
                section="2 · data",
                notes="GoPro gives real blurred/sharp pairs at 720p for a standard benchmark. Our self-collected set "
                      "targets the application: road signs, a sharp reference taken standing still and blurred shots "
                      "taken while walking / running past the same spot, all with the same shutter and ISO so camera "
                      "motion is the only change. Pairs are registered before computing PSNR / SSIM.")
    n_tr = len(list(GOPRO.glob("train/*/blur/*.png")))
    n_te = len(list(GOPRO.glob("test/*/blur/*.png")))
    gp = latest_run("gopro")
    n_eval = summary(gp).get("wiener_patch", {}).get("n", "200")
    ci = capture_info()
    lv = " / ".join(f"{ci['tags'][t]} {t}" for t in ("sharp", "walk", "run") if t in ci["tags"])

    xl, wl = 0.45, 5.55
    card(s, xl, 1.15, wl, 1.45, "blue", "GoPro (public benchmark)", [
        f"**{n_tr} train / {n_te} test** blurred–sharp pairs, 1280×720; **real** blur (averaged high-speed frames)",
        f"Evaluated on **{n_eval} evenly spaced test frames**; λ tuned on train only",
    ], size=12)
    card(s, xl, 2.72, wl, 2.2, "orange", f"Self-collected: {ci['n_signs']} road signs, {ci['n_shots']} shots", [
        f"Per sign: a **sharp** reference standing still + **walk** and **run** shots past the same spot ({lv})",
        f"**{ci['camera']}**, fixed **{ci['shutter']}, ISO {ci['iso']}** for every shot → only camera motion "
        "changes between sharp and blurred",
        f"Daylight street scenes, {ci['focal']} zoom, same framing, shots seconds apart",
    ], size=12)
    card(s, xl, 5.04, wl, 1.92, "teal", "Pairing & evaluation", [
        "Short side → 1080 px; SIFT + RANSAC homography → ECC refine",
        "Per-channel exposure match, crop to the common region; QC flags bad pairs",
        "Metrics: **PSNR / SSIM** (ECC-aligned), sharpness, run time",
    ], size=12)

    # 3 x 3 sample grid: rows = signs, columns = sharp / walk / run
    xg, yg, lab_w, gap = 6.2, 1.5, 0.42, 0.08
    cw = (W_SLIDE - 0.45 - xg - lab_w - 2 * gap) / 3
    ch = cw * 2 / 3
    cols = ["sharp", "walk", "run"]
    for j, t in enumerate(cols):
        text(s, xg + lab_w + j * (cw + gap), yg - 0.33, cw, 0.3, t, 13, INK, bold=True, align=PP_ALIGN.CENTER)
    for i, sid in enumerate(SAMPLE_SIGNS):
        y = yg + i * (ch + gap)
        text(s, xg, y + ch / 2 - 0.2, lab_w, 0.4, f"#{sid}", 12, GREY, bold=True, align=PP_ALIGN.CENTER)
        for j, t in enumerate(cols):
            x = xg + lab_w + j * (cw + gap)
            src = next((p for p in SELF_RAW.glob(f"{sid}_{t}.*") if p.suffix.lower() in IMG_EXT), None)
            if src:
                fit(s, to_jpg(src, f"self_{sid}_{t}.jpg"), x, y, cw, ch)
            else:
                placeholder(s, x, y, cw, ch, f"#{sid} · {t}", f"{sid}_{t}.jpg → data/self_collected/raw/")
    yb = yg + 3 * ch + 2 * gap
    text(s, xg, yb + 0.05, W_SLIDE - 0.45 - xg, 0.3,
         f"Self-collected samples (signs {', '.join('#' + x for x in SAMPLE_SIGNS)}), {ci['shutter']}, "
         f"ISO {ci['iso']}", 10, GREY, align=PP_ALIGN.CENTER, italic=True)
    return s


def slide_methods(d: Deck, mf: dict[str, Path]):
    s = d.slide("Methods: existing vs. ours", "Classical: one PSF → one PSF per patch  ·  Learning: blurred image "
                "only → blurred image + Wiener hints", section="3 · methods",
                notes="Two pairs. Classical: the standard Wiener filter assumes one blur kernel for the whole picture. "
                      "Real hand shake usually includes some rotation, so the blur direction and length change across "
                      "the image (left: one red kernel everywhere, right: the true kernel per cell). We estimate a "
                      "kernel for every patch from its spectrum, deblur each patch, blend them, and also output a "
                      "confidence map C that says where the estimate is reliable. Learning: the existing NAFNet only "
                      "sees the blurred image. Our version also gets the Wiener result and C as extra input channels, "
                      "so it gets a physics-based draft plus a map of where to trust it, and the network fixes the "
                      "rest. The new input weights start at zero, so before fine-tuning it is exactly the pretrained "
                      "NAFNet.")
    xa, xb, cw = 1.35, 7.2, 5.7  # column x positions, column width
    for x, t, col in ((xa, "Existing method (baseline)", "grey"), (xb, "Our proposed method", "teal")):
        box(s, x, 1.08, cw, 0.36, t, col, size=14, bold=True, strong=True, outline=False)
    for y, h, t in ((1.55, 2.2, "Classical"), (4.0, 2.95, "Learning")):
        box(s, 0.25, y, 1.0, h, t, "grey", size=11, bold=True)
    sep = s.shapes.add_connector(1, Inches(0.35), Inches(3.88), Inches(W_SLIDE - 0.35), Inches(3.88))
    sep.line.color.rgb, sep.line.width = rgb("CBD5E1"), Pt(1)

    # ---- row 1: global Wiener vs. patch-wise Wiener --------------------------------------------------------------
    iw = 3.2
    for x, key, cap in ((xa, "global", "one PSF used everywhere (red)"),
                        (xb, "patch", "its own PSF in every patch (teal)")):
        if key in mf:
            _, ih = picture(s, mf[key], x, 1.55, w=iw)
            caption(s, x, 1.55 + ih + 0.02, iw, cap, size=10)
    bullets(s, xa + iw + 0.12, 1.5, cw - iw - 0.12, 2.3, [
        "**Global Wiener**",
        "Estimates **one blur kernel (PSF)** for the whole image",
        "Real shake varies across the image → wrong PSF in many places → **ringing**",
    ], size=13, gap=5)
    bullets(s, xb + iw + 0.12, 1.5, cw - iw - 0.12, 2.3, [
        "**Patch-wise Wiener**",
        "Estimates **a PSF per patch** (from its spectrum), deblurs each, blends them",
        "Also outputs a **confidence map C**: where the PSF can be trusted",
    ], size=13, gap=5)
    text(s, xa, 3.6, 2 * cw + 0.15, 0.24, "Illustration: synthetic camera-rotation blur, so the true PSF changes "
         "across the frame; each segment = blur direction and length", 9, GREY, italic=True, align=PP_ALIGN.CENTER)

    # ---- row 2: NAFNet vs. Wiener-Guided NAFNet -------------------------------------------------------------------
    t1 = 1.45  # baseline: B -> NAFNet -> Î
    if "B" in mf:
        fit(s, mf["B"], xa, 4.05, t1, t1)
    caption(s, xa, 4.05 + t1 + 0.02, t1, "blurred B", size=10)
    n1 = box(s, xa + t1 + 0.55, 4.3, 1.55, 0.95, "NAFNet\npretrained", "blue", size=14)
    o1 = box(s, xa + t1 + 2.65, 4.55, 1.05, 0.45, "sharp Î", "green", size=12, bold=True)
    arrow(s, xa + t1 + 0.05, 4.78, xa + t1 + 0.5, 4.78)
    link(s, n1, o1)
    bullets(s, xa, 5.85, cw, 1.1, [
        "Input: **the blurred image only** (3 channels)",
        "A black box: no blur model inside",
    ], size=13, gap=4)

    t2, g2 = 0.8, 0.07  # ours: [B, Î_W, C] -> NAFNet -> Î
    for i, (key, lab) in enumerate((("B", "blurred B"), ("IW", "Wiener Î_W"), ("C", "confidence C"))):
        y = 4.0 + i * (t2 + g2)
        if key in mf:
            fit(s, mf[key], xb, y, t2, t2)
        text(s, xb + t2 + 0.06, y + t2 / 2 - 0.15, 1.15, 0.3, lab, 11, INK, bold=True)
    yc = 4.0 + 1.5 * t2 + g2
    n2 = box(s, xb + 2.5, yc - 0.6, 1.75, 1.2, "NAFNet\n+4 input channels\n(zero-init, fine-tuned)", "teal", size=14)
    o2 = box(s, xb + 4.65, yc - 0.23, 1.05, 0.45, "sharp Î", "green", size=12, bold=True)
    for i in range(3):
        y = 4.0 + i * (t2 + g2) + t2 / 2
        arrow(s, xb + 2.05, y, xb + 2.45, yc + (i - 1) * 0.3)
    link(s, n2, o2)
    text(s, xb, 6.6, cw, 0.42, "Wiener = physics-based draft, C = where to trust it, network fixes the rest",
         11, INK, italic=True)
    return s


def example_psnr(run: Path, name: str | None) -> str:
    """'blurred 18.1 → 18.6 dB' for one image of a run (the example shown in its strip)."""
    rows = [r for r in read_csv(run / "per_image.csv")] if run else []
    name = name or (sorted((run / "grids").glob("*.jpg"))[1].stem if run else None)
    v = {r["method"]: float(r["psnr"]) for r in rows if r["name"] == name}
    if {"blurred", "wiener_patch"} <= v.keys():
        return f"{name}: {v['blurred']:.2f} → {v['wiener_patch']:.2f} dB"
    return name or ""


def slide_results(d: Deck):
    lam = json.loads((ROOT / "configs" / "wiener.json").read_text())["lam"]
    s = d.slide("Current results: blind patch-wise Wiener", f"Classical, no learning; λ = {lam}, 256 px patches, "
                "50% overlap; same parameters on both datasets", section="4 · results",
                notes="Real GoPro blur is non-linear, so any linear-PSF Wiener filter loses PSNR against the blurred "
                      "input; patch-wise estimation with the confidence map recovers a large part of the global "
                      "baseline's loss. On our camera-shake photos it is about break-even overall and beats global "
                      "Wiener; per image it is mixed (up to +1.3 dB where the shake is close to a straight line, "
                      "losses where it is curved), so it needs to know where to trust itself. The confidence map C is the input "
                      "we will give to the Wiener-Guided NAFNet so the network knows where the Wiener estimate can be "
                      "trusted.")
    gp, sp = latest_run("gopro"), latest_run("self")
    g, sf = summary(gp), summary(sp)
    short = {"blurred": "Blurred input", "wiener_global": "Global Wiener (baseline)",
             "wiener_patch": "**Patch-wise Wiener (ours)**"}
    rows = [["Dataset", "Method", "n", "PSNR ↑", "SSIM ↑", "Sharpness", "s / img"]]
    ours, wins = [], []  # table rows of our method; (row, col, beats input too) cells where it beats the baseline
    for ds, sm in (("GoPro test", g), ("Self-collected", sf)):
        for i, m in enumerate(("blurred", "wiener_global", "wiener_patch")):
            r = sm.get(m)
            if r is None and sm:
                continue
            cells = [ds if i == 0 else "", short[m], r["n"] if r else "—", fmt(r and r["psnr"], 2),
                     fmt(r and r["ssim"], 3), fmt(r and r["sharpness"], 2),
                     fmt(r and r["time_s"], 1) if m != "blurred" else "—"]
            if m == "wiener_patch" and r:
                ours.append(len(rows))
                for col, k in ((3, "psnr"), (4, "ssim")):
                    base, inp = sm.get("wiener_global"), sm.get("blurred")
                    if base and float(r[k]) > float(base[k]):
                        also = bool(inp) and float(r[k]) > float(inp[k])
                        wins.append((len(rows), col))
                        cells[col] += "*" if also else ""
            rows.append(cells)
    gt = table(s, 0.45, 1.2, 7.45, rows, widths=[1.5, 2.3, 0.45, 0.8, 0.75, 0.9, 0.75], size=12, row_h=0.34)
    for i in ours:  # tint our rows
        for j in range(len(rows[0])):
            gt.cell(i, j).fill.solid()
            gt.cell(i, j).fill.fore_color.rgb = PALE["yellow"]
    for i, j in wins:  # bold red where we beat the baseline
        for run in gt.cell(i, j).text_frame.paragraphs[0].runs:
            run.font.bold, run.font.color.rgb = True, RED
    yl = 1.2 + 0.34 * len(rows) + 0.04
    legend = text(s, 0.45, yl, 7.45, 0.26, "", 10, INK)
    para = legend.text_frame.paragraphs[0]
    for t, col, b in (("Red bold", RED, True), (" = beats global Wiener;  ", INK, False),
                      ("*", RED, True), (" = also beats blurred input;  ", INK, False),
                      ("yellow", INK, True), (" = our method", INK, False)):
        run = para.add_run()
        run.text, run.font.size, run.font.bold, run.font.color.rgb, run.font.name = t, Pt(10), b, col, "Arial"
    text(s, 0.45, yl + 0.27, 7.45, 0.28, "PSNR in dB; self-collected metrics after ECC alignment; "
         "sharpness = gradient energy (ringing also raises it)",
         9, GREY, italic=True)

    # takeaways (computed from the numbers)
    def d_(sm, a, b, k="psnr"):
        return float(sm[a][k]) - float(sm[b][k])

    tk, need = [], {"blurred", "wiener_global", "wiener_patch"}
    sets = [(n, sm) for n, sm in (("GoPro", g), ("ours", sf)) if need <= sm.keys()]
    if sets:
        vs_base = [d_(sm, "wiener_patch", "wiener_global") for _, sm in sets]
        word = "Beats" if all(v > 0 for v in vs_base) else "Mixed vs."
        tk.append(f"**{word} baseline** on {'both' if len(sets) == 2 else sets[0][0]} "
                  f"({' / '.join(f'{v:+.1f} dB' for v in vs_base)})")
        tk.append("vs. input: " + ", ".join(
            f"**{d_(sm, 'wiener_patch', 'blurred'):+.1f} dB** {n}" for n, sm in sets))
    if not need <= sf.keys():
        tk.append("Our photos: **pending**")
    tk.append("**Next:** Wiener-Guided NAFNet")
    xr = 8.15
    text(s, xr, 1.15, 4.75, 0.4, "Takeaways", 18, INK, bold=True)
    bullets(s, xr, 1.65, 4.75, 2.3, tk, size=16, gap=12)

    # qualitative strips: one example per dataset
    yq, hq = 4.45, 2.2
    keep = ["blurred", "wiener_patch", "reference", "confidence C"]
    for i, (ds, run, ex) in enumerate((("GoPro", gp, None), ("Self-collected", sp, SELF_EXAMPLE))):
        x, w = 0.45 + i * 6.3, 6.15
        strip = grid_strip(run, f"strip_{ds.split('-')[0].lower()}.jpg", keep, ex) if run else None
        if strip:
            text(s, x, yq - 0.32, w, 0.3, f"{ds} · {example_psnr(run, ex)} (blurred → patch-wise)", 11, INK,
                 bold=True)
            fit(s, strip, x, yq, w, hq)
        else:
            text(s, x, yq - 0.32, w, 0.3, f"{ds} · qualitative example", 11, INK, bold=True)
            placeholder(s, x, yq, w, hq, "Self-collected qualitative result",
                        "filled from results/self__*/grids/ after the benchmark run")
    text(s, 0.45, yq + hq + 0.02, 12.4, 0.26, "Panels: blurred input | patch-wise Wiener | sharp reference | "
         "confidence C (bright = reliable PSF); centre crops", 9, GREY, italic=True, align=PP_ALIGN.CENTER)
    return s


def wg_val_curve() -> tuple[dict, dict] | None:
    """Validation PSNR of the fine-tune: iteration 0 (= pretrained NAFNet + zero-init guidance) vs. the final iter,
    parsed from logs/run_wg_all.log (16 held-out GoPro crops: 'synth' = re-blurred, 'real' = real GoPro blur)."""
    log = ROOT / "logs" / "run_wg_all.log"
    if not log.exists():
        return None
    v = {int(m.group(1)): eval(m.group(2)) for m in re.finditer(r"^iter (\d+): val (\{.*\})$", log.read_text(), re.M)}
    return (v[0], v[max(v)]) if 0 in v and len(v) > 1 else None


def example_psnr_wg(run: Path, name: str | None) -> str:
    rows = read_csv(run / "per_image.csv")
    name = name or sorted((run / "grids").glob("*.jpg"))[1].stem
    v = {r["method"]: float(r["psnr"]) for r in rows if r["name"] == name}
    if {"blurred", "wg_nafnet"} <= v.keys():
        return f"{name}: {v['blurred']:.2f} → {v['wg_nafnet']:.2f} dB"
    return name


def slide_results_wg(d: Deck):
    gp, sp = RESULTS / "gopro_wg", RESULTS / "self_wg"
    g, sf = summary(gp), summary(sp)
    curve = wg_val_curve()
    s = d.slide("Current results: Wiener-Guided NAFNet", "Pretrained NAFNet + guidance channels (patch-wise Wiener "
                "output and confidence C), fine-tuned 12k iterations on GoPro train", section="5 · results",
                notes="Wiener-Guided NAFNet gets the blurred image, the patch-wise Wiener result and the confidence "
                      "map C as input. Fine-tuning on synthetic smartphone-length blur raises validation PSNR on that "
                      "kind of blur by about 6 dB, while real GoPro blur stays unchanged. On the real GoPro test set "
                      "it is within 0.2 dB of the plain pretrained NAFNet, which was trained on GoPro. On our own "
                      "photos PSNR is not informative (the reference is a separate shot and the blurred input already "
                      "scores about the same), SSIM is slightly higher than NAFNet and the output is visibly sharper.")
    short = {"blurred": "Blurred input", "nafnet": "NAFNet (pretrained)", "wg_nafnet": "**WG-NAFNet (ours)**"}
    rows = [["Dataset", "Method", "n", "PSNR ↑", "SSIM ↑", "Sharpness", "s / img"]]
    ours, wins = [], []
    for ds, sm in (("GoPro test", g), ("Self-collected", sf)):
        for i, m in enumerate(("blurred", "nafnet", "wg_nafnet")):
            r = sm.get(m)
            cells = [ds if i == 0 else "", short[m], r["n"] if r else "—", fmt(r and r["psnr"], 2),
                     fmt(r and r["ssim"], 3), fmt(r and r["sharpness"], 2),
                     fmt(r and r["time_s"], 1) if m != "blurred" else "—"]
            if m == "wg_nafnet" and r:
                ours.append(len(rows))
                for col, k in ((3, "psnr"), (4, "ssim")):
                    base = sm.get("nafnet")
                    if base and float(r[k]) > float(base[k]):
                        wins.append((len(rows), col))
            rows.append(cells)
    gt = table(s, 0.45, 1.2, 7.45, rows, widths=[1.5, 2.3, 0.45, 0.8, 0.75, 0.9, 0.75], size=12, row_h=0.34)
    for i in ours:
        for j in range(len(rows[0])):
            gt.cell(i, j).fill.solid()
            gt.cell(i, j).fill.fore_color.rgb = PALE["yellow"]
    for i, j in wins:
        for run in gt.cell(i, j).text_frame.paragraphs[0].runs:
            run.font.bold, run.font.color.rgb = True, RED
    yl = 1.2 + 0.34 * len(rows) + 0.04
    legend = text(s, 0.45, yl, 7.45, 0.26, "", 10, INK)
    para = legend.text_frame.paragraphs[0]
    for t, col, b in (("Red bold", RED, True), (" = beats pretrained NAFNet;  ", INK, False),
                      ("yellow", INK, True), (" = our method", INK, False)):
        run = para.add_run()
        run.text, run.font.size, run.font.bold, run.font.color.rgb, run.font.name = t, Pt(10), b, col, "Arial"
    text(s, 0.45, yl + 0.27, 7.45, 0.28, "PSNR in dB; self-collected reference is a separate shot (aligned), so its PSNR "
         "is only indicative; s / img includes the Wiener step", 9, GREY, italic=True)

    def dv(sm, a, b, k="psnr"):
        return float(sm[a][k]) - float(sm[b][k])

    tk = []
    if curve:
        (v0, v1) = curve
        tk.append(f"**Re-blurred val:** {v0['synth']:.1f} → **{v1['synth']:.1f} dB** after fine-tune "
                  f"(real GoPro val {v0['real']:.1f} → {v1['real']:.1f})")
    if {"blurred", "nafnet", "wg_nafnet"} <= g.keys():
        tk.append(f"**GoPro:** {dv(g, 'wg_nafnet', 'blurred'):+.1f} dB vs. input, "
                  f"{dv(g, 'wg_nafnet', 'nafnet'):+.2f} dB vs. NAFNet")
    if {"blurred", "nafnet", "wg_nafnet"} <= sf.keys():
        tk.append(f"**Ours:** SSIM {dv(sf, 'wg_nafnet', 'nafnet', 'ssim'):+.3f} vs. NAFNet, "
                  f"sharpness {float(sf['wg_nafnet']['sharpness']):.0f} vs. {float(sf['nafnet']['sharpness']):.0f}")
    tk.append("**Next:** robustness to blur-length / noise")
    xr = 8.15
    text(s, xr, 1.15, 4.75, 0.4, "Takeaways", 18, INK, bold=True)
    bullets(s, xr, 1.65, 4.75, 2.6, tk, size=15, gap=10)

    yq, hq = 4.45, 2.2
    keep = ["blurred", "wg_nafnet", "reference", "confidence C"]
    for i, (ds, run, ex) in enumerate((("GoPro", gp, None), ("Self-collected", sp, WG_SELF_EXAMPLE))):
        x, w = 0.45 + i * 6.3, 6.15
        strip = grid_strip(run, f"strip_wg_{ds.split('-')[0].lower()}.jpg", keep, ex) if run.exists() else None
        if strip:
            text(s, x, yq - 0.32, w, 0.3, f"{ds} · {example_psnr_wg(run, ex)} (blurred → WG-NAFNet)", 11, INK,
                 bold=True)
            fit(s, strip, x, yq, w, hq)
        else:
            text(s, x, yq - 0.32, w, 0.3, f"{ds} · qualitative example", 11, INK, bold=True)
            placeholder(s, x, yq, w, hq, "qualitative result", "needs results/*_wg/grids/")
    text(s, 0.45, yq + hq + 0.02, 12.4, 0.26, "Panels: blurred input | WG-NAFNet | sharp reference | "
         "confidence C (bright = reliable PSF); centre crops", 9, GREY, italic=True, align=PP_ALIGN.CENTER)
    return s


def append_wg_slide() -> Path:
    """Add slide 5 to the existing deck without regenerating slides 1-4 (their result runs are not on every
    machine). Always starts from the pristine 4-slide copy, so re-running does not stack slides."""
    from pptx import Presentation
    base = HERE / "motion_deblur_progress_4slides.pptx"
    if not base.exists():
        base.write_bytes(OUT.read_bytes())
    d = KeynoteDeck(DECK_TITLE)
    d.prs = Presentation(str(base))
    d.n = len(d.prs.slides)
    slide_results_wg(d)
    d.prs.save(OUT)
    notes = NOTES_OUT.read_text() if NOTES_OUT.exists() else "# Speaker notes: motion-deblur progress deck\n"
    notes = re.split(r"\n## 5\. ", notes)[0].rstrip("\n")
    t, n = d.notes[-1]
    NOTES_OUT.write_text(f"{notes}\n\n## {d.n}. {t}\n\n{n}\n")
    return OUT


class KeynoteDeck(Deck):
    """Deck that keeps speaker notes out of the pptx: Keynote refuses to import ("invalid file format") the notes
    master / notes slides python-pptx generates. The notes are collected and written to NOTES_OUT instead."""

    def __init__(self, title: str):
        super().__init__(title)
        self.notes: list[tuple[str, str]] = []

    def slide(self, title, subtitle=None, section=None, notes=None):
        if notes:
            self.notes.append((title, notes))
        return super().slide(title, subtitle, section)

    def save_notes(self, path: Path):
        path.write_text("# Speaker notes: motion-deblur progress deck\n\n" + "\n\n".join(
            f"## {i}. {t}\n\n{n}" for i, (t, n) in enumerate(self.notes, 1)) + "\n")


def build() -> Path:
    fig = artifact_figures()
    d = KeynoteDeck(DECK_TITLE)
    slide_artifact(d, fig)
    slide_data(d, fig)
    slide_methods(d, method_figures())
    slide_results(d)
    if (RESULTS / "gopro_wg" / "summary.csv").exists():
        slide_results_wg(d)
    d.save(OUT)
    d.save_notes(NOTES_OUT)
    return OUT


if __name__ == "__main__":
    # --wg-only: keep slides 1-4 as they are and add slide 5 (WG-NAFNet results)
    print("wrote", append_wg_slide() if "--wg-only" in sys.argv else build())
