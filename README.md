# Motion-Blur Restoration — ECE 253 project, motion-blur part

This repo implements the **kinematic motion blur** part of *Robust Visual Perception under Adverse
Conditions* (Sec. 3.2, 4.1, 5.2 of the proposal): two proposed methods, their unmodified baselines,
a ready-to-run benchmark on GoPro, and a ready-to-run pipeline for our self-collected
road-sign pairs.

| | unmodified baseline | **proposed (modified)** |
|---|---|---|
| classical | `wiener_global`: Wiener deconvolution, one blind PSF for the whole frame | **`wiener_patch`: Blind Patch-Wise Wiener deconvolution + confidence map C** |
| learning  | `nafnet`: pretrained GoPro NAFNet (width 64, TLC)                     | **`wg_nafnet`: Wiener-Guided NAFNet, input `[B, Î_W, C]`, fine-tuned** |

Blur model (Eq. 2): `B = K * I + n`, where `K` is a linear motion PSF with length `L` and angle `θ`.

---

## 1. The two proposed approaches

### 1.1 Blind Patch-Wise Wiener Deconvolution (classical) — `deblur/psf.py`, `deblur/wiener.py`

1. **Blind PSF estimation from the spectrum.** For each patch (256×256, Hann-windowed) we compute
   `log|B(u,v)|`. A linear PSF makes dark parallel stripes perpendicular to the motion.
   * **θ**: a Radon transform (mean along lines, 180 angles) of the anisotropic part of the log
     spectrum. Projecting *along* the stripes gives the largest variance, so `θ = argmax`.
   * **L**: along the motion direction the profile is `log|sin(πLs/N)| + smooth terms`, which is
     periodic with stripe spacing `d = N/L`. Its 1-D cepstrum has a negative peak at quefrency `L`
     (the same as `L ≈ N/d` in the proposal), refined to sub-pixel precision.
   * **confidence c ∈ [0,1]**: the normalised height of the Radon peak, re-mapped so isotropic
     spectra (sharp or flat patches) map to about 0. Flat patches are forced to `c = 0`.
2. **Wiener restoration per patch** (Eq. 5): `Î = K*/(|K|²+λ) · B`, with the mean removed so
   brightness is kept exactly. λ is tuned on GoPro *train* (`scripts/tune_lambda.py`).
3. **Spatially varying blur.** Patches overlap by 50%. Borders are *edge-tapered* before the FFT to
   stop boundary ringing. Restored patches are blended with periodic Hann windows (no seams), and the
   per-patch `c` values are blended the same way into a dense **confidence map C**.
4. Robustness choices we added (all switchable in `configs/wiener.json`):
   * low-confidence patches use the frame-level (Welch-averaged) PSF;
   * a patch PSF that disagrees with a clearly more confident frame PSF is rejected;
   * a confidence-weighted 3×3 median smooths the (L, θ) field;
   * if the whole frame has no reliable linear blur, unreliable patches are left untouched.

### 1.2 Wiener-Guided NAFNet (learning) — `deblur/nafnet.py`, `scripts/train_wg_nafnet.py`

* NAFNet re-implemented so it matches the official GoPro checkpoints key-for-key. It uses SimpleGate
  `X1⊙X2` and SCA `X·W·pool(X)`, plus TLC local pooling at test time like the official `NAFNetLocal`.
* **Input = concat[B, Î_W, C] (7 channels)**, output `Î = B + N_φ([B, Î_W, C])` (Eq. 7).
  Only the first conv changes, and its 4 new input channels are **zero-initialised**, so iteration 0
  equals the pretrained model exactly (checked in `tests/`).
* **Fine-tuning data:** GoPro *train* sharp frames re-blurred with random linear PSFs at
  smartphone-like lengths (5–35 px at 720p ≈ 7–50 px at 1080p), plus noise and JPEG compression.
  30% real GoPro pairs are mixed in so the model does not forget real non-linear blur
  (`--real-ratio`). **Î_W and C are computed with the *estimated* PSF**, never the ground truth, so
  the network learns to fix the same estimation errors it will see at test time. Training uses a
  PSNR loss, AdamW and a cosine LR schedule.

---

## 2. Setup

```bash
cd motion_deblur
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_weights.py              # NAFNet-GoPro-width64.pth -> weights/
python scripts/download_weights.py --width 32   # optional, smaller/faster model
bash scripts/download_data.sh                   # GoPro (~9 GB) -> data/GOPRO_Large/
python tests/test_pipeline.py                   # sanity tests (~1 min)
```

## 3. Benchmark (public data: GoPro)

```bash
# (optional, recommended once) tune lambda on GoPro *train*, writes configs/wiener.json
python scripts/tune_lambda.py --root data/GOPRO_Large --n 40

# A) real GoPro blur: all 4 methods (wg_nafnet is added once you have a checkpoint)
python scripts/run_benchmark.py --dataset gopro --root data/GOPRO_Large --max-images 200

# B) GoPro sharp frames re-blurred with the linear PSF model: adds the oracle-PSF Wiener upper
#    bound and reports the PSF-estimation error (L in px, theta in degrees)
python scripts/run_benchmark.py --dataset gopro_synth --root data/GOPRO_Large --max-images 200

# C) fine-tune the Wiener-Guided NAFNet (GPU: DSMLP / Colab; ~20k iterations)
python scripts/train_wg_nafnet.py --gopro-root data/GOPRO_Large \
       --pretrained weights/NAFNet-GoPro-width64.pth --iters 20000 --batch 8 --workers 8 --amp

# D) full comparison including the proposed learned method
python scripts/run_benchmark.py --dataset gopro --root data/GOPRO_Large \
       --wg-ckpt checkpoints/wg_nafnet/best.pth
```

`--max-images 0` uses all 1111 test images. Outputs go to `results/<dataset>/`:
`summary.md` / `summary.csv` (PSNR, SSIM, optional `--lpips`, sharpness, runtime per method),
`per_image.csv`, `psf_estimates.csv`, `grids/*.jpg` (side-by-side strips with the confidence map), and,
with `--save-images`, every restored frame.

**Runtime notes.** Patch-wise Wiener takes about 4–6 s per 720p frame per CPU core. The benchmark
runs it in `--workers` processes. NAFNet-64 takes about 1 s per frame on a CUDA GPU and 5–10 s on an
Apple-silicon Mac (MPS). Use `--tile 512` if you run out of GPU memory, and `--width 32` with the
width-32 checkpoint for a faster run. Training needs a CUDA GPU.

### run wg
```
bash scripts/run_wg_all.sh
```
## 4. Self-collected data (ready to run once you add the JPGs)

1. Copy the photos into `data/self_collected/raw/`, named
   `01_sharp.jpg 01_blur.jpg … 20_sharp.jpg 20_blur.jpg`. Several blur levels per sign also work:
   `01_walk.jpg 01_run.jpg`. Any suffix other than `sharp` becomes the blur-level tag.
2. Pre-process (EXIF rotation → short side 1080 px → SIFT+RANSAC homography → ECC refinement →
   per-channel exposure matching → crop to the common valid region → quality checks):
   ```bash
   python scripts/preprocess_self_collected.py
   ```
   **Open `data/self_collected/processed/preview/*.jpg`.** The "low-pass diff" panel should be almost
   black. Pairs that fail the checks are flagged in `manifest.csv` and left out (`--keep-flagged`
   keeps them). The script also prints the estimated blur length `L` of every shot.
3. Benchmark (reference ↔ output are ECC-aligned for metrics by default, RealBlur-style):
   ```bash
   python scripts/run_benchmark.py --dataset self --root data/self_collected/processed \
          --wg-ckpt checkpoints/wg_nafnet/best.pth --tile 512 --save-images
   ```
   `summary.md` also breaks results down by blur level (walk / run …).
4. Downstream detection (Sec. 5.5, YOLOv8m). Pseudo-GT comes from detections on the sharp reference,
   or from your own labels via `--labels DIR` (YOLO txt, COCO ids, drawn on the processed blurred images):
   ```bash
   python scripts/eval_detection.py --data data/self_collected/processed --results results/self
   ```
5. One image with no reference: `python scripts/demo.py photo.jpg [--ref sharp.jpg] [--wg-ckpt …]`.

---

## 5. What to keep in mind when you collect the 20 pairs

**The pair has to differ only by blur.** Everything else (position, zoom, exposure, scene) must match,
or the PSNR/SSIM numbers measure misalignment instead of deblurring.

**Camera settings**
* Use a **manual / Pro camera mode** (iPhone: Halide, ProCamera or Lightroom; Android: built-in Pro
  mode). Fix **shutter speed and ISO** and lock focus/exposure for both shots of a pair. In auto mode,
  daylight shutters (about 1/1000 s) give almost no blur.
* Use **one fixed shutter speed and ISO for all shots of a sign** (sharp, walk and run), e.g.
  **1/30 s**. Then the only thing that changes is camera motion, so exposure, noise and JPEG
  processing match, and blur grows from walk to run purely because of speed. If the run shot
  blurs too much (estimated L > 64 px), shorten the shutter (e.g. 1/60 s) for *all* shots of that
  sign and retake them all. Lower the ISO to keep brightness normal.
* The sharp reference at 1/30 s must not have hand shake: brace the phone against a pole or your
  body, use the volume button or a 2 s timer, and take 3–5 shots, keeping the sharpest. Shoot in shade or on overcast days, not at
  night, so you don't mix in the low-light artifact (that is a teammate's part).
* **Turn off** Night mode, Live Photo, HDR / Smart HDR (if possible), Action mode / video stabilisation,
  Portrait mode, filters and beauty modes. Multi-frame fusion *removes* blur, which defeats the experiment.
* **Stay on the 1× main lens** and don't zoom. Phones switch lenses at some zoom levels and in close
  focus, and both shots must use the same lens. Keep the same orientation (landscape recommended) for both shots.

**Geometry**
* **Mark a spot** (pavement crack, line). Take the moving shot as you pass the mark, then stand on the
  mark and take the sharp reference with the same framing. The aligner handles small shifts and
  rotations but not big viewpoint changes.
* Take the pair **within a few seconds**, so lighting, clouds and parked cars don't change.
  **No moving objects** (cars, people) in the frame between the two shots.
* Let the sign fill **about 20–40% of the frame**, with some textured background (buildings, trees,
  pavement). Texture helps both alignment and blind PSF estimation. Avoid frames that are mostly sky.
* **Blur size:** aim for roughly **10–30 px (walk)** and **30–60 px (run)** at 1080p. The estimator
  searches L ≤ 64 px. The preprocessing prints the estimated L per shot, so check that it grows from walk to run.
* Vary the **motion direction** across signs: walking past sideways (horizontal blur), raising or
  lowering the phone (vertical), diagonal. A few with a slight **rotation** are good for showing the
  patch-wise method. Fast panning adds rolling-shutter skew, which the linear model doesn't cover. That's fine, but note it.
* Take **2–3 blurred attempts per sign** and keep the best (blur clearly visible, but the sign still
  in frame).

**Content**
* Include several **stop signs** (and traffic lights) in the 20. They are COCO classes, so YOLOv8
  pseudo-GT and recall work with no labelling. Speed-limit and crosswalk signs need manual boxes
  (`--labels`).
* Shoot in daylight, away from bright light sources (flare is another teammate's artifact).

**Files**
* Keep the **original JPG/HEIC** and transfer by cable, AirDrop, or Google Drive / Photos "original
  quality". **Don't** send via WhatsApp/Line/WeChat/iMessage-SMS: they recompress and strip EXIF.
* Don't crop, rotate, or edit. The script uses the EXIF orientation and exposure fields.
* Name files `NN_sharp.jpg` + `NN_blur.jpg` (or `NN_walk.jpg`, `NN_run.jpg`), using the same `NN` for one sign.
* After running the preprocessing, **look at the previews**. Re-shoot any pair it flags (low NCC, too
  few matches, too little overlap) or that prints the "swapped files?" warning.

---

## 6. Repo layout

```
deblur/
  psf.py        motion PSF, Radon/cepstrum blind estimation, confidence
  wiener.py     global Wiener (baseline) and blind patch-wise Wiener (proposed)
  nafnet.py     NAFNet (official-compatible, TLC), Wiener-Guided NAFNet, tiled inference
  datasets.py   GoPro / GoPro-synthetic / self-collected loaders, fine-tuning dataset
  align.py      sharp→blurred registration for self-collected pairs
  metrics.py    PSNR, SSIM, LPIPS, sharpness, ECC translation alignment
  io_utils.py   EXIF-aware I/O, comparison grids
scripts/
  run_benchmark.py            main benchmark (all methods, all datasets)
  preprocess_self_collected.py
  train_wg_nafnet.py          fine-tune the proposed network
  tune_lambda.py              tune Wiener lambda on GoPro train
  eval_detection.py           YOLOv8m mAP50 / recall
  demo.py                     single image
  download_weights.py, download_data.sh
configs/wiener.json           classical-method parameters
tests/test_pipeline.py        sanity tests (PSF estimation, Wiener, zero-init equivalence)
```

## 7. Known limitations (for the Discussion section)
* The linear-PSF model does not fit curved hand-shake or rolling-shutter blur. GoPro blur is
  real and often non-linear, so the classical methods can score *below* the blurred input there.
  This is expected, and it is exactly what C is meant to flag for the network.
* Strong straight edges (text strokes, building lines) also make the spectrum anisotropic and can
  fool the angle estimate. The consistency check against the frame PSF and the field smoothing
  reduce this but don't remove it.
* Self-collected references are approximate: residual parallax, auto-processing differences, and JPEG.
  Metrics are computed after alignment, and detection metrics complement them.
