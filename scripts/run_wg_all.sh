#!/usr/bin/env bash
# One command: (preprocess self data) -> fine-tune WG-NAFNet -> benchmark on GoPro + self-collected.
#
#   bash scripts/run_wg_all.sh                 # full run, logs to logs/run_wg_all.log
#   MAX_IMAGES=200 bash scripts/run_wg_all.sh  # quicker GoPro eval (200 evenly spaced test images)
#
# Tuned for a single 11 GB GPU (GTX 1080 Ti): fp32, batch 2, tiled inference (no OOM).
# Re-runnable: skips preprocessing / training if their outputs exist; training resumes from last.pth.
# Env overrides: PYTHON ITERS BATCH WORKERS MAX_IMAGES TILE FORCE_TRAIN=1
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
exec > >(tee -a logs/run_wg_all.log) 2>&1

ITERS=${ITERS:-12000}
BATCH=${BATCH:-2}            # batch 4+ (fp32) or 6+ (amp) runs out of memory on 11 GB
WORKERS=${WORKERS:-$(( $(nproc) > 2 ? $(nproc) - 2 : 1 ))}
MAX_IMAGES=${MAX_IMAGES:-0}  # 0 = all 1111 GoPro test images
TILE=${TILE:-512}
CK=checkpoints/wg_nafnet
GOPRO=data/GOPRO_Large
SELF_RAW=data/self_collected/raw
SELF=data/self_collected/processed

# ---- pick a python whose torch can actually use the GPU (.venv's cu13 torch fails on driver 12.2) ----
pick_python() {
  for p in "${PYTHON:-}" python .venv/bin/python python3; do
    [ -n "$p" ] || continue
    if "$p" -c "import torch,cv2,skimage,scipy,tqdm,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
      echo "$p"; return 0
    fi
  done
  return 1
}
PY=$(pick_python) || { echo "No python with CUDA-enabled torch + cv2/skimage/scipy/tqdm found. Set PYTHON=..."; exit 1; }
echo "[env] python=$PY  $($PY -c 'import torch;print("torch",torch.__version__,torch.cuda.get_device_name(0))')"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ---- checks / downloads ----
[ -f weights/NAFNet-GoPro-width64.pth ] || "$PY" scripts/download_weights.py
[ -d "$GOPRO/train" ] && [ -d "$GOPRO/test" ] || { echo "GoPro train/test missing in $GOPRO (run: unzip -n -q data/GOPRO_Large.zip -d $GOPRO/)"; exit 1; }

# ---- 1. self-collected preprocessing ----
if [ ! -f "$SELF/manifest.csv" ]; then
  echo "=== [1/4] preprocess self-collected ==="
  "$PY" scripts/preprocess_self_collected.py
else
  echo "=== [1/4] self-collected already processed ($SELF) ==="
fi

# ---- 2. fine-tune WG-NAFNet ----
done_iters=0
[ -f "$CK/last.pth" ] && done_iters=$("$PY" -c "import torch;print(torch.load('$CK/last.pth',map_location='cpu',weights_only=False)['iter'])" 2>/dev/null || echo 0)
if [ -f "$CK/best.pth" ] && [ -z "${FORCE_TRAIN:-}" ] && [ "$done_iters" -ge "$ITERS" ]; then
  echo "=== [2/4] training already finished ($done_iters iters, $CK/best.pth), skipping (FORCE_TRAIN=1 to retrain) ==="
else
  echo "=== [2/4] train WG-NAFNet: $ITERS iters, batch $BATCH ==="
  resume=()
  [ -z "${FORCE_TRAIN:-}" ] && [ -f "$CK/last.pth" ] && resume=(--resume "$CK/last.pth")
  "$PY" scripts/train_wg_nafnet.py --gopro-root "$GOPRO" --pretrained weights/NAFNet-GoPro-width64.pth \
      --iters "$ITERS" --batch "$BATCH" --workers "$WORKERS" --out "$CK" ${resume[@]+"${resume[@]}"}
fi

# ---- 3. GoPro benchmark (blurred / wiener_global / wiener_patch / nafnet / wg_nafnet) ----
echo "=== [3/4] benchmark GoPro (max-images=$MAX_IMAGES) ==="
"$PY" scripts/run_benchmark.py --dataset gopro --root "$GOPRO" --max-images "$MAX_IMAGES" \
    --wg-ckpt "$CK/best.pth" --tile "$TILE" --workers "$WORKERS" --out results/gopro_wg

# ---- 4. self-collected benchmark ----
echo "=== [4/4] benchmark self-collected ==="
"$PY" scripts/run_benchmark.py --dataset self --root "$SELF" --wg-ckpt "$CK/best.pth" \
    --tile "$TILE" --workers "$WORKERS" --save-images --out results/self_wg

echo; echo "################ RESULTS ################"
for d in gopro_wg self_wg; do cat "results/$d/summary.md"; echo; done
echo "Full outputs: results/gopro_wg/  results/self_wg/   (log: logs/run_wg_all.log)"
