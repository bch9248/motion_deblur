#!/usr/bin/env bash
# Run only the proposed methods (wiener_patch / wg_nafnet) on GoPro and/or self-collected data.
#
# Usage:  bash scripts/run_modes.sh <mode> [extra run_benchmark.py args...]
#
#   mode          methods                    datasets
#   patch_gopro   wiener_patch               gopro
#   patch_self    wiener_patch               self
#   wg_gopro      wg_nafnet                  gopro
#   wg_self       wg_nafnet                  self
#   patch_both    wiener_patch               gopro + self
#   wg_both       wg_nafnet                  gopro + self
#   all           wiener_patch + wg_nafnet   gopro + self
#
# Override paths with env vars:
#   GOPRO_ROOT (data/GOPRO_Large)  SELF_ROOT (data/self_collected/processed)
#   WG_CKPT (checkpoints/wg_nafnet/best.pth)  OUT_ROOT (results)
# Extra args go straight to run_benchmark.py, e.g. --max-images 200 --width 32 --tile 512 --save-images
set -euo pipefail
cd "$(dirname "$0")/.."

GOPRO_ROOT=${GOPRO_ROOT:-data/GOPRO_Large}
SELF_ROOT=${SELF_ROOT:-data/self_collected/processed}
WG_CKPT=${WG_CKPT:-checkpoints/wg_nafnet/best.pth}
OUT_ROOT=${OUT_ROOT:-results}

mode=${1:-}
[ -n "$mode" ] || { sed -n '2,20p' "$0"; exit 1; }
shift

case "$mode" in
  patch_gopro) methods="wiener_patch";           datasets="gopro" ;;
  patch_self)  methods="wiener_patch";           datasets="self" ;;
  wg_gopro)    methods="wg_nafnet";              datasets="gopro" ;;
  wg_self)     methods="wg_nafnet";              datasets="self" ;;
  patch_both)  methods="wiener_patch";           datasets="gopro self" ;;
  wg_both)     methods="wg_nafnet";              datasets="gopro self" ;;
  all)         methods="wiener_patch wg_nafnet"; datasets="gopro self" ;;
  *) echo "unknown mode '$mode'"; sed -n '2,20p' "$0"; exit 1 ;;
esac

ckpt_args=()
case " $methods " in
  *" wg_nafnet "*)
    [ -f "$WG_CKPT" ] || { echo "wg_nafnet needs a checkpoint: $WG_CKPT not found (set WG_CKPT=...)"; exit 1; }
    ckpt_args=(--wg-ckpt "$WG_CKPT") ;;
esac

tag=${methods// /+}
for ds in $datasets; do
  if [ "$ds" = gopro ]; then root=$GOPRO_ROOT; else root=$SELF_ROOT; fi
  out="$OUT_ROOT/${ds}__${tag}"
  echo "=== $mode: methods=[$methods] dataset=$ds -> $out ==="
  # shellcheck disable=SC2086
  python scripts/run_benchmark.py --dataset "$ds" --root "$root" --out "$out" \
         --methods $methods ${ckpt_args[@]+"${ckpt_args[@]}"} "$@"
done
