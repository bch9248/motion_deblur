#!/usr/bin/env bash
# Download the GoPro deblurring dataset (Nah et al., CVPR 2017), ~8.9 GB zip.
# Official page: https://seungjunnah.github.io/Datasets/gopro
# Result: data/GOPRO_Large/{train,test}/<sequence>/{blur,blur_gamma,sharp}/*.png
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
if [ -d data/GOPRO_Large/test ]; then
  echo "data/GOPRO_Large already present"; exit 0
fi
URL="https://huggingface.co/datasets/snah/GOPRO_Large/resolve/main/GOPRO_Large.zip"
echo "Downloading $URL"
curl -L --fail -C - -o data/GOPRO_Large.zip "$URL"
# Needs ~9 GB free on top of the zip. If the disk fills, unzip prints "probably truncated";
# free space and re-run this line: -n keeps already-extracted files and resumes.
# Extract into data/GOPRO_Large/ (this zip has train/ test/ at its top level)
unzip -n -q data/GOPRO_Large.zip -d data/GOPRO_Large/
# some zips nest one extra level
if [ ! -d data/GOPRO_Large/test ] && [ -d data/GOPRO_Large/GOPRO_Large/test ]; then
  mv data/GOPRO_Large/GOPRO_Large/* data/GOPRO_Large/ && rmdir data/GOPRO_Large/GOPRO_Large
fi
ls data/GOPRO_Large
echo "done. (you can delete data/GOPRO_Large.zip)"
