#!/usr/bin/env bash
# From the repository root: GPU=1 bash funet_segmentation/train.sh
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate surgmotion
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${GPU:-0}" OMP_NUM_THREADS=2 TZ=Asia/Shanghai
name="${1:-FUNET-F01_vitl_frozen_maskformer}"
[[ "$name" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
out="funet_segmentation/runs/$(date +%F)/${name}_$(date +%H%M%S)"
mkdir -p "$(dirname "$out")"
mkdir "$out"
mkdir "$out"/{checkpoints,train_logs,results}
export MPLCONFIGDIR="$PWD/$out/train_logs/mpl"
echo "$out"
git rev-parse HEAD > "$out/commit.txt"
git status --short > "$out/git_status.txt"
cp funet_segmentation/vitl.yaml "$out/config.yaml"
python -u funet_segmentation/train.py "$out" 2>&1 | tee "$out/train_logs/console.log"
