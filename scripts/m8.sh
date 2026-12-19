#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export NUTRI_HOME="$HOME/nutri-loop" PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD" NO_ALBUMENTATIONS_UPDATE=1 YOLO_OFFLINE=true YOLO_CONFIG_DIR="$NUTRI_HOME/cache/yolo"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void
umask 077
exec "$NUTRI_HOME/env/web/bin/python" -B -m scripts.m8_control "$@"
