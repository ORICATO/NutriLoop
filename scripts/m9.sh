#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export NUTRI_HOME="${NUTRI_HOME:-$HOME/nutri-loop}"
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NO_ALBUMENTATIONS_UPDATE=1 YOLO_CONFIG_DIR="$NUTRI_HOME/cache/yolo" YOLO_OFFLINE=true
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void PYTHONPATH="$PWD"
umask 077
if [[ "${1:-}" == "report" ]]; then
  shift
  exec "$NUTRI_HOME/env/web/bin/python" -u -B -m scripts.m9_report "$@"
fi
if [[ "${1:-}" == "supplement" ]]; then
  shift
  exec "$NUTRI_HOME/env/web/bin/python" -u -B -m scripts.m9_extra "$@"
fi
if [[ "${1:-}" == "receipt" ]]; then
  shift
  exec "$NUTRI_HOME/env/web/bin/python" -u -B -m scripts.m9_receipt "$@"
fi
exec "$NUTRI_HOME/env/web/bin/python" -u -B -m scripts.m9_run "$@"
