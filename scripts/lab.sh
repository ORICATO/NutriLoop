#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$root"
export NUTRI_HOME="${NUTRI_HOME:-$HOME/nutri-loop}"
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NO_ALBUMENTATIONS_UPDATE=1 YOLO_CONFIG_DIR="$NUTRI_HOME/cache/yolo" YOLO_OFFLINE=true
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
py="$NUTRI_HOME/env/web/bin/python"
mode="${1:-status}"
if [ "$#" -gt 0 ]; then shift; fi
# Only the foreground controller exposes device 0 to one model runner at a time.
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void
case "$mode" in
 bootstrap) exec bash scripts/bootstrap.sh "$@" ;;
 test) exec "$py" -m pytest -q "$@" ;;
 doctor) exec "$py" -m scripts.doctor "$@" ;;
 status) exec "$py" -m scripts.doctor --status ;;
 platform) exec "$py" -m scripts.platform_check "$@" ;;
 read-cells) exec "$py" -m scripts.read_cells "$@" ;;
 public) exec "$py" -m nutri.data.off "$@" ;;
 fetch) exec "$py" -m scripts.assets "$@" ;;
 audit) exec "$py" -m scripts.audit_data "$@" ;;
 fields) exec "$py" -m scripts.field_check "$@" ;;
 m1) exec "$py" -m scripts.verify_m1 "$@" ;;
 roundtrip) exec "$py" -m scripts.roundtrip "$@" ;;
 screen) exec "$py" -m scripts.screen "$@" ;;
 split) exec "$py" -m scripts.split "$@" ;;
 review) exec "$py" -m scripts.review "$@" ;;
 m2) exec "$py" -m scripts.m2 "$@" ;;
 handoff-setup) exec uv pip install --python "$py" --default-index "${UV_DEFAULT_INDEX:-https://mirrors.aliyun.com/pypi/simple}" --target "$NUTRI_HOME/m2/crypto" -r locks/handoff.txt ;;
 handoff) exec "$py" -m scripts.handoff "$@" ;;
 review-packets) exec "$py" -m scripts.offline_review "$@" ;;
 cold-review) exec "$py" -m scripts.cold_stage "$@" ;;
 warm|baseline) exec "$py" -m nutri.train.pair "$mode" "$@" ;;
 prelabel) exec "$py" -m nutri.service.inference "$@" ;;
 study) exec "$py" -m scripts.study "$@" ;;
 validate) exec "$py" -m nutri.experiment.evaluate "$@" ;;
 workbench) exec "$py" -m scripts.workbench "$@" ;;
 m3-protocol) exec "$py" -m scripts.m3_protocol "$@" ;;
 m3) exec "$py" -m scripts.verify_m3 "$@" ;;
 round) exec "$py" -m scripts.round "$@" ;;
 m4) exec "$py" -m scripts.verify_m4 "$@" ;;
 m4-status) exec "$py" -m scripts.m4_status "$@" ;;
 m4-replay) exec "$py" -m scripts.m4_replay "$@" ;;
 m4-repeat) exec "$py" -u -m scripts.m4_repeat "$@" ;;
 m4-archive) exec "$py" -m scripts.m4_archive "$@" ;;
 m4-evidence) exec "$py" -m scripts.m4_evidence "$@" ;;
 optimize) exec "$py" -u -m nutri.release.optimize "$@" ;;
 benchmark) exec "$py" -u -m scripts.m5_bench "$@" ;;
 benchmark-half) exec "$py" -u -m nutri.release.half "$@" ;;
 switch-demo) exec "$py" -u -m scripts.m5_switch "$@" ;;
 smoke-iteration) exec "$py" -u -m scripts.smoke_iteration "$@" ;;
 m5) exec "$py" -u -m scripts.verify_m5 "$@" ;;
 m5-archive) exec "$py" -u -m scripts.m5_archive "$@" ;;
 m6-retrain) exec "$py" -u -m scripts.m6_retrain "$@" ;;
 m6-evidence) exec "$py" -u -m scripts.m6_evidence "$@" ;;
 m6-demo) exec "$py" -u -m scripts.m6_demo "$@" ;;
 m6-archive) exec "$py" -u -m scripts.m6_backup "$@" ;;
 verify) exec "$py" -u -m scripts.package --verify "$@" ;;
 package) exec "$py" -u -m scripts.package "$@" ;;
 seal|verify-seal) exec "$py" -u -m scripts.m6_evaluate "$mode" "$@" ;;
 evaluate-locked|verify-locked|replay) exec "$py" -u -m nutri.release.finalized "$mode" "$@" ;;
 *) echo 'Use: bash scripts/lab.sh {bootstrap|test|doctor|status|platform|fetch|public|audit|read-cells|fields|m1|roundtrip|screen|split|review|m2|handoff-setup|handoff|review-packets}'; exit 2 ;;
esac
