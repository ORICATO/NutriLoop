#!/usr/bin/env bash
# Rebuild only the project's four WSL environments, never the system interpreter.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export PATH="$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void
export NUTRI_HOME="${NUTRI_HOME:-$HOME/nutri-loop}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}" UV_HTTP_RETRIES=4
# uv caches wheels by index. Match the mirror used for this project's four locks.
# Override only for this process when a different PyPI endpoint is needed.
export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://mirrors.aliyun.com/pypi/simple}"
command -v uv >/dev/null || { echo "Please install uv for this WSL user"; exit 2; }
mkdir -p "$NUTRI_HOME"/{audit/logs,data/sources,cache,runs,env,registry,weights}
for target in web ls det rec;do
  v="$NUTRI_HOME/env/$target"
  test -x "$v/bin/python" || uv venv --python 3.12 "$v"
  "$v/bin/python" -c 'import sys; assert sys.version_info[:2]==(3,12), "Use Python 3.12"'
  uv pip install --python "$v/bin/python" -r "locks/$target.txt"
  uv pip check --python "$v/bin/python"
done
"$NUTRI_HOME/env/web/bin/python" -m scripts.assets models
