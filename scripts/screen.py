"""Manual shared-workstation screening. Run in the foreground on the host."""

import json
import os
import signal
import sys
from pathlib import Path

import uvicorn

from nutri.screen.app import make_app
from nutri.screen.queue import live_queue
from nutri.train.supervise import atomic_json
from scripts.assets import HOME
from scripts.doctor import available

if __name__ == "__main__":
    os.umask(0o077)
    state = HOME / "m2/private/screen.pid.json"
    if sys.argv[1:] == ["--stop"]:
        if not state.is_file():
            raise SystemExit("筛图服务未启动")
        info = json.loads(state.read_text())
        pid = int(info["pid"])
        root = Path(f"/proc/{pid}")
        if (
            not root.is_dir()
            or root.joinpath("stat").read_text().split()[21] != info["started"]
            or b"scripts.screen" not in (root / "cmdline").read_bytes().split(b"\0")
        ):
            raise SystemExit("未找到本项目的筛图进程")
        os.kill(pid, signal.SIGTERM)
        raise SystemExit(0)
    if not available(8811):
        raise SystemExit("8811 已被占用，请先检查现有页面")
    queue = live_queue()
    print("NutriLoop M2", queue.summary(), flush=True)
    atomic_json(
        state, {"pid": os.getpid(), "started": Path("/proc/self/stat").read_text().split()[21]}
    )
    try:
        uvicorn.run(
            make_app(queue), host="127.0.0.1", port=8811, access_log=False, log_level="warning"
        )
    finally:
        if state.exists() and json.loads(state.read_text())["pid"] == os.getpid():
            state.unlink()
