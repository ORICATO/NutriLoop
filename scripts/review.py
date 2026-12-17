"""Foreground operator service for labeling and independent review. No access to training."""

import json
import os
import signal
import sys
from pathlib import Path

import uvicorn

from nutri.studio.seal import seal_book
from nutri.studio.service import prepare_context, provision
from nutri.studio.ui import review_app
from nutri.train.supervise import atomic_json
from scripts.assets import HOME
from scripts.doctor import available


def main():
    os.umask(0o077)
    state = HOME / "m2/private/review.pid.json"
    if sys.argv[1:] == ["--stop"]:
        if not state.is_file():
            raise SystemExit("复核服务未启动")
        data = json.loads(state.read_text())
        pid = int(data["pid"])
        info = Path(f"/proc/{pid}")
        if (
            not info.exists()
            or (info / "stat").read_text().split()[21] != data["started"]
            or b"scripts.review" not in (info / "cmdline").read_bytes().split(b"\0")
        ):
            raise SystemExit("未找到本项目的复核进程，不会停止其他进程")
        os.kill(pid, signal.SIGTERM)
        return
    if sys.argv[1:] not in ([], ["--seal"]):
        raise SystemExit("只接受 --stop 或 --seal")
    if not available(8812) or not available(8813):
        raise SystemExit("8812 或 8813 已在使用")
    version, samples, entries = prepare_context(HOME)
    root = HOME / "m2/private/labeling" / version
    with provision(root, version, samples, entries) as (book, secret):
        if sys.argv[1:] == ["--seal"]:
            print(seal_book(book, HOME))
            return
        app = review_app(book, entries, secret)
        atomic_json(
            state, {"pid": os.getpid(), "started": Path("/proc/self/stat").read_text().split()[21]}
        )
        print("NutriLoop M2 · http://127.0.0.1:8813", book.counts(), flush=True)
        try:
            uvicorn.run(app, host="127.0.0.1", port=8813, access_log=False, log_level="warning")
        finally:
            if state.exists() and json.loads(state.read_text())["pid"] == os.getpid():
                state.unlink()


if __name__ == "__main__":
    main()
