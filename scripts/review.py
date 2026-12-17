"""Foreground operator service for labeling and independent review. No access to training."""

import json
import os
import signal
import sys
import time
from pathlib import Path

import uvicorn

from nutri.studio.seal import seal_book
from nutri.studio.service import prepare_context, provision
from nutri.studio.ui import review_app
from nutri.train.supervise import atomic_json
from scripts.assets import HOME
from scripts.doctor import available


def wait_for_shutdown(alive, free, timeout=35):
    """Wait for both the desk and its separately owned Label Studio process."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not alive() and free(8812) and free(8813):
            return
        time.sleep(0.10)
    raise TimeoutError("工作台或标注平台尚未退出，请勿开始封存")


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

        def alive():
            try:
                fields = (info / "stat").read_text().split()
            except FileNotFoundError:
                return False
            return fields[21] == data["started"] and fields[2] != "Z"

        wait_for_shutdown(alive, available)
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
        server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=8813, access_log=False, log_level="warning")
        )

        # Uvicorn may replay SIGTERM after shutdown. The outer handler ensures
        # our local_studio context still releases its own process on that path.
        def graceful_stop(signum, frame):
            server.should_exit = True

        signal.signal(signal.SIGTERM, graceful_stop)
        atomic_json(
            state, {"pid": os.getpid(), "started": Path("/proc/self/stat").read_text().split()[21]}
        )
        print("NutriLoop M2 · http://127.0.0.1:8813", book.counts(), flush=True)
        try:
            server.run()
        finally:
            if state.exists() and json.loads(state.read_text())["pid"] == os.getpid():
                state.unlink()


if __name__ == "__main__":
    main()
