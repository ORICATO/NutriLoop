"""Single-device supervision for foreground checks in WSL. No background worker."""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from nutri.train.window import SHANGHAI, TrainingWindow


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def atomic_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def remaining(window):
    return window.remaining(datetime.now(SHANGHAI), time.monotonic(), boot_id())


@contextmanager
def session(home):
    """Hold the exclusive device lock across both probes, including retry/cleanup."""
    audit = home / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    with (audit / "gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        window = TrainingWindow.check(datetime.now(SHANGHAI), time.monotonic(), boot_id())
        record = {"window": window.as_dict(), "owner_pid": os.getpid(), "state": "active"}
        path = audit / "window.json"
        atomic_json(path, record)
        try:
            yield window
        except BaseException:
            record["state"] = "failed"
            raise
        else:
            record["state"] = "closed"
        finally:
            record["ended"] = datetime.now(SHANGHAI).isoformat()
            atomic_json(path, record)
            atomic_json(audit / "windows" / f"{window.uid}.json", record)


def stop_child(p):
    # Do not search by process name. Only the newly created session is ours.
    if p.poll() is not None:
        return
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=2)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait(timeout=2)
    except ProcessLookupError:
        p.wait(timeout=2)


def run(cmd, log, env, timeout=120, window=None):
    """Stop when either clock runs out. Leave room for clean shutdown."""
    expires = time.monotonic() + timeout
    if window and remaining(window) < 15:
        raise TimeoutError("短测窗口不足 15 秒，不能启动")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as stream:
        p = subprocess.Popen(
            cmd, stdout=stream, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        try:
            while p.poll() is None:
                if time.monotonic() >= expires or (window and remaining(window) < 6):
                    raise TimeoutError(f"短测已停止，日志 {log}")
                time.sleep(0.10)
        finally:
            stop_child(p)
    output = log.read_text(errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"子进程 {p.pid} 退出码 {p.returncode}，日志 {log}\n{output[-2200:]}")
    return p.pid, output
