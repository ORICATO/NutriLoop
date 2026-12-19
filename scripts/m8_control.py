"""Start, verify or gracefully stop only the dedicated M8 loopback services."""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener

from scripts.assets import HOME, ROOT
from scripts.bundle_contract import require
from scripts.m7_launch import atomic, free, process

SERVICES = {"desk": (8861, 3, "/api/status"), "study": (8864, 2, "/progress")}
ROOT8 = HOME / "m8/private/control"


def owned(state, proc, key):
    return bool(
        proc
        and state["port"] == SERVICES[key][0]
        and all(proc[k] == state[k] for k in ("pid", "start", "root"))
        and "scripts.m8_" + key in proc["args"]
    )


def require_idle(data):
    require(
        isinstance(data.get("jobs"), list)
        and all(
            j["state"] not in ("building", "training", "validating")
            for j in data["jobs"]
        ),
        "正在训练或验证，等待前台任务结束后再停止",
    )


def query(port, route):
    with build_opener(ProxyHandler({})).open(
        f"http://127.0.0.1:{port}" + route, timeout=6
    ) as r:
        return json.loads(r.read())


def control(key, mode):
    port, n, route = SERVICES[key]
    state = ROOT8 / (key + ".json")
    old = json.loads(state.read_text()) if state.exists() else None
    proc = process(old["pid"]) if old else None
    if proc:
        require(
            owned(old, proc, key) and old["root"] == str(ROOT),
            "进程身份已改变，未操作其他服务",
        )
    if mode == "stop":
        if not proc:
            require(all(free(p) for p in range(port, port + n)), "端口由其他服务使用")
            print("本版未启动")
            return
        if key == "desk":
            require_idle(query(port, "/api/iterations"))
        require(owned(old, process(old["pid"]), key), "进程已改变")
        # Uvicorn re-raises the received signal after its HTTP loop ends.
        # SIGINT unwinds Python's enclosing local_studio context, while the
        # default SIGTERM handler can strand the service on the adjacent port.
        os.kill(old["pid"], signal.SIGINT)
        until = time.monotonic() + 60
        while time.monotonic() < until:
            if not process(old["pid"]) and all(free(p) for p in range(port, port + n)):
                state.unlink(missing_ok=True)
                print("已停止本机 M8", key)
                return
            time.sleep(0.3)
        raise RuntimeError("尚未完全停止，不会强制终止进程")
    if not proc:
        require(mode == "start", "工作台未启动")
        require(all(free(p) for p in range(port, port + n)), "端口已占用")
        log = ROOT8 / (key + ".log")
        with log.open("a") as fp:
            child = subprocess.Popen(
                [sys.executable, "-u", "-B", "-m", "scripts.m8_" + key],
                cwd=ROOT,
                stdout=fp,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        new = process(child.pid)
        require(new and new["root"] == str(ROOT), "进程未创建")
        atomic(
            state, dict(pid=child.pid, start=new["start"], root=str(ROOT), port=port)
        )
        end = time.monotonic() + 205
        while time.monotonic() < end and child.poll() is None:
            try:
                if query(port, route):
                    break
            except (OSError, ValueError):
                pass
            time.sleep(0.6)
        else:
            raise RuntimeError(f"无法启动。请查看 {log}")
    data = query(port, route)
    if key == "desk":
        require(data.get("optimization"), "非 M8 工作台")
    else:
        require(data.get("batch") and data.get("total") == 8, "不是本次核验任务")
    print(
        "http://127.0.0.1:" + str(port) + "/",
        data.get("counts", data.get("stats")),
        data.get("device", ""),
    )


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("service", choices=SERVICES)
    p.add_argument("action", choices=("start", "stop", "status"))
    a = p.parse_args()
    ROOT8.mkdir(exist_ok=True, parents=True, mode=0o700)
    with (ROOT8 / (a.service + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        control(a.service, a.action)


if __name__ == "__main__":
    main()
