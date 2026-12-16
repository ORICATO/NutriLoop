"""Ephemeral, local-only checks. Do not query or mutate the platform's internals."""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from datetime import datetime
from urllib.request import ProxyHandler, build_opener

from nutri.train.supervise import atomic_json, stop_child
from nutri.train.window import SHANGHAI
from scripts.assets import HOME
from scripts.doctor import CFG, available


def studio_check(home, port=8812):
    if not available(port):
        raise OSError(f"127.0.0.1:{port} 已被占用，未停止其他程序")
    url = f"http://127.0.0.1:{port}/health"
    opener = build_opener(ProxyHandler({}))
    log = home / "audit/logs/studio-health.log"
    log.parent.mkdir(exist_ok=True, parents=True)
    program = home / "env/ls/bin/label-studio"
    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir=home / "cache") as temp, log.open("w") as out:
        env = {
            **os.environ,
            "HOME": temp,
            "LABEL_STUDIO_BASE_DATA_DIR": temp,
            "LABEL_STUDIO_COLLECT_ANALYTICS": "false",
            "LABEL_STUDIO_DISABLE_SIGNUP_WITHOUT_LINK": "true",
            "LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED": "false",
            "COLLECT_ANALYTICS": "false",
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONPATH": "",
            "PYTHONNOUSERSITE": "1",
            "LABEL_STUDIO_LATEST_VERSION_CHECK": "false",
            "LATEST_VERSION_CHECK": "false",
            "LABEL_STUDIO_ENABLE_SENTRY": "false",
            "LABEL_STUDIO_SENTRY_DSN": "",
            "SENTRY_DSN": "",
            "NO_PROXY": "localhost,127.0.0.1",
        }
        cmd = [
            program,
            "start",
            "--no-browser",
            "--internal-host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        proc = subprocess.Popen(
            cmd, env=env, cwd=temp, stdout=out, stderr=subprocess.STDOUT, start_new_session=True
        )
        status = 0
        try:
            while proc.poll() is None and time.monotonic() - started < 100:
                try:
                    with opener.open(url, timeout=2) as r:
                        status = r.status
                        if r.geturl().rstrip("/") != url:
                            raise ValueError("健康检查被重定向")
                        if status == 200:
                            break
                except OSError:
                    time.sleep(0.35)
        finally:
            stop_child(proc)
    if status != 200:
        raise RuntimeError(f"Label Studio 未通过 /health 检查，日志 {log}")
    stopped = proc.poll() is not None and available(port)
    return dict(
        ok=status == 200 and stopped,
        http=status,
        endpoint=url,
        stopped=stopped,
        temporary_project=True,
        elapsed_s=round(time.monotonic() - started, 3),
    )


def main():
    import onnxruntime
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()

    @app.get("/health")
    def health():
        return {"ok": True}

    with TestClient(app) as client:
        assert client.get("/health").json() == {"ok": True}
    result = dict(
        checked_at=datetime.now(SHANGHAI).isoformat(),
        fastapi_testclient=True,
        onnxruntime_providers=onnxruntime.get_available_providers(),
        label_studio=studio_check(HOME, CFG["ports"]["studio"]),
    )
    if not result["label_studio"]["ok"]:
        raise RuntimeError(result)
    atomic_json(HOME / "audit/platform.json", result)
    print(result)


if __name__ == "__main__":
    main()
