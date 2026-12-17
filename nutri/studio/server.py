"""Local Label Studio process controller. Only public CLI options and HTTP APIs."""

from __future__ import annotations

import os
import secrets
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import requests

from nutri.studio.client import Studio
from nutri.train.supervise import stop_child
from scripts.assets import HOME
from scripts.doctor import available


@contextmanager
def local_studio(root: Path, port=8812, *, credentials=None, connect_local_ml=False):
    if not available(port):
        raise OSError(f"{port} 已有服务，不会停止它")
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    token, password = credentials or (secrets.token_hex(20), secrets.token_urlsafe(27))
    url = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "HOME": str(root),
        "LABEL_STUDIO_BASE_DATA_DIR": str(root / "service"),
        "LABEL_STUDIO_USERNAME": "nutriloop@example.org",
        "LABEL_STUDIO_PASSWORD": password,
        "LABEL_STUDIO_USER_TOKEN": token,
        "LABEL_STUDIO_ENABLE_LEGACY_API_TOKEN": "true",
        "LABEL_STUDIO_DISABLE_SIGNUP_WITHOUT_LINK": "true",
        "LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED": "false",
        "LABEL_STUDIO_COLLECT_ANALYTICS": "false",
        "LABEL_STUDIO_LATEST_VERSION_CHECK": "false",
        "COLLECT_ANALYTICS": "false",
        "LATEST_VERSION_CHECK": "false",
        "LABEL_STUDIO_SENTRY_DSN": "",
        "SENTRY_DSN": "",
        "NO_PROXY": "localhost,127.0.0.1",
        "PYTHONPATH": "",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONNOUSERSITE": "1",
    }
    if connect_local_ml:
        # Documented opt-in for this short-lived loopback ML connection. Never
        # change global defaults, general URL protections or production sessions.
        env["ML_BLOCK_LOCAL_IP"] = "false"
        env["LABEL_STUDIO_ML_BLOCK_LOCAL_IP"] = "false"
    cmd = [
        HOME / "env/ls/bin/label-studio",
        "start",
        "--no-browser",
        "--internal-host",
        "127.0.0.1",
        "--port",
        str(port),
        "--enable-legacy-api-token",
    ]
    with (root / "service.log").open("a") as out:
        p = subprocess.Popen(
            cmd, cwd=root, stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        client = Studio(url, token)
        try:
            until = time.monotonic() + 120
            while time.monotonic() < until and p.poll() is None:
                try:
                    if (
                        client.http.get(
                            url + "/health", timeout=1, allow_redirects=False
                        ).status_code
                        == 200
                    ):
                        client.call("GET", "/api/projects/", params={"page_size": 1})
                        break
                except requests.RequestException:
                    pass
                time.sleep(0.3)
            else:
                raise RuntimeError("本机标注平台启动失败，检查私有运行目录的 service.log")
            yield client
        finally:
            client.http.close()
            stop_child(p)
