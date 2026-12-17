"""Local readiness and isolated, sequential training probes. No Label Studio DB access."""

from __future__ import annotations

import argparse
import errno
import json
import math
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import yaml
from packaging.utils import canonicalize_name

from nutri.train.supervise import atomic_json, run, session
from nutri.train.window import SHANGHAI
from scripts.assets import HOME, INDEX, OCR_DIR, ROOT, sha, validate

CFG = yaml.safe_load((ROOT / "configs/local.yaml").read_text())
FRAMEWORKS = {"torch": "det", "paddle": "rec"}
KEYS = {
    "det": ["torch", "torchvision", "ultralytics"],
    "rec": ["paddlepaddle-gpu", "numpy"],
    "web": ["fastapi", "onnxruntime", "pyarrow", "opencv-python-headless"],
    "ls": ["label-studio"],
}


def available(port):
    # WSL port forwarding can hold a just-closed listener for about 100 ms.
    end = time.monotonic() + 0.45
    while True:
        with socket.socket() as s:
            # The target WSGI/ASGI servers also reuse a TIME_WAIT socket. A live
            # listener will still refuse the bind.
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE or time.monotonic() >= end:
                    return False
                time.sleep(0.03)
            else:
                return True


def check_envs(home):
    # Inspect through each interpreter. No torch/paddle module is loaded by the parent.
    envs = {}
    for name, packages in KEYS.items():
        prefix = home / "env" / name
        python = prefix / "bin/python"
        lock = ROOT / "locks" / f"{name}.txt"
        if not python.is_file() or not lock.is_file():
            envs[name] = {"ok": False, "reason": "缺少环境或锁文件"}
            continue
        code = (
            "import sys,platform,json,importlib.metadata as m;"
            "print(json.dumps([sys.prefix,platform.python_version(),"
            "{d.name:d.version for d in m.distributions()}]))"
        )
        actual, version, installed = json.loads(
            subprocess.check_output([python, "-c", code], text=True)
        )
        installed = {canonicalize_name(k): v for k, v in installed.items()}
        errors = []
        for line in lock.read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            if " @ " in line:
                key, url = line.split(" @ ")
                expected = url.split("/")[-1].split("-")[1]
            else:
                key, expected = line.split("==")
            if installed.get(canonicalize_name(key)) != expected:
                errors.append(key)
        check = subprocess.run(
            ["uv", "pip", "check", "--python", python], capture_output=True, text=True
        )
        envs[name] = dict(
            ok=Path(actual) == prefix
            and version.startswith("3.12.")
            and not errors
            and all(k in installed for k in packages)
            and check.returncode == 0,
            python=version,
            packages=len(installed),
            mismatches=errors,
            lock_sha256=sha(lock),
            pip_check=check.returncode,
            versions={k: installed.get(k) for k in packages},
        )
    return envs


def check_assets(home):
    records = {
        e["path"]: dict(verified=validate(home / e["path"], e), sha256=e["sha256"], bytes=e["size"])
        for e in INDEX["models"]
    }
    for item, expected in INDEX["paddle_files"].items():
        path = home / "vendor" / OCR_DIR / item
        actual = sha(path) if path.is_file() else None
        records[path.name] = dict(verified=actual == expected, sha256=actual, expected=expected)
    return records


def run_probe(home, framework, device="gpu", window=None):
    py = home / "env" / FRAMEWORKS[framework] / "bin/python"
    env = {
        **os.environ,
        "NUTRI_HOME": str(home),
        "PYTHONPATH": str(ROOT),
        "CUDA_VISIBLE_DEVICES": "",
        "NVIDIA_VISIBLE_DEVICES": "void",
        "PYTHONNOUSERSITE": "1",
    }
    if device == "gpu":
        if window is None:
            raise PermissionError("需要处于活动状态的本地短测窗口")
        env.update(CUDA_VISIBLE_DEVICES="0", NVIDIA_VISIBLE_DEVICES="0", NUTRI_WINDOW_ID=window.uid)
    log = home / "audit/logs" / f"probe-{device}-{framework}.log"
    cmd = [py, "-m", "scripts.probe", framework, "--device", device]
    pid, output = run(cmd, log, env, timeout=130, window=window)
    result = json.loads(next(line[6:] for line in output.splitlines() if line.startswith("PROBE=")))
    result.update(pid=pid, process_exited=not Path(f"/proc/{pid}").exists())
    return result


def validate_results(record, device):
    results = record.get("probes", {})
    if record.get("device") != device or set(results) != set(FRAMEWORKS):
        raise ValueError("设备或框架不完整")
    for i, name in enumerate(FRAMEWORKS):
        r = results[name]
        if not (
            r.get("framework") == name
            and r.get("device") == device
            and r.get("fixture") == "synthetic-only"
            and r.get("weights_sha256") == INDEX["models"][i]["sha256"]
            and r.get("updated_tensors", 0) > 0
            and r.get("resumed_updated_tensors", 0) > 0
            and r.get("save_s", 0) > 0
            and r.get("restore_s", 0) > 0
            and len(r.get("checkpoint_sha256", "")) == 64
            and r.get("pretrained_tensors", 0) > 0
            and r.get("parameters_changed")
            and r.get("reload_ok")
            and r.get("finite")
            and r.get("resumed_step") == 1
            and r.get("steps") == 2
            and r.get("optimizer_restored")
            and r.get("optimizer_tensors", 0) > 0
            and len(r.get("optimizer_saved_sha256", "")) == 64
            and r.get("optimizer_saved_sha256") == r.get("optimizer_loaded_sha256")
            and r.get("inference_max_abs_diff", 1) < 1e-5
            and r.get("checkpoint_bytes", 0) > 0
            and all(math.isfinite(r[k]) and r[k] > 0 for k in ("loss", "resumed_loss", "grad_norm"))
            and (device == "cpu" or r.get("peak_allocated_bytes", 0) > 0)
            and r.get("process_exited")
        ):
            raise ValueError(f"{name} 设备或训练验证未通过，检查 {r}")
    return results


def validate_gpu_receipt(path):
    receipt = json.loads(path.read_text())
    if not receipt.get("ok") or receipt.get("window", {}).get("mode") != "check":
        raise ValueError("缺少已通过的 GPU 短测凭据")
    return validate_results(receipt, "gpu")


def gpu_info():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.free",
            "--format=csv,noheader,nounits",
            "-i",
            "0",
        ],
        text=True,
        timeout=10,
    ).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--device", choices=("cpu", "gpu"), default=CFG["probe"]["device"])
    args = parser.parse_args()
    device = args.device
    ports = {k: {"port": v, "free": available(v)} for k, v in CFG["ports"].items()}
    record = dict(
        checked_at=datetime.now(SHANGHAI).isoformat(),
        platform=platform.platform(),
        cpu_logical=os.cpu_count(),
        linux_free_bytes=shutil.disk_usage(HOME).free,
        project_drive_free_bytes=shutil.disk_usage(ROOT).free,
        ports=ports,
        uv=subprocess.check_output(["uv", "--version"], text=True).strip(),
        environments=check_envs(HOME),
        assets=check_assets(HOME),
    )
    ready = all(p["free"] for p in ports.values()) and all(
        e["ok"] for e in record["environments"].values()
    )
    ready = ready and all(a["verified"] for a in record["assets"].values())
    if args.status or not ready:
        print(json.dumps(record, ensure_ascii=False, indent=2))
        if not ready:
            sys.exit("环境、文件校验或端口异常，检查上面的明细，未停止其他程序")
        return
    record.update(device=device, probes={})
    with session(HOME) if device == "gpu" else nullcontext() as window:
        if window:
            record["window"] = window.as_dict()
            record["gpu_before"] = gpu_info()
        for framework in FRAMEWORKS:
            print(f"Running {framework} on {device}", flush=True)
            record["probes"][framework] = run_probe(HOME, framework, device, window)
            print(json.dumps(record["probes"][framework], ensure_ascii=False), flush=True)
        validate_results(record, device)
        if window:
            record["gpu_after"] = gpu_info()
    record.update(ok=True, completed_at=datetime.now(SHANGHAI).isoformat())
    path = HOME / "audit" / ("host.json" if device == "gpu" else "host-cpu.json")
    atomic_json(path, record)
    print("PASS", path)


if __name__ == "__main__":
    main()
