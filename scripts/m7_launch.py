"""Linux / WSL supervisor for an extracted course release. No developer cache is on sys.path."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from scripts.bundle_contract import check_path, digest, require, sha
from scripts.m7_check import ROOT, actual, desk_ready, load, materialize, restore

NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def state_folder(base, port):
    require(port in (8841, 8851), "端口只能选择 8841 或 8851")
    spec = base / f"operator-{port}.txt"
    if spec.exists():
        require(not spec.is_symlink(), "操作员目录配置不能是链接")
        tag = spec.read_text().strip()
        require(
            tag
            and not Path(tag).is_absolute()
            and ".." not in Path(tag).parts
            and "\\" not in tag
            and tag.endswith("/m7/private")
            and ":" not in tag,
            "不允许越界的本机工作台路径",
        )
        path = base / tag
    else:
        path = base / "operator" / str(port)
    require(path.resolve() == path and path.is_relative_to(base), "操作员目录异常")
    return path


def matches_service(info, proc, port, key):
    return bool(
        proc
        and info["port"] == port
        and info["release"] == key
        and all(info[k] == proc[k] for k in ("pid", "start", "root"))
        and "scripts.m7_desk" in proc["args"]
    )


def bind_operator(base, port):
    """One operator per base, because its deployment and iteration history are shared."""
    operator = state_folder(base, port)
    policy = dict(port=port, operator=digest(str(operator.relative_to(base))))
    binding = base / "operator-binding.json"
    require(not binding.is_symlink(), "工作台范围配置不能为链接")
    with (base / "operator-binding.lock").open("a") as via:
        fcntl.flock(via, fcntl.LOCK_EX)
        if binding.exists():
            require(
                json.loads(binding.read_text()) == policy,
                "该运行根目录已绑定另一工作台，请为不同端口指定独立的 NUTRI_M7_BASE",
            )
        else:
            other = 8851 if port == 8841 else 8841
            require(
                not (base / f"operator-{other}.txt").exists()
                and not (base / "operator" / str(other)).exists()
                and not (base / f"desk-{other}.json").exists(),
                "此目录已有另一端口的操作记录，请换用独立的 NUTRI_M7_BASE",
            )
            atomic(binding, policy)
        return operator


def process(pid):
    try:
        pid = int(pid)
        if pid < 2:
            return None
        path = Path("/proc") / str(pid)
        return dict(
            pid=pid,
            start=(path / "stat").read_text().split()[21],
            root=str((path / "cwd").resolve(strict=True)),
            args=(path / "cmdline").read_bytes().decode().split("\x00"),
        )
    except (OSError, IndexError, UnicodeError):
        return None


def isolated_environment(home, code, inherited):
    """No tokens, Python search path, cached user site, model home or HTTP proxy is inherited."""
    env = {
        k: inherited[k]
        for k in ("LANG", "LC_ALL", "SYSTEMROOT", "WINDIR", "WSL_DISTRO_NAME", "WSL_INTEROP")
        if k in inherited
    }
    local = home / "local"
    return dict(
        env,
        PATH="/usr/local/bin:/usr/bin:/bin:/usr/lib/wsl/lib",
        PYTHONUTF8="1",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        NUTRI_HOME=str(home),
        HOME=str(local),
        PYTHONPATH=str(code),
        TMPDIR=str(local / "tmp"),
        XDG_CACHE_HOME=str(local / "cache"),
        UV_CACHE_DIR=str(local / "cache/uv"),
        HF_HOME=str(local / "cache/hf"),
        TORCH_HOME=str(local / "cache/torch"),
        PADDLE_HOME=str(local / "cache/paddle"),
        LD_LIBRARY_PATH="/usr/lib/wsl/lib",
        PIP_NO_INDEX="1",
        UV_OFFLINE="1",
        PYTHONUNBUFFERED="1",
        NVIDIA_VISIBLE_DEVICES="void",
        CUDA_VISIBLE_DEVICES="",
        YOLO_OFFLINE="true",
        YOLO_CONFIG_DIR=str(local / "cache/ultralytics"),
        NO_ALBUMENTATIONS_UPDATE="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NO_PROXY="127.0.0.1,localhost",
    )


def connected(port, path="status", body=None):
    origin = f"http://127.0.0.1:{port}"
    post = body is not None
    req = urllib.request.Request(
        origin + "/api/" + path,
        method="POST" if post else "GET",
        data=json.dumps(body).encode() if post else None,
        headers={"Origin": origin, "Content-Type": "application/json"},
    )
    try:
        with NO_PROXY.open(req, timeout=900 if post else 4) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as exc:
        raise ValueError("工作台拒绝请求 HTTP " + str(exc.code)) from None


def free(port):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def atomic(path, record):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, mode="w", encoding="utf8"
    ) as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
    Path(stream.name).replace(path)


def device(choice):
    if choice == "cpu":
        return "cpu"
    cmd = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    try:
        p = subprocess.run(
            [cmd, "--query-gpu=name", "--format=csv,noheader"], timeout=12, capture_output=True
        )
        if p.returncode == 0 and p.stdout.strip():
            return "gpu"
    except (OSError, subprocess.TimeoutExpired):
        pass
    require(choice != "gpu", "未检测到可用 NVIDIA 设备。可选择 start.cmd cpu")
    return "cpu"


def ensure_dependencies(base, mode):
    """Install pinned wheels as real copies. The runtime then starts with an empty, disjoint cache."""
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    require(sys.version_info[:2] == (3, 12), "请使用 Ubuntu 24.04 的 Python 3.12")
    names = ["web", "ls"] + (["det", "rec"] if mode == "gpu" else [])
    bank = base / "prereq"
    index = os.getenv("UV_DEFAULT_INDEX", "https://mirrors.aliyun.com/pypi/simple")
    require(
        index.startswith("https://") and "@" not in index, "依赖源必须使用不含口令的 HTTPS 地址"
    )
    for name in names:
        prefix = bank / name
        require(prefix.resolve() == prefix, "依赖环境不能指向其他项目")
        py = prefix / "bin/python"
        lock = ROOT / "locks" / (name + ".txt")
        stamp = prefix / ".nutriloop-lock"
        pin = sha(lock)
        if not py.is_file():
            require(Path(uv).is_file(), "请先按 README 在 WSL 安装 uv")
            subprocess.run(
                [uv, "venv", "--no-python-downloads", "--python", sys.executable, str(prefix)],
                check=True,
            )
        if not stamp.exists() or stamp.read_text() != pin:
            require(Path(uv).is_file(), "首次准备需要 uv")
            print("准备独立依赖环境", name, flush=True)
            subprocess.run(
                [
                    uv,
                    "pip",
                    "sync",
                    "--python",
                    str(py),
                    "--link-mode=copy",
                    "--default-index",
                    index,
                    str(lock),
                ],
                check=True,
            )
            subprocess.run([uv, "pip", "check", "--python", str(py)], check=True)
            stamp.write_text(pin)
        # A stamp alone is not proof that the interpreter and installed distributions match.
        check = """import importlib.metadata as m,sys
from pathlib import Path
assert sys.version_info[:2]==(3,12) and Path(sys.prefix)==Path(sys.argv[1])
for s in Path(sys.argv[2]).read_text().splitlines():
 if not s.strip() or s.lstrip().startswith('#'):continue
 if ' @ ' in s:
  n,url=s.split(' @ ');assert m.version(n) in url.split('/')[-1],n
 else:
  n,v=s.split('==');assert m.version(n)==v,(n,m.version(n),v)
"""
        subprocess.run([py, "-I", "-B", "-c", check, prefix, lock], check=True)
    return bank


def expand_sources(home):
    """Restore the original executable source under its verified commit for optional retraining."""
    for blob in (home / "registry/code").glob("*/code.zip"):
        tree = blob.parent / "tree"
        with zipfile.ZipFile(blob) as z:
            for f in z.infolist():
                check_path(f.filename.rstrip("/"), nested=True)
                require((f.external_attr >> 16) & 0o170000 != 0o120000, "源码包含链接")
            if not tree.exists():
                with tempfile.TemporaryDirectory(dir=blob.parent) as t:
                    z.extractall(t)
                    Path(t).rename(tree)
            for name in z.namelist():
                if not name.endswith("/"):
                    require(actual(tree, name).read_bytes() == z.read(name), "训练源码不完整")


def layout(root, base, record, mode):
    """Each release has its own immutable materialization. Reuse no previous runtime data."""
    key = record["version"]
    home = base / "installs" / key
    require(
        home.resolve() == home and not base.is_relative_to(root) and not root.is_relative_to(home),
        "请将运行目录放在解压目录之外",
    )
    stage = home / "audit/m7/install.json"
    if not stage.exists():
        print("校验交付物并恢复已授权的运行材料，首次安装需要一些时间。", flush=True)
        proof = materialize(root, home)
        expand_sources(home)
        atomic(stage, proof)
    else:
        require(json.loads(stage.read_text())["package"] == key, "部署指针已变化")
        for r in record["body"]["entries"]:
            if r["path"].startswith("project/"):
                require(
                    sha(actual(root, r["path"][8:])) == r["sha256"],
                    "已安装版源码或资源变化，请完整重新解压",
                )
        # The M6 seal predates the exclusion list, delivery media and OCR sources.
        # Verify all installed objects, including duplicate links, without repairing them.
        restore(root, home, record["body"]["entries"], verify_only=True)
        expand_sources(home)
    bank = ensure_dependencies(base, mode)
    symlink = home / "env"
    if not symlink.exists():
        symlink.symlink_to(bank, target_is_directory=True)
    require(symlink.is_symlink() and symlink.resolve() == bank, "运行环境来源不符")
    for d in ("local/cache", "local/tmp", "audit/m7", "m7/logs"):
        (home / d).mkdir(exist_ok=True, parents=True)
    return home


def read_info(path, port, key):
    if not path.is_file():
        return None
    meta = json.loads(path.read_text())
    proc = process(meta["pid"])
    if not proc:
        return None
    require(
        matches_service(meta, proc, port, key), "另一个交付版正在运行，请用对应版本的 stop.cmd 结束"
    )
    return meta


def stop(path, port, key):
    current = read_info(path, port, key)
    if not current:
        if not free(port):
            raise ValueError("此端口由其他进程使用，不会停止它")
        print("课程工作台已停止")
        return
    for route in ("replay/status", "iterations"):
        status = connected(port, route)
        require(
            not status.get("running")
            and not any(
                j["state"] in {"training", "building", "validating"} for j in status.get("jobs", [])
            ),
            "正在执行训练或重放，请完成后再停止",
        )
    require(matches_service(current, process(current["pid"]), port, key), "进程已变化")
    os.kill(current["pid"], signal.SIGTERM)
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if not process(current["pid"]) and all(free(p) for p in range(port, port + 3)):
            if path.is_file() and json.loads(path.read_text()) == current:
                path.unlink()
            print("本次交付工作台及关联的本机标注服务均已停止")
            return
        time.sleep(0.35)
    raise RuntimeError("服务尚未完成退出，未强制停止其他进程")


def archive_choice(env, home):
    """Only the supervisor may choose a disjoint, explicitly mounted reference."""
    value = env.get("NUTRI_M7_VAULT", str(Path.home() / "nutri-loop"))
    if value.lower() in ("", "none", "off"):
        return ""
    p = Path(value)
    require(
        p.is_absolute()
        and p.resolve() == p
        and not p.is_relative_to(home)
        and not home.is_relative_to(p),
        "请指定独立的 M6 评估资料根目录",
    )
    return str(p)


def check_archive(info, selected):
    require(
        info.get("archive") == digest(selected),
        "评估档案选择变更，请先用 stop.cmd 停止原服务再启动",
    )


def replay_device(name):
    return device("cpu" if name.startswith("M-CPU-") else ("gpu" if name else "auto"))


def start(path, port, key, base, mode, record):
    archive = archive_choice(os.environ, base / "installs" / key)
    old = read_info(path, port, key)
    if old:
        check_archive(old, archive)
        status = connected(port)
        require(
            status["delivery"]["release"] == key and status["delivery"]["mode"] == mode,
            "当前运行模式不同，请先使用 stop.cmd 停止再切换",
        )
        print("复用正在运行的课程工作台", port, mode)
        return
    require(all(free(n) for n in range(port, port + 3)), "工作台或标注端口被占用，未停止其他服务")
    home = layout(ROOT, base, record, mode)
    require(desk_ready(ROOT / "outputs/desk"), "交付版前端不完整")
    env = isolated_environment(home, ROOT, os.environ)
    state = bind_operator(base, port)
    env.update(
        NUTRI_M7_OPERATOR=str(state),
        NUTRI_M7_MODE=mode,
        NUTRI_M7_VAULT=archive,
        NUTRI_M7_PORT=str(port),
    )
    log = home / "m7/logs" / f"desk-{port}.log"
    print("正在加载已核验模型和本机标注项目", port, mode, flush=True)
    with log.open("a") as stream:
        child = subprocess.Popen(
            [home / "env/web/bin/python", "-u", "-B", "-m", "scripts.m7_desk"],
            cwd=ROOT,
            env=env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    proc = process(child.pid)
    if not proc:
        raise RuntimeError("无法启动工作台，请查看 " + str(log))
    info = dict(
        pid=child.pid,
        start=proc["start"],
        root=str(ROOT),
        release=key,
        port=port,
        archive=digest(archive),
    )
    atomic(path, info)
    end = time.monotonic() + 180
    while time.monotonic() < end and child.poll() is None:
        try:
            s = connected(port)
            ok = s.get("delivery") or {}
            if ok.get("release") == key and ok["mode"] == mode and s["ledger_available"]:
                print(
                    "工作台就绪", s["deployment_id"], s["device"], "评估档案", ok["reference_ready"]
                )
                print(f"http://127.0.0.1:{port}/")
                return
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(0.45)
    raise RuntimeError("启动未完成，检查 " + str(log))


def normalize_inherited(env):
    # WSLENV on Windows passes unset names as empty strings. Remove only these
    # inherited empty values so a double-click behaves like an ordinary WSL command.
    for k in ("NUTRI_M7_PORT", "NUTRI_M7_BASE", "NUTRI_M7_VAULT", "UV_OFFLINE"):
        if env.get(k) == "":
            del env[k]


def main():
    os.umask(0o077)
    normalize_inherited(os.environ)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=["start", "stop", "status", "replay", "prepare", "restore-media", "retrain"],
    )
    parser.add_argument("choice", nargs="?", default="")
    args = parser.parse_args()
    record = load()
    key = record["version"]
    port = int(os.getenv("NUTRI_M7_PORT", "8841"))
    base = Path(os.getenv("NUTRI_M7_BASE", str(Path.home() / ".local/share/nutriloop-m7")))
    profile = base / "local-profile.txt"
    if "NUTRI_M7_BASE" not in os.environ and profile.is_file():
        import re

        name = profile.read_text().strip()
        require(
            not profile.is_symlink() and re.fullmatch("[a-zA-Z0-9_-]{1,80}", name),
            "本机独立环境名称不合法",
        )
        base = base / name
    require(
        port in (8841, 8851)
        and base.is_absolute()
        and base.resolve() == base
        and base.is_relative_to(Path.home())
        and base != Path.home()
        and not base.is_relative_to(Path.home() / "nutri-loop"),
        "不允许的端口或运行目录",
    )
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = base / f"desk-{port}.json"
    with (base / f"desk-{port}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "stop":
            return stop(path, port, key)
        if args.action in ("start", "prepare", "replay", "retrain", "restore-media"):
            bind_operator(base, port)
        if args.action == "retrain":
            # A foreground-only worker loads just the archived training snapshot. Do
            # not pass the service's credential folder or the external test vault.
            require(
                not args.choice and not read_info(path, port, key),
                "请先用 stop.cmd 停止本版工作台，然后运行 retrain.cmd",
            )
            h = layout(ROOT, base, record, device("gpu"))
            env = isolated_environment(h, ROOT, os.environ)
            return subprocess.run(
                [h / "env/web/bin/python", "-B", "-m", "scripts.m7_retrain"],
                cwd=ROOT,
                env=env,
                check=True,
            )
        if args.action == "restore-media":
            require(
                not read_info(path, port, key) and os.getenv("NUTRI_M7_MEDIA"),
                "请先停止交付服务并指定获准的独立资料目录",
            )
            h = layout(ROOT, base, record, "cpu")
            env = isolated_environment(h, ROOT, os.environ)
            env["NUTRI_M7_MEDIA"] = os.environ["NUTRI_M7_MEDIA"]
            return subprocess.run(
                [h / "env/web/bin/python", "-B", "-m", "scripts.m7_restore"],
                cwd=ROOT,
                env=env,
                check=True,
            )
        if args.action in {"start", "prepare"}:
            require(args.choice in ("", "auto", "gpu", "cpu"), "只支持 auto、gpu、cpu")
            mode = device(args.choice or "auto")
            if args.action == "prepare":
                return layout(ROOT, base, record, mode)
            return start(path, port, key, base, mode, record)
        if args.action == "replay" and not read_info(path, port, key):
            start(path, port, key, base, replay_device(args.choice), record)
        current = read_info(path, port, key)
        require(current, "尚未启动课程工作台")
        if args.action == "replay" and "NUTRI_M7_VAULT" in os.environ:
            check_archive(current, archive_choice(os.environ, base / "installs" / key))
        status = connected(port)
        require(status["delivery"]["release"] == key, "工作台不属于这份交付包")
        if args.action == "status":
            print(
                json.dumps(
                    {k: status[k] for k in ("deployment_id", "device", "delivery", "stats")},
                    ensure_ascii=False,
                )
            )
            return
        available = connected(port, "ledger")["delivery"]["replayable"]
        require(
            available, "尚未接入完整 M6 封存评估档案。已保存的结果可在账本核查，不能声称完成重放。"
        )
        name = args.choice or ("M0-s17" if "M0-s17" in available else "M-CPU-w16")
        require(name in available, "所选版本不可用")
        print("启动历史推理", name, "共 40 款。CPU 版本按正逆序分别推理，请保留窗口。", flush=True)
        r = connected(port, "replay", dict(model_id=name, seal_hash=record["body"]["seal"]))
        print("运行编号", r["request"])
        for k in ("field_f1", "map50", "text_accuracy"):
            print(f"{k}   {r['original'][k]:.4%} → {r['replayed'][k]:.4%}")
        print("核对", r["checks"])
        require(r["passed"] and all(r["checks"].values()), "存在非计时差异，原结果仍保留")
        print("重放通过。没有改变正式结果和上线版本。")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        print("NutriLoop 未完成", str(exc)[:430], file=sys.stderr)
        raise SystemExit(1) from None
