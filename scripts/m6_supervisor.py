"""Compatibility boundary for the archived R0 worker, with today's foreground GPU policy.

The historical modules stay on disk unchanged. The worker imports its input pipeline,
optimizers, checkpoint writer and step functions from the verified archive. The only
in-process replacement is the per-step ownership check, which now supports an active
foreground task across midnight. This shim has no override for a missing owner or lock.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]


def bind_supervisor():
    if not os.environ.get("NUTRI_TRAIN_UID") or os.environ.get("NUTRI_FOREGROUND_TRAIN") != "1":
        raise PermissionError("复训需要持锁的前台控制器")
    from nutri.train import common, window
    from scripts.assets import HOME, ROOT

    if (
        ROOT != Path.cwd()
        or ROOT == BASE
        or ROOT.parent.parent.parent != HOME / "registry"
        or ROOT.name != "tree"
    ):
        raise PermissionError("未加载隔离的历史源码")
    # Reuse the same lease parser, owner PID, step-by-step checks and boot ID as M4/M5.
    window.ForegroundWindow = runpy.run_path(str(BASE / "nutri/train/window.py"))[
        "ForegroundWindow"
    ]
    guard = runpy.run_path(str(BASE / "nutri/train/common.py"))["require_worker"]
    if not Path(common.__file__).resolve().is_relative_to(ROOT):
        raise PermissionError("采样与学习率函数未使用历史实现")
    common.require_worker = guard


if __name__ == "__main__":
    bind_supervisor()
    from nutri.train.worker import worker

    worker(Path(sys.argv[1]))
