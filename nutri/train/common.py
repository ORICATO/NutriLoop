"""Stateless sampling and durable checkpoint metadata. No ML framework imports here."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from datetime import datetime

import numpy as np

from nutri.train.supervise import atomic_json, boot_id
from nutri.train.window import SHANGHAI, ForegroundWindow, TrainingWindow
from scripts.assets import HOME, sha


def stable(data):
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def indices(n, batch, step, seed):
    """Resume by global update index even if the batch crosses an epoch boundary."""
    if n < 1 or batch < 1 or step < 0:
        raise ValueError("批次参数错误")
    sequence = []
    offset = step * batch
    while len(sequence) < batch:
        epoch, pos = divmod(offset, n)
        order = np.random.default_rng([seed, epoch]).permutation(n)
        portion = order[pos : pos + batch - len(sequence)].tolist()
        sequence.extend(portion)
        offset += len(portion)
    return sequence


def lr_at(step, total, base):
    warm = min(20, max(1, total // 10))
    if step < warm:
        return base * (step + 1) / warm
    return base * (
        0.10 + 0.90 * (1 + math.cos(math.pi * (step - warm) / max(1, total - 1 - warm))) / 2
    )


def checkpoint_pointer(folder, path, step, binding):
    if path.parent != folder or path.is_symlink() or not path.is_file() or step <= 0:
        raise ValueError("检查点无效")
    old = folder / "latest.json"
    atomic_json(old, dict(file=path.name, sha256=sha(path), step=step, binding=binding))


def load_pointer(folder, binding):
    if not (folder / "latest.json").exists():
        return None, 0
    info = json.loads((folder / "latest.json").read_text())
    p = folder / info["file"]
    if (
        info["binding"] != binding
        or p.parent != folder
        or p.is_symlink()
        or sha(p) != info["sha256"]
        or info["step"] <= 0
    ):
        raise ValueError("检查点与数据、配置或代码不匹配")
    return p, info["step"]


def publish_state(folder, suffix, save, state, binding):
    """Two slots. A failure before the pointer swap leaves the last good slot intact."""
    old, _ = load_pointer(folder, binding)
    name = "resume-1" if old and old.stem == "resume-0" else "resume-0"
    target = folder / (name + suffix)
    tmp = target.with_name(".writing" + suffix)
    save(state, str(tmp))
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    tmp.replace(target)
    checkpoint_pointer(folder, target, state["step"], binding)


def require_worker(binding):
    if not os.environ.get("NUTRI_TRAIN_UID") or os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise PermissionError("需要有效的前台训练窗口")
    foreground = os.environ.get("NUTRI_FOREGROUND_TRAIN") == "1"
    name = "m4-training-window.json" if foreground else "training-window.json"
    data = json.loads((HOME / "audit" / name).read_text())
    window = (ForegroundWindow if foreground else TrainingWindow).from_dict(data["window"])
    if (
        data["state"] != "active"
        or data["owner_pid"] != os.getppid()
        or data["binding"] != binding
        or window.uid != os.environ["NUTRI_TRAIN_UID"]
        or window.mode != ("foreground" if foreground else "training")
    ):
        raise PermissionError("训练进程和当前窗口不匹配")
    remaining = window.remaining(datetime.now(SHANGHAI), time.monotonic(), boot_id())
    if remaining <= 60:
        raise TimeoutError("训练窗口已到保存时间")
    return remaining


def resume_metadata(step, recipe):
    # No gradient scaler exists in FP32. The sampling, augmentation and framework
    # RNGs all derive from (seed,step), so there is no hidden data-loader cursor.
    return dict(
        step=step,
        seed=recipe["seed"],
        sampler_index=step * recipe["batch"],
        scheduler_step=step,
        next_rng=[recipe["seed"], step],
        amp=None,
        precision="fp32",
        binding=recipe["binding"],
    )


def validate_resume(state, step, recipe):
    expected = resume_metadata(step, recipe)
    if any(state.get(k) != v for k, v in expected.items()):
        raise ValueError("恢复状态与训练进度不匹配")
    if len(state["history"]) != step or [r["step"] for r in state["history"]] != list(
        range(1, step + 1)
    ):
        raise ValueError("曲线有重复或缺失的更新")
    return state["history"]


def record_resume(folder, binding, step, seconds):
    """Track each successful process restart, including a subsequent restart after step 50."""
    path = folder / "resumes.json"
    records = json.loads(path.read_text()) if path.is_file() else []
    if (
        not math.isfinite(seconds)
        or seconds <= 0
        or step <= 0
        or any(r["binding"] != binding or r["step"] > step for r in records)
    ):
        raise ValueError("恢复记录与本次训练不一致")
    records.append(dict(binding=binding, step=step, restore_s=seconds))
    atomic_json(path, records)
    return records


def summarize(folder, recipe, history, weights, start_step, restored, peak, updated):
    if len(history) != recipe["steps"] or not updated:
        raise ValueError("训练记录不完整或没有实际更新")
    stable_steps = history[-50:]
    out = dict(
        steps=len(history),
        initial_loss=history[0]["loss"],
        final_loss=history[-1]["loss"],
        mean_step_ms_last50=float(np.mean([r["ms"] for r in stable_steps])),
        profile_steps=len(stable_steps),
        peak_allocated_bytes=int(peak),
        weights=weights.name,
        weight_sha256=sha(weights),
        weight_bytes=weights.stat().st_size,
        resume_step=start_step,
        restore_s=restored,
        resume_events=json.loads((folder / "resumes.json").read_text())
        if (folder / "resumes.json").is_file()
        else [],
        changed_parameters=int(updated),
        binding=recipe["binding"],
        device="gpu:0",
        seed=recipe["seed"],
        save_s=history[-1]["save_s"],
    )
    atomic_json(folder / "curve.json", history)
    atomic_json(folder / "done.json", out)
    return out
