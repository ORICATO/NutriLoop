"""The only admission gate to the read-only locked evaluation. It never chooses a release."""

from __future__ import annotations

import fcntl
import re
from contextlib import contextmanager
from pathlib import Path

from nutri.experiment.rounds import freeze_json, read
from nutri.studio.client import digest
from scripts.assets import HOME, ROOT, sha


def guard(ok, why):
    if not ok:
        raise PermissionError(why)


def safe_artifact(root, key):
    """The caller can only address an ordinary file relative to an explicit root."""
    p = Path(key)
    path = root / p
    guard(
        p.parts
        and not p.is_absolute()
        and ".." not in p.parts
        and "\\" not in key
        and p.as_posix() == key
        and root.resolve() == root
        and path.resolve() == path
        and path.is_file()
        and not path.is_symlink(),
        "文件越界、缺失或已被链接替换",
    )
    return path


def validate_hashes(home, body):
    inventory = body["hashes"]
    guard(set(inventory) == {"project", "home"} and inventory["home"], "封存输入不完整")
    for group, root in (("project", ROOT), ("home", home)):
        for k, expected in inventory[group].items():
            guard(sha(safe_artifact(root, k)) == expected, "封存输入摘要变更，停止评估 " + k)


def freeze_index(home, body):
    """Publish an immutable content-addressed record after every input has been verified."""
    guard(body.get("scope") == "locked" and body["models"], "不接受其他分区")
    validate_hashes(home, body)
    seal_hash = digest(body)
    path = home / "audit/m6/seal.json"
    guard(not path.is_symlink() and path.resolve() == path, "封存路径异常")
    freeze_json(path, dict(body=body, seal=seal_hash))
    return seal_hash


def verified_index(home, seal_hash):
    try:
        path = safe_artifact(home, "audit/m6/seal.json")
        record = read(path)
        body = record["body"]
        guard(
            isinstance(seal_hash, str)
            and re.fullmatch("[a-f0-9]{64}", seal_hash)
            and record == dict(body=body, seal=seal_hash)
            and digest(body) == seal_hash
            and body["scope"] == "locked",
            "封存编号或清单不匹配",
        )
        return body
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PermissionError("无可核验的封存记录") from exc


def authorize(home, model_id, seal_hash):
    """Reject a bad identifier, missing seal or altered weight before opening a test directory."""
    body = verified_index(home, seal_hash)
    try:
        names = [r["name"] for r in body["models"]]
        guard(
            isinstance(model_id, str)
            and model_id in names
            and len(set(names)) == len(names)
            and re.fullmatch(r"[A-Za-z0-9\-]{1,40}", model_id),
            "该模型未登记或编号无效",
        )
        validate_hashes(home, body)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PermissionError("模型未获准或封存材料不完整") from exc
    return body


@contextmanager
def session(home):
    root = home / "m6"
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (root / "evaluation.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("已有封存、评估或重放任务正在执行") from None
        yield


def seal(cards, decision, *, home=HOME):
    """No client-selected subset, local score, threshold, or file path is accepted."""
    from nutri.release.catalog import anchor, inventory, manifest

    with session(home):
        expected, approved = inventory(home)
        guard(cards == expected and decision == approved, "模型清单或部署决定与已验证历史不符")
        path = home / "audit/m6/seal.json"
        if path.exists():
            key = read(safe_artifact(home, "audit/m6/seal.json"))["seal"]
            fixed = authorize(home, "M0-s17", key)
            guard(fixed["models"] == cards and fixed["decision"] == decision, "禁止重新选型")
            return anchor(home, fixed, key)
        body = manifest(expected, approved, home)
        return anchor(home, body, freeze_index(home, body))


def replay(model_id, seal_hash, *, home=HOME):
    """Run the actual weights again and compare with the immutable first pass."""
    with session(home):
        body = authorize(home, model_id, seal_hash)
        from nutri.experiment.locked import replay_one
        from nutri.release.catalog import confirm_anchor

        confirm_anchor(home, body, seal_hash)
        return replay_one(model_id, seal_hash, home)
