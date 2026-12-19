"""Warm before swapping, bind one immutable deployment per request, drain retired sessions."""

from __future__ import annotations

import copy
import fcntl
import json
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from nutri.studio.client import digest
from nutri.studio.reference import now
from nutri.train.supervise import atomic_json


class Conflict(ValueError):
    """The caller rendered an older active revision."""


class Slot:
    def __init__(self, entry, registry):
        self.entry = entry
        self.registry = registry
        self.runner = None
        self.references = 0
        self.retired = False
        self.last = time.monotonic()
        self.mutex = threading.Lock()

    def get(self):
        with self.mutex:
            if self.runner is None:
                self.runner = self.registry.create(self.entry["model"])
            return self.runner

    def close(self):
        with self.mutex:
            if self.runner is not None:
                runner = self.runner
                self.runner = None
                runner.close()


class Deployments:
    """Single active pointer backed by one atomic history and compare-and-swap operations."""

    def __init__(self, root, registry):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = self.root / "deployments.json"
        self.registry = registry
        self.mu = threading.RLock()
        self.writer = threading.Lock()
        self.closed = False
        with self._write():
            if not self.path.exists():
                key = registry.initial
                entry = self._record(
                    "initial",
                    key,
                    None,
                    dict(
                        passed=True,
                        reasons=[],
                        source=getattr(registry, "initial_source", "R0-validation"),
                    ),
                    None,
                )
                self._save([entry])
            self.history = self._read()
        self.current = Slot(self.history[-1], registry)

    @contextmanager
    def _write(self):
        with self.writer, (self.root / "deploy.lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    def _record(self, action, key, old, gate, back):
        row = self.registry.get(key)
        item = dict(
            action=action,
            model=key,
            device=row["device"],
            mode=row["mode"],
            created=now(),
            previous=old["id"] if old else None,
            back=back,
            gate=gate,
            model_digest=digest(row),
            nonce=uuid.uuid4().hex,
        )
        item["id"] = getattr(self.registry, "initial_id", None) if old is None else None
        item["id"] = item["id"] or "D-" + digest(item)[:16]
        return item

    def _read(self):
        body = json.loads(self.path.read_text())
        records = body["history"]
        if (
            not records
            or digest(records) != body.get("signature")
            or body.get("active") != records[-1]["id"]
            or records[0]["model"] != self.registry.initial
        ):
            raise ValueError("部署指针与历史摘要不符")
        index = {}
        prev = None
        for d in records:
            if (
                d["id"] in index
                or not d["gate"]["passed"]
                or d["previous"] != (prev["id"] if prev else None)
                or (d["back"] is not None and d["back"] not in index)
                or digest(self.registry.get(d["model"])) != d["model_digest"]
            ):
                raise ValueError("部署历史不连续或模型与准入记录不符")
            if prev is None:
                if d["action"] != "initial" or d["back"] is not None:
                    raise ValueError("无效的初始部署")
            elif d["action"] == "promote":
                if d["back"] != prev["id"] or d["gate"] != self.registry.decision(
                    d["model"], prev["model"]
                ):
                    raise ValueError("上次切换与准入结果不一致")
            elif d["action"] == "rollback":
                restored = index.get(prev["back"])
                if not restored or restored["model"] != d["model"] or restored["back"] != d["back"]:
                    raise ValueError("回滚链断裂")
            else:
                raise ValueError("未知的部署动作")
            index[d["id"]] = d
            prev = d
        return records

    def _save(self, records):
        atomic_json(
            self.path, dict(active=records[-1]["id"], history=records, signature=digest(records))
        )

    def state(self):
        with self.mu:
            return copy.deepcopy(self.current.entry)

    @property
    def deployment_id(self):
        return self.state()["id"]

    @property
    def model_id(self):
        return self.state()["model"]

    @property
    def device(self):
        return self.state()["device"]

    def status(self):
        with self.mu:
            cur = self.current.entry
            return dict(
                model=cur["model"],
                deployment_id=cur["id"],
                device=cur["device"],
                metrics=self.registry.metrics(cur["model"]),
            )

    def catalog(self):
        with self.mu:
            active = self.current.entry
            return dict(
                active=copy.deepcopy(active),
                history=copy.deepcopy(self.history),
                items=[
                    dict(row, admission=self.registry.decision(row["id"], active["model"]))
                    for row in self.registry.list()
                ],
                limits=self.registry.limits,
                benchmark=self.registry.public_benchmark,
            )

    def __call__(self, path, uid):
        # Take the lease before the first load or any I/O. The writer can replace
        # the pointer immediately, but it may not retire this model until we return.
        with self.mu:
            if self.closed:
                raise RuntimeError("工作台已关闭")
            slot = self.current
            slot.references += 1
        try:
            snap = slot.get()(path, uid)
            if snap.get("model") != slot.entry["model"]:
                raise ValueError("推理版本与部署指针不一致")
            return dict(snap, deployment_id=slot.entry["id"])
        finally:
            with self.mu:
                slot.references -= 1
                slot.last = time.monotonic()
                close = slot.retired and slot.references == 0
            if close:
                slot.close()

    def promote(self, model_id, expected_id):
        return self._change(expected_id, model_id, "promote")

    def rollback(self, expected_id):
        return self._change(expected_id, None, "rollback")

    def _change(self, expected_id, key, action):
        with self._write():
            snapshot = self._read()
            with self.mu:
                if (
                    self.closed
                    or snapshot != self.history
                    or not expected_id
                    or self.current.entry["id"] != expected_id
                ):
                    raise Conflict("部署已改变，请刷新后重试")
                old = self.current
                prev = old.entry
            if action == "rollback":
                dest = next((d for d in snapshot if d["id"] == prev["back"]), None)
                if not dest:
                    raise Conflict("已经是最早的部署")
                key = dest["model"]
                back = dest["back"]
                gate = dict(passed=True, reasons=[], restored=dest["id"], policy="prior-admitted")
            else:
                if key == prev["model"]:
                    raise Conflict("已经使用这个版本")
                gate = self.registry.decision(key, prev["model"])
                if not gate["passed"]:
                    raise ValueError("未通过准入：" + "、".join(gate["reasons"]))
                back = prev["id"]
            record = self._record(action, key, prev, gate, back)
            candidate = Slot(record, self.registry)
            try:
                # Never hold the request admission lock during a potentially slow warm-up.
                candidate.get().warm()
                candidate.last = time.monotonic()
                with self.mu:
                    if self.closed or self.current is not old or self._read() != snapshot:
                        raise Conflict("预热期间部署状态发生变化")
                    new_list = snapshot + [record]
                    self._save(new_list)
                    self.current = candidate
                    self.history = new_list
                    old.retired = True
                    free = old.references == 0
            except BaseException:
                candidate.close()
                raise
            if free:
                old.close()
            return copy.deepcopy(record)

    def idle(self, timeout=180):
        with self.mu:
            slot = self.current
            if slot.references == 0 and time.monotonic() - slot.last >= timeout:
                slot.close()

    def close(self):
        with self.mu:
            self.closed = True
            self.current.retired = True
            if self.current.references == 0:
                self.current.close()


def promote(model_id, expected_id):
    """Convenience client for an already-running loopback service."""
    return _request("deploy", dict(model_id=model_id, expected_id=expected_id))


def rollback(expected_id):
    return _request("rollback", dict(expected_id=expected_id))


def _request(route, body):
    import requests

    origin = "http://127.0.0.1:8811"
    r = requests.post(origin + "/api/" + route, headers={"Origin": origin}, json=body, timeout=160)
    r.raise_for_status()
    return r.json()
