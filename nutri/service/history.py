"""Read-only results and foreground reruns. Never serve test pictures, text or internal paths."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import Response

from nutri.release.finalized import replay
from nutri.release.replay import safe_artifact
from nutri.studio.client import digest
from nutri.studio.reference import now
from scripts.assets import HOME, ROOT

TABLES = {"ledger.csv", "groups.csv", "paired.csv", "errors.csv", "field-counts.csv", "timings.csv"}


class History:
    def __init__(self, model, *, home=HOME, public=ROOT / "evidence/m6"):
        self.model = model
        self.home = home
        self.public = Path(public)
        self.mutex = threading.Lock()
        self.busy = None
        self.last = None
        self.error = None

    def checked(self, name):
        import hashlib

        root = self.public
        try:
            links = json.loads(safe_artifact(root, "files.json").read_text())
            content = safe_artifact(root, name).read_bytes()
            if hashlib.sha256(content).hexdigest() != links[name]:
                raise ValueError("hash")
            return content
        except (OSError, ValueError, KeyError, TypeError):
            raise HTTPException(409, "账本文件缺失或已变化，请重新核查本机证据") from None

    def ledger(self):
        try:
            data = json.loads(self.checked("ledger.json"))
            seal = json.loads(self.checked("seal.json"))
            core = seal["body"]
            s = data["summary"]
            if not (
                s["scope"] == core["scope"] == "locked"
                and seal["seal"] == s["seal"] == digest(core)
                and data["decision"] == core["decision"]
                and {k: p["model"] for k, p in s["profiles"].items()}
                == {p["name"]: p["model"] for p in core["models"]}
            ):
                raise ValueError("identity")
            return data
        except (ValueError, KeyError, TypeError):
            raise HTTPException(409, "账本与封存版本不匹配") from None

    def state(self):
        with self.mutex:
            return dict(
                running=self.busy is not None, current=self.busy, last=self.last, error=self.error
            )

    def run(self, body):
        if set(body) != {"model_id", "seal_hash"} or not all(
            type(v) is str and v for v in body.values()
        ):
            raise HTTPException(422, "只允许选择封存的版本与封存编号")
        data = self.ledger()
        name = body["model_id"]
        if body["seal_hash"] != data["summary"]["seal"] or name not in data["summary"]["profiles"]:
            raise HTTPException(409, "版本不在本次封存名单中")
        with self.mutex:
            if self.busy:
                raise HTTPException(409, "已有任务重放中，请查看进度")
            self.busy = dict(name=name, started=now())
            self.error = None
        try:
            # Release only an idle runner. Existing inference leases take precedence.
            self.model.idle(0)
            # The course bundle uses its own verified weights with the optional,
            # read-only evaluation archive. The development workbench is unchanged.
            runner = getattr(self, "replayer", replay)
            receipt = runner(name, body["seal_hash"], home=self.home)
            if not (
                receipt["name"] == name
                and receipt["seal"] == body["seal_hash"]
                and receipt["historical"] == data["formal_signature"]
                and data["summary"]["profiles"][name]["model"] == receipt["model"]
            ):
                raise ValueError("replay record mismatch")
            with self.mutex:
                self.last = receipt
            return receipt
        except (OSError, ValueError, KeyError, RuntimeError, TimeoutError, TypeError) as exc:
            code = 409
            if isinstance(exc, BlockingIOError) or isinstance(exc.__cause__, BlockingIOError):
                message = "设备正忙，请在当前训练或识别结束后重试"
            elif isinstance(exc, (RuntimeError, TimeoutError)):
                code = 503
                message = "模型推理中断，请检查本机运行环境和日志后重试"
            else:
                message = "封存材料、参考或运行记录核验失败，已停止本次重放"
            with self.mutex:
                self.error = message
            raise HTTPException(code, message) from None
        finally:
            with self.mutex:
                self.busy = None

    def install(self, app):
        @app.get("/api/ledger")
        def ledger():
            return self.ledger()

        @app.get("/api/ledger/files/{name}")
        def table(name: str):
            if name not in TABLES:
                raise HTTPException(404, "无此导出表")
            return Response(
                self.checked(name),
                media_type="text/csv; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{name}"'},
            )

        @app.get("/api/replay/status")
        def status():
            return self.state()

        @app.post("/api/replay")
        def start(body: dict):
            return self.run(body)
