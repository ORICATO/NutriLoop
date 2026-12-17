"""Same-computer operator UI, with server-side role and content checks."""

from __future__ import annotations

import json
from dataclasses import asdict

from fastapi import HTTPException
from fastapi.responses import FileResponse

from nutri.fields.types import Region
from nutri.screen.app import local_only
from nutri.studio.backend import make_backend
from nutri.studio.codec import decode
from nutri.studio.hints import VERSION
from scripts.assets import ROOT

STATIC = ROOT / "web/review"


def review_app(book, entries, secret, port=8813):
    app = make_backend(entries, version=VERSION, secret=secret, base=f"http://127.0.0.1:{port}")
    local_only(app, port)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/app.js")
    def js():
        return FileResponse(STATIC / "app.js", media_type="text/javascript")

    @app.get("/style.css")
    def css():
        return FileResponse(STATIC / "style.css", media_type="text/css")

    @app.get("/work/counts")
    def counts():
        return {**book.counts(), "local_actor": "01" if book.roster else None}

    @app.get("/work/policy")
    def policy():
        return {"local_actor": "01" if book.roster else None}

    def local_actor(body):
        if book.roster and body.get("operator") != "01":
            raise HTTPException(403, "分工已固定，本机只处理 01。02 和 03 请使用个人离线包。")

    @app.post("/work/next")
    def choose(body: dict):
        local_actor(body)
        try:
            op, mode = body["operator"], body["mode"]
            todo = book.pending(op, mode)
            if not todo:
                return {"task": None, "counts": book.counts(), "available": 0}
            index = int(body.get("index", 0)) % len(todo)
            uid = todo[index]
            sample, task_id = book.jobs[uid]
            state = book.state(uid)
            if not book._allowed(state, op, mode):
                raise ValueError("队列已变化，请刷新")
            if state["state"] == "new" and not state.get("pending_op"):
                regions = entries[uid][1]
            else:
                regions = decode(uid, json.loads(state["payload"]), sample.width, sample.height)
            # Do not expose a test/validation flag or any unrelated item's record.
            task = dict(
                uid=uid,
                revision=state["revision"],
                message=state.get("message", ""),
                width=sample.width,
                height=sample.height,
                image=app.state.media_url(uid),
                regions=[asdict(r) for r in regions],
            )
            return dict(task=task, index=index, counts=book.counts(), available=len(todo))
        except (KeyError, ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc))

    @app.post("/work/label")
    def label(body: dict):
        local_actor(body)
        try:
            uid = body["uid"]
            regions = []
            if not 1 <= len(body["regions"]) <= 180:
                raise ValueError("框数量异常")
            for r in body["regions"]:
                if not isinstance(r.get("text"), str) or len(r["text"]) > 130:
                    raise ValueError("转写过长")
                regions.append(
                    Region(
                        uid,
                        r["region_id"],
                        r["kind"],
                        tuple(r["box"]),
                        r["text"],
                        r["readability"],
                        r.get("row_id"),
                        r.get("basis_id"),
                    )
                )
            rev = book.label(uid, body["operator"], body["revision"], regions, body["confirmed"])
            return dict(revision=rev, counts=book.counts())
        except (KeyError, ValueError, TypeError) as exc:
            raise HTTPException(409, str(exc))
        except RuntimeError:
            raise HTTPException(503, "无法写入标注平台，请保留当前页面并重试")

    @app.post("/work/review")
    def review(body: dict):
        local_actor(body)
        try:
            rev = book.review(
                body["uid"], body["operator"], body["revision"], body["accept"], body["message"]
            )
            return dict(revision=rev, counts=book.counts())
        except (KeyError, ValueError, TypeError) as exc:
            raise HTTPException(409, str(exc))
        except RuntimeError:
            raise HTTPException(503, "标注平台暂不可用，请稍后重试")

    return app
