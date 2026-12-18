"""Local-only review of one active M3 batch. No routes for self-approval or relabelling."""

import json
from dataclasses import asdict

import requests
from fastapi import HTTPException
from fastapi.responses import HTMLResponse, Response

from nutri.screen.app import local_only
from nutri.studio.backend import make_backend
from nutri.studio.codec import decode
from nutri.studio.cold import TITLES
from scripts.assets import ROOT


def review_script():
    # Share the exact image/rectangle editor with M2, including undo and row validation.
    web = ROOT / "web"
    raw = (web / "review/app.js").read_text()
    start, rest = raw.split("// BEGIN ONLINE TRANSPORT")
    _, end = rest.split("// END ONLINE TRANSPORT")
    diff = (web / "offline/adapter.js").read_text()
    diff = diff[diff.index("function originalRegions") : diff.index("function checkLocal")]
    script = start + (web / "cold/adapter.js").read_text() + diff + end
    return (
        script.replace("，请记得导出进度", "，已写入本机")
        .replace(
            "全部已通过，请通知负责人核验封存", "本批已全部通过。记录已保存到本机，可以关闭此页。"
        )
        .replace(
            "当前编号没有可处理的任务，换人或切换工作类型后继续。",
            "本批暂无待复核图。如有退回，请等初稿修订后再复核。",
        )
        .replace("加载失败，请切换成员或刷新重试", "本机服务未连接，已确认的记录仍然保留。")
    )


def cold_app(book, entries, secret, model, port=8813):
    app = make_backend(entries, version=model, secret=secret, base=f"http://127.0.0.1:{port}")
    local_only(app, port)
    web = ROOT / "web"

    @app.get("/")
    def page():
        return HTMLResponse(
            (web / "review/index.html").read_text().replace("匿名分时操作", "本机复核")
        )

    @app.get("/app.js")
    def js():
        source = review_script()
        if getattr(book, "round_id", None):
            timer = (web / "round/correction.js").read_text()
            source = source.replace(
                "async function call(route,body){",
                timer
                + '\nasync function call(route,body){\n  if(route==="review")body.active_ms=recordTime();',
            )
            source = source.replace(
                "if(editReview)resumeReview();", "if(editReview)resumeReview();beginTime();"
            )
        return Response(source, media_type="text/javascript")

    @app.get("/style.css")
    def css():
        return Response(
            (web / "review/style.css").read_text() + (web / "offline/offline.css").read_text(),
            media_type="text/css",
        )

    @app.get("/work/counts")
    def counts():
        return {
            **book.counts(),
            "title": getattr(book, "title", None) or TITLES[book.stage],
            "stage": book.stage,
            "local_actor": "01",
        }

    @app.post("/work/next")
    def choose(body: dict):
        if body.get("operator") != "01" or body.get("mode") != "review":
            raise HTTPException(403, "仅成员 01 可复核")
        todo = book.pending("01", "review")
        if not todo:
            return dict(task=None, available=0, counts=counts())
        index = body.get("index", 0)
        if type(index) is not int:
            raise HTTPException(422, "任务序号无效")
        i = index % len(todo)
        uid = todo[i]
        s, _ = book.jobs[uid]
        state = book.state(uid)
        if not book._allowed(state, "01", "review"):
            raise HTTPException(409, "版本已变化，请刷新")
        regs = decode(uid, json.loads(state["payload"]), s.width, s.height)
        task = dict(
            uid=uid,
            width=s.width,
            height=s.height,
            regions=[asdict(x) for x in regs],
            revision=state["revision"],
            image=app.state.media_url(uid),
        )
        return dict(task=task, available=len(todo), counts=counts(), index=i)

    @app.post("/work/review")
    def review(body: dict):
        try:
            revision = book.confirm(body)
            return dict(revision=revision, counts=counts())
        except (KeyError, ValueError, TypeError, IndexError) as exc:
            raise HTTPException(409, str(exc)) from None
        except (RuntimeError, requests.RequestException):
            raise HTTPException(
                503, "平台暂时不可用。请保留页面，恢复后重新提交同一修改。"
            ) from None

    return app
