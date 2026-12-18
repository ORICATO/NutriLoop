"""One local reviewer sees the three predictions together; no chosen lists or labels."""

from __future__ import annotations

import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from nutri.experiment.rounds import (
    cohort,
    directory,
    lock_selection,
    path_for,
    predict,
    tag,
)
from nutri.experiment.signals import commit_vote, prediction_files, proposals
from nutri.screen.app import local_only
from nutri.studio.backend import serve
from scripts.assets import HOME, ROOT


def app_for(n, loc, rows, suggestions, port=8821):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    local_only(app, port)

    def remaining():
        return [uid for uid in rows if not (loc / "votes" / (uid + ".json")).exists()]

    @app.get("/")
    def index():
        return FileResponse(ROOT / "web/round/index.html")

    @app.get("/round.js")
    def js():
        return FileResponse(ROOT / "web/round/app.js", media_type="text/javascript")

    @app.get("/round.css")
    def css():
        return FileResponse(ROOT / "web/round/style.css", media_type="text/css")

    @app.get("/counts")
    def counts():
        return dict(round=n, total=len(rows), done=len(rows) - len(remaining()))

    @app.get("/photo/{uid}")
    def picture(uid: str):
        if uid not in rows:
            raise HTTPException(404)
        return FileResponse(path_for(rows[uid]), media_type="image/png")

    @app.get("/next")
    def more(index: int = 0):
        todo = remaining()
        if not todo:
            return counts()
        uid = todo[index % len(todo)]
        items, proof = prediction_files(loc, uid)
        cards = []
        for seed, obj in items.items():
            snap = obj["snapshot"]
            cards.append(
                dict(
                    seed=seed,
                    regions=[dict(kind=r["kind"], box=r["box"]) for r in snap["regions"]],
                    basis=next((r["text"] for r in snap["regions"] if r["kind"] == "basis"), ""),
                    fields=[
                        {k: f[k] for k in ("status", "raw_text", "reference_status", "issues")}
                        for f in snap["fields"]
                    ],
                    proposal=suggestions[uid][seed],
                )
            )
        return dict(
            **counts(), uid=uid, image="/photo/" + uid, cards=cards, prediction_digest=proof
        )

    @app.post("/submit")
    def submit(vote: dict):
        try:
            if set(vote) != {"uid", "signals", "prediction_digest", "confirmed", "active_ms"}:
                raise ValueError("请求字段异常")
            if vote["uid"] not in remaining():
                raise ValueError("此图已经确认或不属于当前批次")
            commit_vote(loc, dict(vote, actor="01", source="human_review"), "human_review", rows)
            return counts()
        except (KeyError, ValueError, TypeError) as exc:
            raise HTTPException(409, str(exc)) from None

    return app


def serve_coarse(n, home=HOME, port=8821):
    predict(n, home)
    loc = directory(n, home)
    items = cohort(n, home)
    hints = proposals(n)
    if set(hints) != set(items):
        raise ValueError("请先准备本轮完整粗审建议")
    with serve(app_for(n, loc, items, hints, port), port):
        print(tag(n), f"粗审入口 http://127.0.0.1:{port}/", flush=True)
        while any(not (loc / "votes" / (uid + ".json")).is_file() for uid in items):
            time.sleep(1.5)
        time.sleep(3)
        print(lock_selection(n, home), flush=True)
