"""Isolated UI exercise. Human triage is never a source for the M4 control experiment."""

from __future__ import annotations

from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from nutri.experiment.rounds import path_for
from nutri.experiment.signals import prediction_files, validate_vote
from nutri.screen.app import local_only
from scripts.assets import ROOT


def app_for(n, loc, rows, suggestions, port=8821):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    local_only(app, port)
    exercise = set()
    mutex = Lock()

    def remaining():
        with mutex:
            return [uid for uid in rows if uid not in exercise]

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
            uid = vote["uid"]
            _, proof = prediction_files(loc, uid)
            validate_vote(dict(vote, actor="01", source="human_review"), proof, "human_review")
            with mutex:
                if uid in exercise:
                    raise ValueError("已完成该项演练")
                exercise.add(uid)
            return counts()
        except (KeyError, ValueError, TypeError) as exc:
            raise HTTPException(409, str(exc)) from None

    return app
