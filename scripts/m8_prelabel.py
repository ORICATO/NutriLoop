"""Fault-injection rehearsal on a fresh LS instance, separate from the three real projects.

Use exactly the four public timing pictures and the same stored model hints.
No additional model calls, no paid human time, no upload outside this machine.
"""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from nutri.experiment.rounds import freeze_json, read
from nutri.fields.types import Region
from nutri.studio.backend import make_backend, serve
from nutri.studio.client import Studio, digest
from nutri.studio.codec import encode
from nutri.studio.recovery import recover
from nutri.studio.server import local_studio
from nutri.studio.service import _find_project, _tasks, credentials
from scripts.assets import HOME, ROOT, sha
from scripts.bundle_contract import require
from scripts.m8_results import TIMED
from scripts.m8_study import LAB, prepare

PORT = 8884
HOST = "http://127.0.0.1:8884"


class TimeoutAfterWrite(Studio):
    """The remote operation completes normally; its first response is discarded."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen = set()

    def call(self, verb, route, **kwargs):
        answer = super().call(verb, route, **kwargs)
        if (
            verb == "POST"
            and (route.endswith("/import") or route == "/api/predictions/")
            and route not in self.seen
        ):
            self.seen.add(route)
            raise requests.Timeout(
                "simulated response loss after a confirmed remote write"
            )
        return answer


def run(temp):
    require((LAB / "timing-suggestions.json").is_file(), "需要计时建议原始快照")
    snapshot = read(LAB / "timing-suggestions.json")
    planned = prepare()
    entries = {}
    for uid in TIMED:
        item = planned[uid]
        s = item["sample"]
        require(
            s.usage == "timing"
            and s.source_id == "off-aws"
            and s.sanitized_sha256 == sha(item["path"]),
            "只接受独立计时图",
        )
        entries[uid] = (item["path"], [Region(**r) for r in item["regions"]], 0.0)
    auth = credentials(temp / "single")
    version = snapshot["model"] + "-" + snapshot["parser"]
    app = make_backend(
        entries,
        version=version,
        secret=bytes.fromhex(auth["media"]),
        base=HOST,
        studio_port=PORT + 1,
    )
    raw = [
        dict(
            data=dict(
                image_id=u,
                image=app.state.media_url(u),
                asset=planned[u]["sample"].sanitized_sha256,
            )
        )
        for u in TIMED
    ]

    def predict(session):
        response = session.post(HOST + "/predict", json=dict(tasks=raw), timeout=10)
        response.raise_for_status()
        rows = response.json()["results"]
        require(len(rows) == len(raw), "预测条数不一致")
        for u, record in zip(TIMED, rows, strict=True):
            sample = planned[u]["sample"]
            expected = encode(entries[u][1], sample.width, sample.height)
            require(
                record["result"] == expected and record["model_version"] == version,
                "批量协议与预计算不一致",
            )
        return rows

    with requests.Session() as session:
        session.trust_env = False
        with serve(app, PORT):
            first = predict(session)
        try:
            predict(session)
        except requests.ConnectionError:
            pass
        else:
            raise ValueError("中断未生效")
        with serve(app, PORT):
            second = predict(session)
            require(first == second, "恢复后预标注发生变化")
            payload = [
                dict(t, predictions=[res] if res["result"] else [])
                for t, res in zip(raw, first, strict=True)
            ]
            with local_studio(
                temp / "rehearsal",
                PORT + 1,
                credentials=(auth["token"], auth["password"]),
            ) as real:
                _find_project(real, "M8 isolated recovery rehearsal")
                # One task is present without its prediction, as after an interrupted import.
                one = next(x for x in payload if x["predictions"])
                real.import_tasks([dict(data=one["data"])])
                simulated = TimeoutAfterWrite(real.url, auth["token"], real.project_id)
                try:
                    report = recover(simulated, payload)
                finally:
                    simulated.http.close()
                again = recover(real, payload)
                ids = _tasks(real)
                require(
                    report["uncertain_responses"] == 2
                    and report["created"] == 3
                    and report["repaired"] == 1
                    and again["created"] == again["repaired"] == 0
                    and len(ids) == 4,
                    "没有覆盖两种丢失响应情形",
                )
                require(
                    all(
                        not real.task(row["id"])["annotations"] for row in ids.values()
                    ),
                    "不得写入人工稿",
                )
    return dict(
        scope="isolated_prelabel_import",
        mode="cached_predictions_via_public_api",
        inputs="timing_only",
        predictions=snapshot["version"],
        model=snapshot["model"],
        parser=snapshot["parser"],
        images=len(TIMED),
        model_runs=0,
        human_records=0,
        endpoint_stopped_once=True,
        matching_after_restart=True,
        endpoint_batches=2,
        output_digest=digest(first),
        simulated_reply_losses=True,
        recovery=report,
        retry=again,
        code={
            p: sha(ROOT / p)
            for p in ("scripts/m8_prelabel.py", "nutri/studio/recovery.py")
        },
    )


if __name__ == "__main__":
    os.umask(0o077)
    with TemporaryDirectory() as tmp:
        result = run(Path(tmp))
    freeze_json(HOME / "audit/m8/backend.json", result)
    print("Verified", result["recovery"], result["retry"])
