"""Recover a pre-annotation import in a dedicated, single-writer LS project.

A connection lost after a POST may hide a successful write. Always re-read the
public task API first. Do not overwrite predictions, import twice on a timeout,
or modify an image after annotation has started.
"""

from __future__ import annotations

import math

import requests

from nutri.studio.client import digest
from nutri.studio.service import _tasks
from scripts.bundle_contract import require


def verify(client, tid, expected):
    record = client.task(tid)
    require(
        record["id"] == tid
        and record["project"] == client.project_id
        and record["data"] == expected["data"]
        and not record.get("annotations"),
        "任务身份变化或已有人工标注，停止恢复",
    )
    existing = record.get("predictions") or []
    planned = expected["predictions"]
    if not existing:
        return not planned
    require(len(existing) == len(planned) == 1, "已有其他批次的建议")
    old, new = existing[0], planned[0]
    require(
        old.get("model_version") == new["model_version"]
        and digest(old.get("result")) == digest(new["result"])
        and math.isclose(
            float(old.get("score", -1)), new["score"], rel_tol=1e-6, abs_tol=1e-8
        ),
        "已有预测与预先登记的模型或内容不符",
    )
    return True


def recover(client, items):
    plan = {r["data"]["image_id"]: r for r in items}
    require(
        plan
        and len(plan) == len(items)
        and all(len(r["predictions"]) <= 1 for r in items),
        "每个商品仅允许一份预标注",
    )
    versions = set()
    for r in items:
        for p in r["predictions"]:
            require(
                set(p) == {"result", "model_version", "score"}
                and p["model_version"]
                and p["result"]
                and 0 <= p["score"] <= 1,
                "预测记录不完整",
            )
            versions.add(p["model_version"])
    require(len(versions) <= 1, "模型版本不一致")
    initial = _tasks(client)
    require(set(initial) <= set(plan), "当前项目不属于这一批")
    for u, prior in initial.items():
        verify(client, prior["id"], plan[u])
    missing = [r for u, r in plan.items() if u not in initial]
    uncertain = repaired = 0
    if missing:
        try:
            client.import_tasks(missing)
        except (requests.Timeout, requests.ConnectionError):
            uncertain += 1
    tasks = _tasks(client)
    require(
        set(tasks) == set(plan)
        and all(tasks[u]["id"] == old["id"] for u, old in initial.items()),
        "批次尚未全部返回，请等待同步后重试",
    )
    for u, item in plan.items():
        tid = tasks[u]["id"]
        if verify(client, tid, item):
            continue
        proposal = item["predictions"][0]
        try:
            client.call("POST", "/api/predictions/", json=dict(proposal, task=tid))
        except (requests.Timeout, requests.ConnectionError):
            uncertain += 1
        require(verify(client, tid, item), "未确认建议写入，停止重试")
        repaired += 1
    final = _tasks(client)
    require(
        set(final) == set(plan)
        and all(
            final[u]["id"] == tasks[u]["id"] and verify(client, tasks[u]["id"], r)
            for u, r in plan.items()
        ),
        "平台复核不一致",
    )
    return dict(
        created=len(missing),
        repaired=repaired,
        verified=len(final),
        no_hints=sum(not x["predictions"] for x in items),
        uncertain_responses=uncertain,
    )
