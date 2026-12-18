"""Live loopback acceptance drill using an approved demo image. Does not submit any feedback."""

from __future__ import annotations

import argparse
import os

import requests

from nutri.experiment.rounds import read
from nutri.studio.client import digest
from nutri.studio.reference import now
from nutri.train.supervise import atomic_json
from scripts.assets import HOME

ORIGIN = "http://127.0.0.1:8811"


def check(flag, reason):
    if not flag:
        raise ValueError(reason)


def request(client, path, body=None, *, form=None, expected=200):
    opts = {"data": form} if form else ({"json": body} if body is not None else {})
    r = client.request(
        "POST" if opts else "GET",
        ORIGIN + "/api/" + path,
        timeout=200,
        allow_redirects=False,
        **opts,
    )
    if r.status_code != expected:
        raise ValueError(f"{path} HTTP {r.status_code}: {r.text[:150]}")
    return r.json()


def recheck(client, report):
    data = request(client, "models")
    history = {h["id"]: h for h in data["history"]}
    for op in report["deployments"]:
        check(history.get(op["id"]) == op, "发布历史发生变化")
    for key, original in report["snapshots"].items():
        p = request(client, "requests/" + key)
        check(
            p["source"] == "demo"
            and original["digest"] == digest(p)
            and p["deployment_id"] == original["deployment"]
            and p["model"] == original["model"]
            and not p["training_eligible"],
            "历史快照未能完整回读",
        )
    return data["active"]


def exercise(home=HOME, verify=False):
    path = home / "audit/m5/switch.json"
    selection = read(home / "audit/m5/selection.json")
    parent, base = selection["parent"], selection["initial"]
    with requests.Session() as cli:
        cli.trust_env = False
        cli.headers.update(Origin=ORIGIN)
        if path.exists():
            proof = read(path)
            current = recheck(cli, proof)
            check(
                proof["final"]["model"] == parent and current["model"] == parent,
                "请核对当前服务指针",
            )
            print("preserved demo requests", len(proof["snapshots"]), "active", current["id"])
            return
        if verify:
            raise ValueError("尚无现场演练记录")
        info = request(cli, "models")
        status = request(cli, "status")
        before = info["active"]
        check(before["model"] == base, "演练需从保留的起点开始，不覆盖已有版本")
        check(
            selection["native"][parent]["seed"] == 17
            and selection["native"][parent]["round"] == 1
            and selection["native"][parent]["strategy"] == "B",
            "要求的最终版本不是 R1-B17",
        )
        rows = {r["mode"]: r for r in info["items"] if r["mode"] != "native"}
        accepted = info["benchmark"]["comparisons"]["fp32"]
        check(
            accepted["passed"] and not info["benchmark"]["comparisons"]["int8"]["passed"],
            "先核准本机比较结果",
        )
        sample = (
            "A4962" if "A4962" in {d["id"] for d in status["demos"]} else status["demos"][0]["id"]
        )
        report = dict(
            start=now(),
            scope="demo",
            demo_id=sample,
            snapshots={},
            deployments=[before],
            checks={},
            requests_before=status["stats"]["events"],
        )

        def scan(active):
            p = request(cli, "recognize", form={"demo_id": sample})
            check(
                p["model"] == active["model"]
                and p["deployment_id"] == active["id"]
                and p["device"] == active["device"]
                and p["source"] == "demo"
                and not p["training_eligible"]
                and len(p["fields"]) == 5
                and p["regions"],
                "请求绑定或识别结果有误",
            )
            report["snapshots"][p["request_id"]] = dict(
                deployment=active["id"],
                model=p["model"],
                digest=digest(p),
                mode=p["release_mode"],
                image_sha256=p["image_sha256"],
                regions=len(p["regions"]),
                elapsed_ms=p["elapsed_ms"],
                automatic=sum(f["status"] == "ok" for f in p["fields"]),
            )
            print(
                "recognized",
                active["id"],
                p["profile_label"],
                len(p["regions"]),
                "regions",
                flush=True,
            )

        def switch(active, to=None):
            payload = {"expected_id": active["id"]}
            if to:
                payload["model_id"] = to
            r = request(cli, "deploy" if to else "rollback", payload)
            check(
                r["previous"] == active["id"]
                and r["gate"]["passed"]
                and request(cli, "status")["deployment_id"] == r["id"],
                "切换未生效",
            )
            report["deployments"].append(r)
            return r

        scan(before)
        live = switch(before, parent)
        rejected = request(
            cli, "deploy", dict(model_id=rows["int8"]["id"], expected_id=live["id"]), expected=422
        )
        check(request(cli, "status")["deployment_id"] == live["id"], "拒绝后指针改变")
        report["checks"]["int8_rejected"] = rejected["detail"]
        request(cli, "rollback", dict(expected_id=before["id"]), expected=409)
        check(request(cli, "status")["deployment_id"] == live["id"], "过期部署号覆盖了新部署")
        report["checks"]["stale_write_rejected"] = True
        scan(live)
        for mode in ("fp32", "w16"):
            if mode not in rows:
                continue
            choice = next(r for r in request(cli, "models")["items"] if r["id"] == rows[mode]["id"])
            if not choice["admission"]["passed"]:
                continue
            packed = switch(live, choice["id"])
            check(packed["device"] == "cpu", "轻量版未在指定端运行")
            scan(packed)
            live = switch(packed)
            check(live["model"] == parent, "未恢复原生父模型")
        restored = switch(live)
        check(restored["model"] == base and restored["id"] != before["id"], "回滚未回到 R0 权重")
        scan(restored)
        final = switch(restored, parent)
        scan(final)
        check(
            final["device"] == "gpu" and final["model"] == parent and recheck(cli, report) == final,
            "最终版本错误",
        )
        check(len({r["image_sha256"] for r in report["snapshots"].values()}) == 1, "演示照片不一致")
        report["checks"].update(same_demo=True, rollback_to_original=True, preserved_history=True)
        report.update(
            final=final, finish=now(), requests_after=request(cli, "status")["stats"]["events"]
        )
        atomic_json(path, report)
        print(
            "active",
            final["id"],
            "switch records",
            len(report["deployments"]),
            "snapshots",
            len(report["snapshots"]),
        )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    exercise(verify=p.parse_args().verify)
