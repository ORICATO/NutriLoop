"""Opt-in, local device rehearsal on an isolated deployment pointer and demo image.

Start after the CPU comparison and foreground training. The timer spans the
browser click through the first two paint frames. Approval and feedback routes
are never used. No changes are made to the primary or preview workbench.
"""

from __future__ import annotations

import os
import secrets
import tempfile
import time
from pathlib import Path
from statistics import median

from nutri.data.freeze import part, sample_from
from nutri.data.intake import media_path
from nutri.experiment.rounds import freeze_json, read
from nutri.fields.refine import VERSION
from nutri.release.deploy import Deployments
from nutri.service.api import make_app
from nutri.service.queue import FeedbackQueue
from nutri.studio.backend import serve
from nutri.studio.client import digest
from nutri.studio.reference import now
from scripts.assets import HOME, ROOT, sha
from scripts.bundle_contract import require
from scripts.m8_benchmark import load_acceptance, positive
from scripts.m8_desk import ResearchRegistry

PORT = 8877
BASE = "http://127.0.0.1:8877"


def validate_run(records, parent, cpu, admitted, idle_s):
    phases = ["cold", *(["warm"] * 5), "after_idle", "compatibility", "restored"]
    require(
        [x["phase"] for x in records] == phases and idle_s >= 180,
        "必须经历完整的空闲周期并按顺序重测",
    )
    gpu = [x for x in records if x["phase"] != "compatibility"]
    one = records[-2]
    require(
        all(
            x["model"] == parent and x["device"] == "gpu" and x["parser"] == VERSION
            for x in gpu
        )
        and one["model"] == cpu
        and one["device"] == "cpu"
        and one["parser"] == (VERSION if admitted else "v1"),
        "加载的模型、设备或结构化版本不符",
    )
    require(
        len({x["image"] for x in records}) == 1
        and len({x["fields"] for x in gpu}) == 1
        and len({x["deployment"] for x in gpu[:-1]}) == 1
        and len({x["deployment"] for x in records}) == 3,
        "回滚没有恢复相同图像的原结果或版本不一致",
    )
    require(
        all(
            positive(x["engine_ms"])
            and positive(x["post_ms"])
            and positive(x["display_ms"])
            and x["display_ms"] >= x["post_ms"] >= x["engine_ms"]
            for x in records
        ),
        "等待时间口径不一致",
    )
    return dict(
        n=len(records),
        original=gpu[0]["deployment"],
        restored=gpu[-1]["deployment"],
        cold_ms=records[0]["display_ms"],
        warm_median_ms=median(x["display_ms"] for x in records if x["phase"] == "warm"),
        after_idle_ms=records[-3]["display_ms"],
        compatibility_ms=one["display_ms"],
        restored_ms=gpu[-1]["display_ms"],
        same_gpu_fields=True,
        cpu_same_fields=one["fields"] == gpu[0]["fields"],
        idle_s=idle_s,
    )


def demo():
    frozen = HOME / "m2/private/frozen"
    row = next(x for x in part(frozen, "demo") if x["image_id"] == "A4962")
    s = sample_from(row)
    path = media_path(frozen / "demo", s)
    require(s.usage == "demo" and sha(path) == s.sanitized_sha256, "演示图版本不符")
    return {"A4962": (s, path)}


def click(pg, phase):
    pg.locator(".strip button").first.click()
    go = pg.get_by_role("button", name="开始识别", exact=True)
    go.wait_for()
    with pg.expect_response(BASE + "/api/recognize") as receipt:
        start = time.perf_counter_ns()
        go.click()
    r = receipt.value
    require(r.ok, "识别没有成功")
    x = r.json()
    received = time.perf_counter_ns()
    pg.locator(".fieldgrid [data-nutrient=sodium]").wait_for()
    pg.wait_for_function(
        "document.querySelectorAll('.fieldgrid [data-nutrient]').length===5"
    )
    pg.evaluate(
        "()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done(true))))"
    )
    end = time.perf_counter_ns()
    require(x["source"] == "demo" and x["demo_id"] == "A4962", "不得使用其他样本")
    projection = [
        {
            k: f.get(k)
            for k in (
                "nutrient",
                "status",
                "reference_status",
                "value",
                "basis",
                "unit",
                "nrv_percent",
                "operator",
            )
        }
        for f in x["fields"]
    ]
    info = dict(
        phase=phase,
        model=x["model"],
        deployment=x["deployment_id"],
        device=x["device"],
        parser=x.get("parser_version", "v1"),
        engine_ms=x["elapsed_ms"],
        post_ms=(received - start) / 1e6,
        display_ms=(end - start) / 1e6,
        fields=digest(projection),
        image=x["image_sha256"],
    )
    print(phase, x["device"], round(info["display_ms"], 1), flush=True)
    return info


def switch(pg, model, key=None, *, expected=200):
    path = "deploy" if key else "rollback"
    body = dict(expected_id=model.deployment_id)
    if key:
        body["model_id"] = key
    start = time.perf_counter()
    r = pg.request.post(
        BASE + "/api/" + path, data=body, headers={"Origin": BASE}, timeout=160000
    )
    wall = (time.perf_counter() - start) * 1000
    require(r.status == expected, "部署判定不符合预期")
    if expected == 200:
        info = r.json()
        require(
            info["id"] == model.deployment_id and info["model"] == model.model_id,
            "切换后指针不同",
        )
    else:
        require(
            model.deployment_id == body["expected_id"], "未通过准入的请求更改了部署"
        )
    return dict(
        action=path,
        status=expected,
        target=key or model.model_id,
        revision=model.deployment_id,
        ms=wall,
    )


def test_station(tmp, reg, demos, receipt):
    from playwright.sync_api import sync_playwright

    bench = read(ROOT / "evidence/m5/benchmark.json")
    cpu = bench["models"]["w16"]["id"]
    queue = FeedbackQueue(tmp / "empty-queue", None, secrets.token_bytes(32))
    model = Deployments(tmp / "release", reg)
    model.optimization = reg.validated
    app = make_app(
        queue, model, demos, port=PORT, blocked=set(), assets=ROOT / "outputs/m8/desk"
    )
    observations, edits, errors = [], [], []
    chrome = next(
        (Path.home() / ".cache/ms-playwright/chromium_headless_shell-1234").rglob(
            "chrome-headless-shell"
        )
    )
    try:
        with serve(app, PORT), sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, executable_path=str(chrome))
            pg = browser.new_page(viewport={"width": 1440, "height": 960})
            pg.set_default_timeout(90000)
            pg.on("pageerror", lambda err: errors.append(str(err)[:130]))
            edits.append(switch(pg, model, reg.parent))
            edits.append(switch(pg, model, bench["models"]["int8"]["id"], expected=422))
            # Reopen unloaded workers before the first timed user request.
            model.idle(0)
            require(model.current.runner is None, "冷启动测量残留已加载模型")
            pg.goto(BASE)
            for phase in ["cold"] + ["warm"] * 5:
                observations.append(click(pg, phase))
            idle = time.monotonic()
            print(
                "Measuring a true idle window with the ordinary 180 s threshold",
                flush=True,
            )
            while time.monotonic() - idle < 180:
                time.sleep(min(5, max(0.1, 180 - (time.monotonic() - idle))))
            elapsed = time.monotonic() - idle
            model.idle()
            require(model.current.runner is None, "空闲时未释放模型")
            observations.append(click(pg, "after_idle"))
            edits.append(switch(pg, model, cpu))
            observations.append(click(pg, "compatibility"))
            edits.append(switch(pg, model))
            observations.append(click(pg, "restored"))
            browser.close()
    finally:
        model.close()
    report = validate_run(
        observations, reg.parent, cpu, receipt["gate"]["passed"], elapsed
    )
    require(not errors and queue.stats()["events"] == 0, "产生了前端错误或无关反馈")
    again = Deployments(tmp / "release", reg)
    try:
        require(
            again.model_id == reg.parent
            and again.deployment_id == report["restored"]
            and len(again.history) == 4,
            "重启后部署记录不符",
        )
    finally:
        again.close()
    return dict(
        observations=observations,
        transitions=edits,
        summary=report,
        history_reopened=True,
        feedback_written=0,
        isolated=True,
        sample="demo",
        browser="headless_chromium",
        actual_defence_device_confirmed=False,
    )


def main():
    os.umask(0o077)
    path = ROOT / "evidence/m8/fallback.json"
    hardware = load_acceptance(path)
    demos = demo()
    reg = ResearchRegistry(demos)
    with tempfile.TemporaryDirectory() as tmp:
        result = test_station(Path(tmp), reg, demos, hardware)
    record = dict(
        result,
        when=now(),
        benchmark_sha256=sha(path),
        frontend=sha(ROOT / "outputs/m8/desk/index.html"),
    )
    freeze_json(HOME / "audit/m8/runtime.json", record)
    print(result["summary"])


if __name__ == "__main__":
    main()
