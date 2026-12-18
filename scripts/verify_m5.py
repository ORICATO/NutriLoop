"""Verify local deployment, controlled CPU trials and an isolated feedback-to-training run.

Only the validation split is scored. The local evidence writer has an explicit allowlist.
It neither publishes a model nor moves the service pointer.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import onnx
import requests

from nutri.data.snapshot import verify_snapshot
from nutri.experiment.evaluate import evaluate_rows, validation_reference
from nutri.experiment.rounds import read
from nutri.release.gate import admit
from nutri.release.half import supplement
from nutri.release.optimize import check_calibration, load_variant
from nutri.release.registry import folder_for, native_catalog, native_row
from nutri.service.iteration import Iterations, Protection
from nutri.studio.client import digest
from nutri.studio.server import local_studio
from nutri.studio.service import credentials
from nutri.train.pair import read_card
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha
from scripts.audit_m5 import audit, check_history, check_smoke, require
from scripts.m5_bench import TIMINGS, aggregate
from scripts.m5_switch import ORIGIN, recheck
from scripts.smoke_iteration import (
    FixtureQueue,
    FixtureRecognizer,
    official_digest,
    verify_run,
)

PROOFS = ROOT / "evidence/m5"
MODES = ("native", "fp32", "int8", "w16")


def cpu_trials(home):
    """Build a new combined view, preserving the original preplanned and extra receipts."""
    log = home / "audit/m5"
    primary = aggregate(home, recalculate=True)
    require(primary == read(log / "benchmark.json"), "三种预定方案的验证证据不同")
    extra = supplement(primary, home)
    require(extra == read(log / "supplement.json"), "补充测量与归档不同")
    detail = dict(primary)
    detail["primary_signature"] = detail.pop("signature")
    detail["models"] = dict(primary["models"], w16=extra["profile"])
    detail["comparisons"] = dict(primary["comparisons"], w16=extra["decision"])
    detail["trials"] = primary["trials"] + extra["trials"]
    detail["supplementary"] = ["w16"]
    detail["supplement_sha256"] = sha(log / "supplement.json")
    return detail


def graph_check(path, mode, record):
    """Count on-disk integer / half weights and graph operations independently of file names."""
    graph = onnx.load(str(path), load_external_data=False)
    onnx.checker.check_model(graph)
    data = graph.graph.initializer
    require(not any(t.external_data for t in data), "不接受外部权重引用")
    ops = Counter(n.op_type for n in graph.graph.node)
    if mode == "int8":
        count = sum(math.prod(t.dims) for t in data if t.data_type == onnx.TensorProto.INT8)
        require(
            record["int8_values"] == count > 10000
            and record["quantize_nodes"] == ops["QuantizeLinear"] > 0
            and record["dequantize_nodes"] == ops["DequantizeLinear"] > 0,
            "QDQ 图或参数计数不符",
        )
    elif mode == "w16":
        halves = {
            t.name: math.prod(t.dims) for t in data if t.data_type == onnx.TensorProto.FLOAT16
        }
        cast = {
            n.input[0]
            for n in graph.graph.node
            if n.op_type == "Cast"
            and any(a.name == "to" and a.i == onnx.TensorProto.FLOAT for a in n.attribute)
        }
        require(
            halves.keys() <= cast
            and len(halves) == record["packed_tensors"] > 0
            and sum(halves.values()) == record["packed_params"]
            and record["compute_dtype"] == "float32",
            "W16 权重与 FP32 计算恢复节点不符",
        )
    else:
        require(
            sha(path) == record["sha256"]
            and record["max_abs_error"] <= 1e-3
            and not ops["QuantizeLinear"],
            "原生转 FP32 图与对照张量证据不符",
        )


def variants(home, sel, bench):
    p = sel["parent"]
    parent = sel["native"][p]
    manifest = verify_snapshot(home / "data/versions" / parent["dataset"])
    ids = sorted(manifest["ids"], key=lambda k: digest(["m5-calibration-17", p, k]))[:16]
    expected = check_calibration(manifest, parent["dataset"], ids)
    require(len(manifest["ids"]) == 50 and len(expected) == 16, "父快照或校准范围不符")
    out = {}
    conversion = read(home / "audit/m5/conversion.json")
    for mode in MODES[1:]:
        row = bench["models"][mode]
        v = load_variant(row["id"], home)
        calibrated = expected if mode == "int8" else []
        require(
            v["parent"] == p
            and v["mode"] == mode
            and v["bytes"] == row["bytes"] == sum(v["files"][k]["bytes"] for k in ("det", "rec"))
            and v["calibration"] == calibrated
            and v["calibration_scope"] == ("training" if calibrated else None)
            and (mode == "fp32" or v["exported_from"] == out["fp32"]["id"]),
            "变体或校准来源错误",
        )
        public = {
            k: v[k]
            for k in (
                "id",
                "parent",
                "dataset",
                "files",
                "checks",
                "code",
                "operation",
                "calibration_scope",
            )
        }
        public.update(
            size=v["bytes"], calibration_size=len(calibrated), calibration_digest=digest(calibrated)
        )
        if mode != "w16":
            require(public == conversion[mode], "与导出回执不符")
        else:
            require(v == read(home / "audit/m5/supplement.json")["variant"], "补测权重不符")
        for kind, n in (("det", 32), ("rec", 64)):
            item = v["checks"][kind]
            if mode == "int8":
                require(item["calibration_inputs"] == n, "校准视图数量不符")
            graph_check(folder_for(v["id"], home) / v["files"][kind]["path"], mode, item)
        public.update(
            exported_from=v["exported_from"],
            converter=v["converter"],
            initial=v["initial"],
            config=v["config"],
        )
        out[mode] = public
    return out


def reviewed_fixture(root, home, sel, smoke):
    """Read a single existing project over Label Studio's public API. Do not create a task."""
    auth = credentials(root / "studio")
    uid = smoke["sample"]
    with local_studio(
        root / "studio/local-instance", 8832, credentials=(auth["token"], auth["password"])
    ) as client:
        client.project_id = smoke["project"]
        require(client.project_ready(), "独立标注项目未响应")
        q = FixtureQueue(root / "feedback", client, bytes.fromhex(auth["media"]), media_port=8833)
        it = Iterations(
            q, FixtureRecognizer(sel), root / "steps", Protection.frozen(home), isolated=True
        )
        with it.db() as db:
            (rec,) = db.execute("SELECT * FROM reviews").fetchall()
            logs = [json.loads(r[0]) for r in db.execute("SELECT entry FROM journal ORDER BY seq")]
        info, ann = it._verified(uid, smoke["review_revision"], rec["product"])
        detail = q.details(uid)
        (job,) = it.list()
        original = detail["original"]
        require(
            len(detail["events"]) == 1
            and detail["events"][0]["event_id"] == smoke["event"]
            and detail["events"][0]["error_type"] == smoke["observed"]["error_type"]
            and digest(original) == smoke["prediction_digest"] == info["snapshot"]
            and original["model"] == smoke["parent_model"]
            and ann
            and info == json.loads(rec["proof"])
            and info["review_id"] == rec["rid"] == smoke["review_id"]
            and all(
                info[k] == smoke[k]
                for k in ("actor", "source", "annotation", "result_sha", "project", "task")
            ),
            "平台、反馈或已核准版本不符",
        )
        require(
            rec["job"] == job["id"] == smoke["job"]
            and rec["consumed"] == it.ingested() == 1
            and job["isolated"]
            and job["reviews"] == [smoke["review_id"]]
            and job["receipt"] == digest([info])
            and job["state"] == smoke["state"]
            and job["result"]["model"] == smoke["child_model"]
            and job["result"]["gate"] == smoke["decision"]
            and logs[0]["state"] == "queued"
            and not logs[0]["gpu_started"]
            and all(r["id"] == job["id"] and r["receipt"] == job["receipt"] for r in logs)
            and [x["state"] for x in logs[-3:]] == ["training", "validating", smoke["state"]],
            "增量任务、日志或复核版本断链",
        )
        issues = {f["nutrient"]: f["issues"] for f in original["fields"]}
        return dict(
            api_review_verified=True,
            issue_details=issues,
            journal=[dict(state=r["state"], when=r["updated"]) for r in logs],
            review_digest=job["receipt"],
        )


def isolated(home, sel):
    s = read(home / "audit/m5/smoke.json")
    check_smoke(s, sel["parent"], sel["validation"])
    root = home / "m5/smoke" / s["run"]
    verified = verify_run(root, home)
    require(all(v == s[k] for k, v in verified.items() if k != "when"), "隔离训练结果改变")
    before = read(root / "before.json")
    current = official_digest(home)
    # Later legitimate deployments may append to the history. Historical evidence stays immutable.
    require(
        before == s["before"]
        and all(current[k] == before[k] for k in ("models", "versions", "digest")),
        "正式实验基准改变",
    )
    child = root / "steps/runs" / s["job"]
    card = read_card(s["child_model"], child)
    dest = child / "runs/m3" / card["binding"] / "validation"
    record = read(dest / "metrics.json")
    _, refs, version = validation_reference(home)
    independently_scored = evaluate_rows(read(dest / "predictions.json"), refs)
    row = native_row(card, record)
    api = reviewed_fixture(root, home, sel, s)
    require(
        all(record[k] == v for k, v in independently_scored.items())
        and record["version"] == version
        and record["dataset"] == s["child_dataset"]
        and card["review_digest"] == api["review_digest"]
        and admit(row, sel["native"][sel["parent"]], sel["limits"]) == s["decision"],
        "子模型验证或判定重算失败",
    )
    return dict(s, **api, profile=row), root / "feedback/images" / (s["sample"] + ".png")


def service(home, sel):
    live = read(home / "audit/m5/switch.json")
    history = live["deployments"]
    check_history(history, sel["initial"], sel["parent"])
    require(
        live["requests_before"] == live["requests_after"]
        and history[-1] == live["final"]
        and live["final"]["device"] == "gpu"
        and all(live["checks"].values())
        and len({v["image_sha256"] for v in live["snapshots"].values()}) == 1,
        "切换演练缺少回滚、拒绝或同图证据",
    )
    with requests.Session() as cli:
        cli.trust_env = False
        cli.headers.update(Origin=ORIGIN)
        current = recheck(cli, live)
    print("8811 当前部署", current["id"], current["mode"], current["device"], flush=True)
    browser = read(home / "audit/m5/browser.json")
    require(
        not browser["errors"]
        and browser["native_versions"] == 21
        and browser["cpu_profiles"] == 4
        and all(
            browser[k]
            for k in (
                "original_feedback_preserved",
                "no_int8_deploy_button",
                "w16_switch_available",
                "queue_no_synthetic_items",
                "queue_defaults_off",
            )
        )
        and {390, 1440} <= set(browser["verified_widths"])
        and all(sha(ROOT / "outputs/m5" / k) == v for k, v in browser["screenshots"].items()),
        "页面或本机截图凭据不完整",
    )
    return live, browser


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def write_tables(home, folder, bench):
    """A validation product has the same pseudonym in all eight trials."""
    summary = []
    raw = []
    order = read(home / "m5/benchmark/native/forward/receipt.json")["order"]
    aliases = {u: f"v{i:02d}" for i, u in enumerate(order, 1)}
    for mode in MODES:
        r = bench["models"][mode]
        summary.append(
            dict(
                mode=mode,
                model=r["id"],
                **{
                    k: r[k]
                    for k in (
                        "bytes",
                        "field_f1",
                        "map50",
                        "text_accuracy",
                        "p50_ms",
                        "p95_ms",
                        "serious",
                        "decimal",
                        "unit",
                        "table_accuracy",
                        "nrv_accuracy",
                        "coverage",
                        "load_ms",
                    )
                },
            )
        )
        for way in ("forward", "reverse"):
            trial = read(home / "m5/benchmark" / mode / way / "receipt.json")
            for uid, values in zip(trial["order"], trial["times"], strict=True):
                raw.append(
                    dict(
                        mode=mode,
                        model=trial["model"],
                        image=aliases[uid],
                        direction=way,
                        **{k: values[k] for k in TIMINGS},
                    )
                )
    write_csv(folder / "cpu.csv", summary)
    write_csv(folder / "timings.csv", raw)


def build(home, folder):
    log = home / "audit/m5"
    sel = native_catalog(home)
    require(sel == read(log / "selection.json"), "选型依据已变")
    live, browser = service(home, sel)
    print("重算四种 CPU 方案、逐图预测与校准来源", flush=True)
    bench = cpu_trials(home)
    packed = variants(home, sel, bench)
    print("通过独立标注项目公开 API 回读任务，重算增量候选得分", flush=True)
    smoke, image = isolated(home, sel)
    p = sel["parent"]
    passed = [k for k, v in sel["results"].items() if v["passed"]]
    row = sel["native"][p]
    require(
        passed == [p]
        and (row["round"], row["strategy"], row["seed"]) == (1, "B", 17)
        and len(live["deployments"]) == 8
        and len(live["snapshots"]) == 6,
        "与已选定的 R1-B17 或完整的切换演练不符",
    )
    milestone = dict(
        stage="M5",
        state="verified",
        completed=True,
        next="M6",
        scope="validation",
        validation=sel["validation"],
        groups=30,
        locked_test_evaluated=False,
        recipe=sel["recipe"],
        active_id=live["final"]["id"],
        active_model=p,
        device=live["final"]["device"],
        active_dataset=row["dataset"],
        deployments=len(live["deployments"]),
        deployment_sha256=smoke["before"]["deployment"],
        saved_requests=len(live["snapshots"]),
        native_candidates=len(sel["results"]),
        native_passed=passed,
        cpu_measurements=240,
        cpu_passed=[k for k, v in bench["comparisons"].items() if v["passed"]],
        supplementary=bench["supplementary"],
        isolated_job=smoke["job"],
        isolated_result=smoke["state"],
        synthetic_images_in_main_experiment=0,
        verified_browser_at=browser["when"],
    )
    payload = dict(
        milestone=milestone,
        selection=sel,
        benchmark=bench,
        variants=packed,
        switch=live,
        smoke=smoke,
        browser=browser,
    )
    for name, record in payload.items():
        atomic_json(folder / (name + ".json"), record)
    write_tables(home, folder, bench)
    shutil.copyfile(image, folder / "fixture.png")
    html = (ROOT / "web/m5/index.html").read_text(encoding="utf8")
    require(html.count("__M5_DATA__") == 1, "缺少离线模板")
    # Embed a compact, escaped copy so double-clicking index.html needs no local server.
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    (folder / "index.html").write_text(html.replace("__M5_DATA__", data), encoding="utf-8")
    atomic_json(
        folder / "files.json", {p.name: sha(p) for p in sorted(folder.iterdir()) if p.is_file()}
    )
    return audit(folder)


def verify(home=HOME, *, publish=False, require_complete=False):
    log = home / "audit/m5"
    with tempfile.TemporaryDirectory(dir=log) as tmp:
        stage = Path(tmp)
        report = build(home, stage)
        if publish:
            # Only course evidence is copied. Ignore private records and never replace the live model.
            PROOFS.mkdir(exist_ok=True, parents=True)
            for k in [*read(stage / "files.json"), "files.json"]:
                target = PROOFS / k
                require(not target.is_symlink(), "证据路径异常")
                if target.exists() and sha(target) == sha(stage / k):
                    continue
                with tempfile.NamedTemporaryFile(dir=PROOFS, delete=False) as f:
                    f.write((stage / k).read_bytes())
                Path(f.name).replace(target)
            atomic_json(log / "milestone.json", read(stage / "milestone.json"))
        if require_complete or publish:
            require(
                audit(PROOFS) == report
                and read(PROOFS / "files.json") == read(stage / "files.json")
                and read(log / "milestone.json") == read(stage / "milestone.json"),
                "本机重算与课程证据不一致",
            )
        return report


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--publish", action="store_true", help="仅生成本地 evidence/m5，不发布模型")
    p.add_argument("--require-complete", action="store_true", help="逐项对比本机重算与已有证据")
    args = p.parse_args()
    print(
        json.dumps(
            verify(publish=args.publish, require_complete=args.require_complete), ensure_ascii=False
        )
    )
