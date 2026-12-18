"""Offline M5 arithmetic and evidence checks, using only Python's standard library."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def require(ok, why):
    if not ok:
        raise ValueError(why)


def percentile(values, q):
    if not values or not 0 <= q <= 1 or any(not math.isfinite(t) or t < 0 for t in values):
        raise ValueError("时延数值或分位数无效")
    vals = sorted(values)
    pos = (len(vals) - 1) * q
    fraction = pos - int(pos)
    return vals[int(pos)] * (1 - fraction) + vals[math.ceil(pos)] * fraction


def check_history(history, first, final):
    require(
        len(history) >= 4 and history[0]["model"] == first and history[-1]["model"] == final,
        "初始或目标部署版本不符",
    )
    index = {}
    last = None
    restored = False
    for row in history:
        require(
            row["id"] not in index
            and row["previous"] == (last["id"] if last else None)
            and row["gate"].get("passed") is True,
            "切换或回滚链错误",
        )
        if last is None:
            require(row["action"] == "initial" and row["back"] is None, "起始部署无效")
        elif row["action"] == "promote":
            require(last["id"] == row["back"] and last["model"] != row["model"], "切换目标不符")
        elif row["action"] == "rollback":
            target = index.get(last["back"])
            require(
                target
                and row["model"] == target["model"]
                and row["back"] == target["back"]
                and row["gate"]["restored"] == target["id"],
                "回滚没有恢复指定权重",
            )
            if row["model"] == first:
                restored = True
        else:
            raise ValueError("未知发布动作")
        index[row["id"]] = row
        last = row
    require(restored, "没有回滚到原始部署的实测")


def check_smoke(payload, parent, validation):
    """Reject a staged result presented as a person, a real product or an online update."""
    r = payload
    require(
        r["actor"] == "fixture-review"
        and r["scope"] == "synthetic_fixture_only"
        and r["source"] == "synthetic_fixture"
        and r["human_review_count"] == 0
        and r["auto_publish"] is False
        and r["unpublished"] is True
        and r["test_data_present"] is False
        and r["formal_models_modified"] is False,
        "隔离场景与真实业务混用",
    )
    require(
        r["before"] == r["after"]
        and r["before"]["models"] == 21
        and r["before"]["versions"] == 19
        and r["before"]["digest"]
        and r["before"]["deployment"],
        "正式模型、数据快照或部署指针改变",
    )
    require(
        r["parent_model"] == parent
        and r["child_model"] != parent
        and r["parent_dataset"] != r["child_dataset"]
        and r["parent_images"] == 50
        and r["child_images"] == r["parent_images"] + 1
        and r["ingested_in_fixture"] == 1
        and r["duplicate_deduplicated"] is True
        and r["jobs_after_two_syncs"] == 1
        and r["gpu_on_sync"] is False
        and r["validation"] == validation
        and r["validation_images"] == 30,
        "新增、去重、队列或验证分区不符",
    )
    rule = r["decision"]
    require(
        rule["candidate"] == r["child_model"]
        and rule["reference"] == parent
        and type(rule["passed"]) is bool
        and bool(rule["reasons"]) != rule["passed"]
        and r["state"] == ("candidate" if rule["passed"] else "rejected")
        and all(
            r["weights"][k]["steps"] == n and r["weights"][k]["changed_tensors"] > 0
            for k, n in (("det", 540), ("rec", 120))
        ),
        "训练更新或准入记录错误",
    )


def digest(record):
    raw = json.dumps(
        record, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def gpu_gate(r, base, limits, result):
    require(
        r["device"] == base["device"] == "gpu"
        and r["mode"] == "native"
        and r["images"] == base["images"] == 30
        and r["scope"] == base["scope"] == "validation"
        and all(r[k] == base[k] for k in ("version", "split", "dictionary")),
        "GPU 评估条件不一致",
    )
    gain = r["field_f1"] - base["field_f1"]
    eligible = (
        r["field_f1"] >= limits["minimum_field_f1"]
        and gain > 1e-12
        and r["serious"] - base["serious"] <= limits["max_serious_error_delta"]
        and r["p95_ms"] <= limits["max_p95_gpu_ms"]
        and r["p95_ms"] / base["p95_ms"] <= limits["max_p95_ratio"] + 1e-12
    )
    require(
        eligible is result["passed"]
        and bool(result["reasons"]) != eligible
        and result["candidate"] == r["id"]
        and result["reference"] == base["id"]
        and abs(gain * 100 - result["field_delta_pp"]) < 1e-9,
        "GPU 选型与冻结策略不一致",
    )
    return eligible


def release_links(select, summary, info, stage, smoke):
    """Recompute the GPU gate and the persistent history exactly as committed to disk."""
    require(
        select["signature"]
        == digest({k: v for k, v in select.items() if k != "signature"})
        == summary["selection"]
        and select["validation"] == stage["validation"] == summary["version"]
        and summary["scope"] == "validation",
        "主对照与发布选型脱节",
    )
    base = select["native"][select["initial"]]
    parent = select["native"][select["parent"]]
    require(
        (base["round"], base["seed"]) == (0, 43)
        and (parent["round"], parent["strategy"], parent["seed"]) == (1, "B", 17)
        and set(select["results"]) == set(select["native"]) - {base["id"]},
        "发布范围不符",
    )
    passed = [
        k
        for k, rule in select["results"].items()
        if gpu_gate(select["native"][k], base, select["limits"], rule)
    ]
    require(
        passed == stage["native_passed"] == [parent["id"]]
        and stage["active_dataset"] == parent["dataset"],
        "准入结果与版本不匹配",
    )
    hist = info["deployments"]
    disk = dict(active=hist[-1]["id"], history=hist, signature=digest(hist))
    binary = (json.dumps(disk, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    require(
        hashlib.sha256(binary).hexdigest() == stage["deployment_sha256"]
        and len(hist) == stage["deployments"] == 8
        and len(info["snapshots"]) == stage["saved_requests"] == 6
        and info["requests_before"] == info["requests_after"],
        "部署历史或反馈数量改变",
    )
    by_id = {d["id"]: d for d in hist}
    for i, op in enumerate(hist):
        mode = op["mode"]
        row = select["native"].get(op["model"]) if mode == "native" else summary["models"].get(mode)
        require(
            row
            and row["id"] == op["model"]
            and row["device"] == op["device"]
            and digest(row) == op["model_digest"]
            and (not i or "D-" + digest(dict(op, id=None))[:16] == op["id"])
            and (mode == "native" or summary["comparisons"][mode]["passed"]),
            "部署版本或权重不符",
        )
    require(
        len({r["image_sha256"] for r in info["snapshots"].values()}) == 1
        and all(
            r["deployment"] in by_id
            and r["model"] == by_id[r["deployment"]]["model"]
            and r["mode"] == by_id[r["deployment"]]["mode"]
            and r["regions"] > 0
            for r in info["snapshots"].values()
        ),
        "请求与部署不符",
    )
    c = smoke["profile"]
    gpu_gate(c, parent, select["limits"], smoke["decision"])
    states = [j["state"] for j in smoke["journal"]]
    require(
        smoke["api_review_verified"]
        and states[:2] == ["queued", "building"]
        and states[-3:] == ["training", "validating", smoke["state"]]
        and states.count("queued") == 1
        and stage["isolated_job"] == smoke["job"]
        and stage["isolated_result"] == smoke["state"]
        and c["dataset"] == smoke["child_dataset"]
        and parent["dataset"] == smoke["parent_dataset"]
        and all(c[k] == smoke[k] for k in ("field_f1", "map50", "text_accuracy", "serious"))
        and all(c["weights"][k] == smoke["weights"][k]["weight_sha256"] for k in ("det", "rec")),
        "子模型、任务或指标不一致",
    )


def check_conversions(variants, profiles):
    base = profiles["native"]
    require(set(variants) == set(profiles) - {"native"}, "导出方案不全")
    for mode, v in variants.items():
        quantized = mode == "int8"
        param = profiles[mode]
        require(
            v["id"] == param["id"]
            and v["initial"] == base["weights"]
            and v["dataset"] == base["dataset"]
            and v["parent"] == base["id"]
            and v["exported_from"] == (base["id"] if mode == "fp32" else profiles["fp32"]["id"])
            and v["calibration_size"] == (16 if quantized else 0)
            and v["calibration_scope"] == ("training" if quantized else None)
            and v["size"] == param["bytes"] == sum(v["files"][k]["bytes"] for k in ("det", "rec"))
            and v["files"]["dictionary"]["sha256"] == param["dictionary"]
            and all(v["files"][k]["sha256"] == param["weights"][k] for k in ("det", "rec")),
            "校准范围、父权重或字典不符",
        )
        if quantized:
            require(
                all(
                    v["checks"][k]["calibration_inputs"] == n and v["checks"][k]["int8_values"] > 0
                    for k, n in (("det", 32), ("rec", 64))
                ),
                "缺少训练图校准记录",
            )


def audit(root):
    def read(name):
        return json.loads((root / name).read_text(encoding="utf-8"))

    files = read("files.json")
    required = {
        "cpu.csv",
        "timings.csv",
        "selection.json",
        "benchmark.json",
        "smoke.json",
        "switch.json",
        "milestone.json",
        "index.html",
        "variants.json",
        "fixture.png",
        "browser.json",
    }
    require(set(files) == required, "缺少证据文件")
    for k, h in files.items():
        require(
            not (root / k).is_symlink()
            and hashlib.sha256((root / k).read_bytes()).hexdigest() == h,
            k + " 摘要错误",
        )
    stage = read("milestone.json")
    select = read("selection.json")
    summary = read("benchmark.json")
    info = read("switch.json")
    smoke = read("smoke.json")
    require(
        stage["completed"]
        and stage["scope"] == "validation"
        and not stage["locked_test_evaluated"],
        "未通过开发验证",
    )
    require(
        select["parent"] == stage["active_model"] and len(select["native"]) == 21, "父版本不完整"
    )
    check_history(info["deployments"], select["initial"], select["parent"])
    require(
        info["final"] == info["deployments"][-1] and info["final"]["id"] == stage["active_id"],
        "最终指针错误",
    )
    require(
        info["checks"]["stale_write_rejected"]
        and info["checks"]["int8_rejected"]
        and len(info["snapshots"]) >= 5
        and info["checks"]["preserved_history"],
        "拒绝或快照回读证据缺失",
    )
    check_smoke(smoke, select["parent"], select["validation"])
    require(
        smoke["sample"] == files["fixture.png"]
        and smoke["before"]["deployment"] == stage["deployment_sha256"],
        "自检图片或历史部署缺少绑定",
    )
    profiles = summary["models"]
    require(set(profiles) == {"native", "fp32", "int8", "w16"}, "对照不全")
    release_links(select, summary, info, stage, smoke)
    check_conversions(read("variants.json"), profiles)
    require(len(summary["trials"]) == 8 and summary["supplementary"] == ["w16"], "测量次数不符")
    with (root / "timings.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with (root / "cpu.csv").open(encoding="utf-8-sig", newline="") as f:
        table = list(csv.DictReader(f))
    groups = defaultdict(list)
    for item in rows:
        groups[item["mode"]].append(item)
    require(
        len(rows) == 240
        and set(groups) == set(profiles)
        and len(table) == 4
        and {r["mode"] for r in table} == set(groups),
        "测量覆盖不符",
    )
    baseline = profiles["native"]
    require(baseline["id"] == select["parent"], "压缩起点不符")
    limits = select["limits"]
    decisions = {}
    for item in table:
        mode = item["mode"]
        r = profiles[mode]
        vals = groups[mode]
        require(
            r["scope"] == "validation"
            and r["version"] == select["validation"]
            and r["images"] == 30
            and r["device"] == "cpu"
            and r["threads"] == 4
            and r["batch"] == 1
            and r["warmup_per_direction"] == 5
            and r["id"] == item["model"]
            and len(vals) == 60
            and r["samples"] == 60,
            "模型身份或设备参数错误",
        )
        for k in (
            "field_f1",
            "map50",
            "text_accuracy",
            "p50_ms",
            "p95_ms",
            "serious",
            "bytes",
            "unit",
            "decimal",
            "table_accuracy",
            "nrv_accuracy",
            "coverage",
            "load_ms",
        ):
            require(float(item[k]) == r[k], "CPU 指标表错误 " + k)
        require(
            [v["image"] for v in vals[:30]] == [f"v{i:02d}" for i in range(1, 31)]
            and [v["image"] for v in vals[30:]] == [f"v{i:02d}" for i in range(30, 0, -1)]
            and all(
                v["model"] == r["id"] and v["direction"] == ("forward" if i < 30 else "reverse")
                for i, v in enumerate(vals)
            ),
            "正反顺序或同模型条件不符",
        )
        require(
            set(r["latency"])
            == {"elapsed_ms", "det_ms", "rec_ms", "parse_ms", "io_ms", "transfer_ms", "request_ms"}
            and all(
                abs(
                    float(x["request_ms"])
                    - sum(float(x[k]) for k in ("io_ms", "transfer_ms", "elapsed_ms"))
                )
                < 1e-6
                for x in vals
            ),
            "请求时延与分段计时不符",
        )
        runs = [t for t in summary["trials"] if t["mode"] == mode]
        require(
            [t["direction"] for t in runs] == ["forward", "reverse"]
            and runs[0]["field_signature"] == runs[1]["field_signature"]
            and abs((runs[0]["load_ms"] + runs[1]["load_ms"]) / 2 - r["load_ms"]) < 1e-6,
            "两次试验不一致",
        )
        for t in runs:
            times = [float(x["elapsed_ms"]) for x in vals if x["direction"] == t["direction"]]
            require(
                abs(percentile(times, 0.5) - t["p50_ms"]) < 1e-7
                and abs(percentile(times, 0.95) - t["p95_ms"]) < 1e-7,
                "正向或逆向时延不符",
            )
        for metric, stats in r["latency"].items():
            for q, label in ((0.5, "p50_ms"), (0.95, "p95_ms")):
                actual = percentile([float(x[metric]) for x in vals], q)
                require(abs(actual - stats[label]) < 1e-7, "时延重算失败")
        require(
            r["p95_ms"] == r["latency"]["elapsed_ms"]["p95_ms"]
            and r["p50_ms"] == r["latency"]["elapsed_ms"]["p50_ms"],
            "时延口径混淆",
        )
        if mode == "native":
            continue
        admitted = (
            r["parent"] == baseline["id"]
            and r["dictionary"] == baseline["dictionary"]
            and r["field_f1"] >= limits["minimum_field_f1"]
            and r["field_f1"] + limits["allowed_field_f1_drop"] + 1e-12 >= baseline["field_f1"]
            and r["serious"] - baseline["serious"] <= limits["max_serious_error_delta"]
            and r["p95_ms"] <= limits["max_p95_cpu_ms"]
            and r["p95_ms"] <= baseline["p95_ms"] * limits["max_p95_ratio"] + 1e-9
            and (r["bytes"] < baseline["bytes"] or r["p95_ms"] < baseline["p95_ms"])
        )
        require(admitted == summary["comparisons"][mode]["passed"], "CPU 准入判定与实测不符")
        decisions[mode] = admitted
    require(
        sorted(k for k, v in decisions.items() if v) == sorted(stage["cpu_passed"]),
        "CPU 准入名单变化",
    )
    return dict(
        models=21,
        validation_images=30,
        cpu_measurements=len(rows),
        admission=decisions,
        deployment=stage["active_id"],
        child=smoke["state"],
        locked_test_used=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "root", type=Path, nargs="?", default=Path(__file__).resolve().parents[1] / "evidence/m5"
    )
    print(json.dumps(audit(p.parse_args().root), ensure_ascii=False))
