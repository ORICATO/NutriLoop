"""M8 controlled same-device validation. Keep startup, first and steady-state separate.

No test assets and no deployment changes. Run only after other GPU work has ended.
"""

from __future__ import annotations

import math
import os
import platform
import statistics
import time

import numpy as np

from nutri.experiment.rounds import freeze_json, read
from nutri.fields.refine import VERSION, render
from nutri.release.cpu import CpuPair
from nutri.service.inference import Engine
from nutri.studio.client import digest
from nutri.studio.reference import now
from scripts.assets import HOME, ROOT, sha
from scripts.audit_m5 import audit as audit_decision
from scripts.bundle_contract import require
from scripts.m8_groups import factors, group_guard, groups
from scripts.m8_validation import assess, load_validation

PROFILES = ("native_gpu", "native_cpu", "fp32", "w16")


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def summary(run):
    data = run["trial"]
    require(
        positive(run["load_ms"])
        and positive(run["cold_ms"])
        and positive(run["weight_bytes"])
        and [t["direction"] for t in data] == ["forward", "reverse"]
        and all(
            t["warmup"] == 5
            and len(t["full"]) == len(t["baseline"]) == 30
            and all(
                positive(b) and positive(f) and f >= b
                for b, f in zip(t["baseline"], t["full"], strict=True)
            )
            for t in data
        )
        and data[0]["raw_hash"] == data[1]["raw_hash"]
        and data[0]["metrics"] == data[1]["metrics"],
        "缺少一致的双向完整计时和预测",
    )
    info = {k: v for k, v in run.items() if k != "trial"}
    info.update(measurements=60, cold_with_load_ms=run["load_ms"] + run["cold_ms"])
    for k in ("full", "baseline"):
        ms = [x for row in data for x in row[k]]
        stats = data[0]["metrics"][k]
        require(
            stats["images"] == 30 and stats["reference_fields"] == 150, "评估样本数变化"
        )
        info[k] = dict(
            stats, p50_ms=statistics.median(ms), p95_ms=float(np.percentile(ms, 95))
        )
    return info


def allow_compatibility(native, candidate, *, prior_gate, group_passed):
    require(
        native["device"] == candidate["device"] == "cpu"
        and native["mode"] == "native"
        and candidate["mode"] == "w16"
        and native["threads"] == candidate["threads"] == 4,
        "兼容版只和同机原生 CPU 比较",
    )
    failures = []
    if prior_gate is not True:
        failures.append("m5_gate")
    if group_passed is not True:
        failures.append("group_guard")
    if candidate["weight_bytes"] >= native["weight_bytes"]:
        failures.append("size")
    current = candidate["full"]
    for reference in (native["full"], candidate["baseline"]):
        for k in ("nrv_correct", "amount_emitted", "tables_exact", "field_f1"):
            if not current[k] >= reference[k]:
                failures.append(k)
        for k in (
            "fp",
            "decimal",
            "serious",
            "nrv_wrong",
            "amount_mispaired",
            "nrv_mispaired",
        ):
            if not current[k] <= reference[k]:
                failures.append(k)
        if not 0 < current["p95_ms"] <= min(3000, reference["p95_ms"] * 1.10):
            failures.append("latency")
    if (
        not 1 >= current["field_f1"] >= 0.7
        or current["field_f1"] <= candidate["baseline"]["field_f1"]
    ):
        failures.append("field_f1")
    return dict(
        passed=not failures,
        reasons=sorted(set(failures)),
        auto_publish=False,
        weight_reduction=1 - candidate["weight_bytes"] / native["weight_bytes"],
        p95_reduction=1 - current["p95_ms"] / native["full"]["p95_ms"],
    )


def models():
    audit_decision(ROOT / "evidence/m5")
    supplied = read(ROOT / "evidence/m5/benchmark.json")
    parent = read(ROOT / "evidence/m5/selection.json")["parent"]
    require(
        supplied["models"]["native"]["id"] == parent
        and supplied["comparisons"]["w16"]["passed"]
        and not supplied["comparisons"]["int8"]["passed"],
        "压缩版本与历史准入证据不符",
    )
    return parent, supplied


def observe(profile, parent, bench, images, refs):
    require(
        profile in PROFILES
        and set(images) == set(refs)
        and len(images) == 30
        and all(
            s.usage == "validation" and sha(p) == s.sanitized_sha256 and s == refs[u][0]
            for u, (s, p) in images.items()
        ),
        "只可使用完整开发验证集",
    )
    gpu = profile == "native_gpu"
    mode = "native" if profile.startswith("native") else profile
    card = bench["models"][mode]
    key = card["id"]
    require(
        (mode == "native" and key == parent) or card.get("parent") == parent,
        "待测模型来自其他父版本",
    )
    measurements = []
    results = {}
    t = time.perf_counter()
    with (
        Engine(parent, home=HOME)
        if gpu
        else CpuPair(parent, None if mode == "native" else key, HOME)
    ) as runner:
        t0 = time.perf_counter()
        u = sorted(images)[0]
        render(runner.recognize(images[u][1], u))
        t1 = time.perf_counter()
        for direction in ("forward", "reverse"):
            order = sorted(images, reverse=direction == "reverse")
            for uid in order[:5]:
                render(runner.recognize(images[uid][1], uid))
            a, b = [], []
            results = {}
            for uid in order:
                start = time.perf_counter_ns()
                item = runner.recognize(images[uid][1], uid)
                old = time.perf_counter_ns()
                latest = render(item)
                finish = time.perf_counter_ns()
                require(
                    item["model"] == key
                    and item["device"] == ("gpu" if gpu else "cpu")
                    and latest["parser_version"] == VERSION,
                    "实际模型或计算设备不一致",
                )
                a.append((old - start) / 1e6)
                b.append((finish - start) / 1e6)
                results[uid] = item
            metrics = assess(results, refs, ("baseline", "full"))
            measurements.append(
                dict(
                    direction=direction,
                    warmup=5,
                    baseline=a,
                    full=b,
                    metrics=metrics,
                    raw_hash=digest(
                        {u: (p["regions"], p["raw"]) for u, p in results.items()}
                    ),
                )
            )
            print(
                profile,
                direction,
                "F1",
                metrics["full"]["field_f1"],
                "P95",
                round(float(np.percentile(b, 95)), 2),
                flush=True,
            )
    trial = dict(
        model=key,
        device="gpu" if gpu else "cpu",
        mode=mode,
        threads=None if gpu else 4,
        weight_bytes=card["bytes"],
        load_ms=(t0 - t) * 1000,
        cold_ms=(t1 - t0) * 1000,
        trial=measurements,
    )
    brief = summary(trial)
    require(
        abs(brief["baseline"]["field_f1"] - card["field_f1"]) < 1e-10,
        "本次原解析结果与先前验证记录不同",
    )
    grouped = groups(results, refs, factors())
    return dict(
        raw=trial, summary=brief, groups={k: grouped[k] for k in ("baseline", "full")}
    )


def gate(rows, bench):
    require(set(rows) == set(PROFILES), "缺少设备档案")
    for p, row in rows.items():
        info = summary(row["raw"])
        mode = "native" if p.startswith("native") else p
        expected = bench["models"][mode]
        require(
            info == row["summary"]
            and info["model"] == expected["id"]
            and info["weight_bytes"] == expected["bytes"]
            and info["mode"] == mode
            and info["device"] == ("gpu" if p == "native_gpu" else "cpu"),
            "统计不能对应实际模型",
        )
        for key in ("baseline", "full"):
            for field in ("tp", "fp", "fn", "tables_exact", "nrv_correct", "images"):
                require(
                    sum(item[field] for item in row["groups"][key].values())
                    == info[key][field],
                    "分组指标与整体不一致",
                )
    original = rows["native_cpu"]
    variant = rows["w16"]
    strata = {
        k: group_guard(v, variant["groups"]["full"])
        for k, v in (
            ("vs_native", original["groups"]["full"]),
            ("vs_prior", variant["groups"]["baseline"]),
        )
    }
    policy = allow_compatibility(
        original["summary"],
        variant["summary"],
        prior_gate=bench["comparisons"]["w16"]["passed"],
        group_passed=all(x["passed"] for x in strata.values()),
    )
    return dict(**policy, groups=strata)


def load_acceptance(path):
    data = read(path)
    parent, bench = models()
    require(
        data["scope"] == "validation"
        and data["version"] == bench["version"]
        and data["parser"] == VERSION
        and data["parent"] == parent
        and data["locked_inference"] is False
        and data["code"] == sources()
        and data["gate"] == gate(data["runs"], bench),
        "实际兼容版评测或程序版本发生变化",
    )
    return data


def sources():
    return {
        f: sha(ROOT / f)
        for f in (
            "nutri/fields/refine.py",
            "nutri/fields/layout.py",
            "nutri/fields/parse.py",
            "scripts/m8_validation.py",
            "nutri/release/cpu.py",
            "nutri/release/cpu_worker.py",
            "scripts/m8_groups.py",
            "scripts/m8_benchmark.py",
        )
    }


def main():
    os.umask(0o077)
    parent, bench = models()
    k, images, refs, _, m = load_validation()
    require(
        k == parent and m["version"] == bench["version"],
        "硬件复测与原版使用不同验证资料",
    )
    folder = HOME / "audit/m8/hardware"
    freeze_json(
        folder / "intent.json",
        dict(
            code=sources(),
            validation=m["version"],
            profiles=list(PROFILES),
            parent=parent,
        ),
    )
    rows = {}
    for p in PROFILES:
        f = folder / (p + ".json")
        if not f.is_file():
            run = observe(p, parent, bench, images, refs)
            freeze_json(f, dict(run, when=now()))
        rows[p] = read(f)
    verdict = gate(rows, bench)
    path = HOME / "audit/m8/fallback.json"
    report = dict(
        scope="validation",
        version=m["version"],
        locked_inference=False,
        parent=parent,
        parser=VERSION,
        os=platform.system(),
        machine=platform.machine(),
        code=sources(),
        runs=rows,
        gate=verdict,
    )
    freeze_json(path, report)
    load_acceptance(path)
    print("W16", verdict, flush=True)


if __name__ == "__main__":
    main()
