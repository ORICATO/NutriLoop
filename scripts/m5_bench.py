"""CPU trials on the fixed validation set. No CLI option accepts other data or tuning scores."""

from __future__ import annotations

import fcntl
import json
import math
import os
import time
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from nutri.experiment.evaluate import evaluate_rows, validation_reference
from nutri.experiment.rounds import freeze_json, read
from nutri.release.cpu import CpuPair
from nutri.release.gate import admit
from nutri.release.optimize import load_variant
from nutri.release.registry import native_catalog
from nutri.studio.client import digest
from nutri.studio.reference import now
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha
from scripts.m4_replay import field_digest

TIMINGS = ("elapsed_ms", "det_ms", "rec_ms", "parse_ms", "io_ms", "transfer_ms", "request_ms")
MODES = ("native", "fp32", "int8")


def summary(data):
    return dict(p50_ms=float(np.percentile(data, 50)), p95_ms=float(np.percentile(data, 95)))


def summarize(runs):
    if len(runs) != 2:
        raise ValueError("需正向、反向各执行一次")
    a, b = runs
    for trial in runs:
        if (
            trial["scope"] != "validation"
            or trial["device"] != "cpu"
            or trial["threads"] != 4
            or trial["batch"] != 1
            or trial["warmup"] != 5
            or len(trial["times"]) != 30
            or len(trial["order"]) != len(set(trial["order"]))
            or len(trial["order"]) != 30
            or any(
                not math.isfinite(row[k]) or row[k] < 0 for row in trial["times"] for k in TIMINGS
            )
        ):
            raise ValueError("验证试次、覆盖或计时参数不一致")
    if b["order"] != a["order"][::-1] or any(a[k] != b[k] for k in ("model", "version", "scores")):
        raise ValueError("两次验证的模型、顺序或分数不一致")
    t = {k: summary([row[k] for trial in runs for row in trial["times"]]) for k in TIMINGS}
    scores = a["scores"]
    return dict(
        images=30,
        samples=60,
        scope="validation",
        device="cpu",
        version=a["version"],
        threads=4,
        batch=1,
        warmup_per_direction=5,
        load_ms=mean(r["load_ms"] for r in runs),
        field_f1=scores["e2e"]["f1"],
        coverage=scores["e2e"]["coverage"],
        nrv_accuracy=scores["e2e"]["nrv_accuracy"],
        text_accuracy=scores["text"]["accuracy"],
        cer=scores["text"]["cer"],
        map50=scores["map50"],
        serious=scores["serious_basis_or_unit"],
        unit=scores["errors"].get("unit", 0),
        decimal=scores["errors"].get("decimal_scale", 0),
        table_accuracy=scores["table_accuracy"],
        **t["elapsed_ms"],
        latency=t,
    )


def timing_code():
    files = [
        "scripts/m5_bench.py",
        "nutri/release/cpu.py",
        "nutri/release/cpu_worker.py",
        "nutri/service/model_worker.py",
        "nutri/service/inference.py",
        "nutri/experiment/evaluate.py",
        "nutri/fields/parse.py",
        "nutri/train/preprocess.py",
        "nutri/train/det.py",
        "nutri/train/rec.py",
        "scripts/read_cells.py",
    ]
    return {k: sha(ROOT / k) for k in files}


def trial(mode, card_id, parent, reverse, home=HOME):
    images, refs, version = validation_reference(home)
    order = sorted(images, reverse=reverse)
    tag = "reverse" if reverse else "forward"
    path = home / "m5/benchmark" / mode / tag
    data_file = path / "predictions.json"
    if (path / "receipt.json").exists():
        r = read(path / "receipt.json")
        if (
            r["model"] != card_id
            or r["code"] != timing_code()
            or r["order"] != order
            or r["version"] != version
            or sha(data_file) != r["outputs"]
        ):
            raise ValueError("已保存的验证记录不再匹配")
        return r
    print("starting", mode, tag, card_id[:10], flush=True)
    started = now()
    t = time.perf_counter()
    results = {}
    with CpuPair(parent, card_id if mode != "native" else None, home) as runner:
        cold = (time.perf_counter() - t) * 1000
        for uid in order[:5]:
            runner.recognize(images[uid][1], uid)
        for index, uid in enumerate(order, 1):
            boxes = [
                r.box for r in refs[uid][1] if r.kind != "table" and r.readability == "readable"
            ]
            results[uid] = runner.recognize(images[uid][1], uid, boxes)
            if index % 10 == 0:
                print(mode, tag, index, flush=True)
    scores = evaluate_rows(results, refs)
    scores.pop("latency")
    atomic_json(data_file, results)
    r = dict(
        started=started,
        ended=now(),
        device="cpu",
        scope="validation",
        version=version,
        model=card_id,
        mode=mode,
        direction=tag,
        threads=4,
        batch=1,
        warmup=5,
        cores=runner.cores,
        load_ms=cold,
        order=order,
        scores=scores,
        outputs=sha(data_file),
        field_signature=field_digest(results),
        code=timing_code(),
        times=[{k: results[uid][k] for k in TIMINGS} for uid in order],
    )
    freeze_json(path / "receipt.json", r)
    print(
        "measured",
        mode,
        tag,
        round(scores["e2e"]["f1"], 5),
        summary([t["elapsed_ms"] for t in r["times"]]),
        flush=True,
    )
    return r


def aggregate(home=HOME, *, recalculate=False):
    """Rebuild the admission inputs from per-image predictions without reloading any model."""
    selected = native_catalog(home)
    if read(home / "audit/m5/selection.json") != selected:
        raise ValueError("原选型记录变动")
    export = read(home / "audit/m5/conversion.json")
    p = selected["parent"]
    base = selected["native"][p]
    profiles = {}
    times = {}
    inputs = []
    codes = timing_code()
    images, refs, v = validation_reference(home)
    for mode in MODES:
        key = p if mode == "native" else export[mode]["id"]
        bytes_ = base["bytes"]
        weights = base["weights"]
        if mode != "native":
            var = load_variant(key, home)
            if var["parent"] != p or var["mode"] != mode:
                raise ValueError("父版本或格式不符")
            bytes_ = var["bytes"]
            weights = {k: var["files"][k]["sha256"] for k in ("det", "rec")}
        runs = []
        for reverse, direction in enumerate(("forward", "reverse")):
            path = home / "m5/benchmark" / mode / direction
            r = read(path / "receipt.json")
            if (
                r["code"] != codes
                or r["model"] != key
                or r["mode"] != mode
                or r["version"] != v
                or r["order"] != sorted(images, reverse=bool(reverse))
                or r["direction"] != direction
                or sha(path / "predictions.json") != r["outputs"]
            ):
                raise ValueError("测量回执与冻结方案不一致")
            if recalculate:
                data = read(path / "predictions.json")
                check = evaluate_rows(data, refs)
                check.pop("latency")
                if (
                    check != r["scores"]
                    or field_digest(data) != r["field_signature"]
                    or any(data[u]["model"] != key or data[u]["device"] != "cpu" for u in data)
                    or [{k: data[uid][k] for k in TIMINGS} for uid in r["order"]] != r["times"]
                ):
                    raise ValueError("逐图计时或指标重算失败")
            inputs.append(
                dict(
                    mode=mode,
                    direction=direction,
                    receipt=sha(path / "receipt.json"),
                    outputs=r["outputs"],
                    load_ms=r["load_ms"],
                    field_signature=r["field_signature"],
                    **summary([t["elapsed_ms"] for t in r["times"]]),
                )
            )
            runs.append(r)
        if (
            runs[0]["field_signature"] != runs[1]["field_signature"]
            or runs[0]["cores"] != runs[1]["cores"]
        ):
            raise ValueError("相同模型两次执行的字段内容或处理器集合不同")
        profiles[mode] = dict(
            base,
            **summarize(runs),
            id=key,
            mode=mode,
            bytes=bytes_,
            weights=weights,
            parent=None if mode == "native" else p,
        )
        times[mode] = runs[0]["cores"]
    if len({tuple(v) for v in times.values()}) != 1:
        raise ValueError("不同模型的处理器配置有变动")
    checks = {
        m: admit(profiles[m], profiles["native"], selected["limits"]) for m in ("fp32", "int8")
    }
    obj = dict(
        protocol="cpu-validation-paired-v1",
        scope="validation",
        version=v,
        selection=selected["signature"],
        cpu=next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            "unknown",
        ),
        cores=times["native"],
        models=profiles,
        comparisons=checks,
        trials=inputs,
        code=codes,
    )
    return dict(**obj, signature=digest(obj))


def run(home=HOME):
    selected = native_catalog(home)
    export = read(home / "audit/m5/conversion.json")
    parent = selected["parent"]
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
    cv2.setNumThreads(4)
    # Reserve the project's device lock so a GPU training job cannot bias CPU timing.
    with (home / "audit/gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for reverse in (False, True):
            for mode in reversed(MODES) if reverse else MODES:
                key = parent if mode == "native" else export[mode]["id"]
                trial(mode, key, parent, reverse, home)
    report = aggregate(home, recalculate=True)
    freeze_json(home / "audit/m5/benchmark.json", report)
    print(json.dumps(report["comparisons"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    run()
