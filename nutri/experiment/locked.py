"""Read-only scoring and genuine reruns over a pre-sealed cohort.

This is the only inference entrypoint that can resolve the locked reference directory.
Admission and model selection are completed on validation before this module reads any image.
Predictions, including the diagnostic OCR crops, remain under the private runtime home.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import tempfile
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from nutri.data.freeze import part, sample_from
from nutri.experiment.evaluate import classify, evaluate_rows
from nutri.experiment.ledger import summarize
from nutri.experiment.rounds import freeze_json, read
from nutri.fields.metrics import score_fields
from nutri.fields.parse import parse
from nutri.fields.types import Region
from nutri.release.catalog import POLICY, confirm_anchor
from nutri.release.cpu import CpuPair
from nutri.release.replay import authorize, guard, safe_artifact, session
from nutri.service.inference import Engine
from nutri.studio.client import annotation_hash, digest
from nutri.studio.codec import decode
from nutri.studio.reference import now, truth
from nutri.studio.seal import verify_reference
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, sha

TIMES = ("elapsed_ms", "det_ms", "rec_ms")
CPU_TIMES = TIMES + ("io_ms", "transfer_ms", "request_ms", "parse_ms")


def locked_reference(home, model_id, key):
    """Authenticate the reference against M2 and every executable input before scoring."""
    body = authorize(home, model_id, key)
    confirm_anchor(home, body, key)
    spec = body["holdout"]
    root = home / "evaluation/locked" / spec["split"]
    guard(
        root.resolve() == root
        and root.is_dir()
        and not any(p.is_symlink() for p in root.rglob("*")),
        "锁定目录无效",
    )
    ref = verify_reference(root)
    guard(all(ref[k] == v for k, v in spec.items()), "测试数据版本与 M2 保存的引用不一致")
    members = part(home / "m2/private/frozen", "test")
    allowed = {r["image_id"]: sample_from(r) for r in members}
    annotations = [
        json.loads(line) for line in (root / "annotations.jsonl").read_text().splitlines()
    ]
    guard(
        len(allowed) == len(annotations) == spec["count"]
        and digest(annotations) == ref["source_digest"],
        "锁定参考来源或规模变化",
    )
    refs = {}
    images = {}
    tasks = set()
    fields = []
    for row in annotations:
        sample = sample_from(row["sample"])
        u = sample.image_id
        approval = row["approval"]
        guard(
            u in allowed
            and u not in refs
            and sample == allowed[u]
            and sample.usage == "test"
            and u == approval["image_id"]
            and approval["usage"] == "test"
            and approval["split"] == spec["split"]
            and approval["project_id"] == spec["project_id"]
            and approval["decision"] == "approved"
            and approval["task_id"] not in tasks
            and approval["sha256"]
            == annotation_hash(dict(id=approval["annotation_id"], result=row["result"])),
            "锁定商品或复核签名异常",
        )
        tasks.add(approval["task_id"])
        path = safe_artifact(root, "images/" + u + ".png")
        guard(
            ref["files"]["images/" + u + ".png"] == sample.sanitized_sha256, "测试图与原商品不对应"
        )
        regs = decode(u, row["result"], sample.width, sample.height)
        fields.extend(v.as_record() for v in truth(sample, regs))
        images[u] = path
        refs[u] = (sample, regs)
    frozen = [json.loads(line) for line in (root / "fields.jsonl").read_text().splitlines()]
    guard(
        list(refs) == sorted(allowed)
        and len(fields) == spec["fields"]
        and digest(fields) == digest(frozen),
        "锁定原文解码或字段与原始封存不一致",
    )
    return body, images, refs


def score(predictions, refs):
    """Reuse the exact M3/M4 scorer. Refine the legacy missing-amount label only for diagnostics."""
    if (
        not refs
        or set(predictions) != set(refs)
        or any(sample.usage != "test" for sample, _ in refs.values())
    ):
        raise ValueError("仅计入同一测试商品集合")
    metrics = evaluate_rows(predictions, refs)
    errors = {}
    counts = {}
    targets = Counter()
    nrv = {}
    nutrients = Counter()
    for num, u in enumerate(sorted(refs), 1):
        tag = f"T{num:02d}"
        s, boxes = refs[u]
        targets.update(r.kind for r in boxes)
        labels = truth(s, boxes)
        observed = [Region(**r) for r in predictions[u]["regions"]]
        has_table = any(r.kind == "table" for r in observed)
        predicted = {f.nutrient: replace(f, image_id=u) for f in parse(observed)}
        result = score_fields(list(predicted.values()), labels)
        counts[tag] = [result[k] for k in ("tp", "fp", "fn")]
        for actual in labels:
            pred = predicted[actual.nutrient]
            category = classify(actual, pred, has_table)
            if category == "name_missing" and "amount_missing" in pred.issues:
                category = "amount_or_row"
            field = tag + "/" + actual.nutrient
            errors[field] = category
            nrv[field] = bool(
                pred.reference_status == "ok"
                and pred.basis == actual.basis
                and pred.nrv_percent == actual.nrv_percent
            )
            nutrients[actual.nutrient] += int(category == "correct")
    overall = metrics["e2e"]
    guard(
        [sum(x) for x in zip(*counts.values())] == [overall[k] for k in ("tp", "fp", "fn")]
        and len(errors) == overall["reference_fields"] == len(refs) * 5
        and sum(nutrients.values()) == overall["tp"]
        and len(nrv) == overall["nrv_count"]
        and abs(sum(nrv.values()) / len(nrv) - overall["nrv_accuracy"]) < 1e-12,
        "逐图分母或主指标不一致",
    )
    return dict(
        metrics=metrics,
        counts=counts,
        errors=errors,
        targets=dict(targets),
        nrv_correct=nrv,
        nutrient_hits=dict(nutrients),
    )


def comparable(metrics):
    return {k: v for k, v in metrics.items() if k != "latency"}


def compare(old, new):
    guard(
        all(old[k] == new[k] for k in ("name", "model", "device", "seal", "version", "image_ids")),
        "重放的模型或图片不属于同一封存版本",
    )
    return dict(
        counts_equal=old["counts"] == new["counts"],
        scores_equal=comparable(old["metrics"]) == comparable(new["metrics"]),
        output_equal=old["output_digest"] == new["output_digest"],
        field_equal=old["field_digest"] == new["field_digest"],
        errors_equal=old["errors"] == new["errors"],
    )


def verify_trial(profile, stamp, values, key, version, order, direction):
    guard(
        stamp["seal"] == key
        and stamp["version"] == version
        and all(profile[k] == stamp[k] for k in ("model", "device", "name", "mode"))
        and stamp["order"] == order
        and set(order) == set(values)
        and len(set(order)) == len(order)
        and stamp["warmup"] == POLICY["warmup"]
        and stamp["direction"] == direction
        and math.isfinite(stamp["load_ms"])
        and stamp["load_ms"] > 0
        and stamp["raw_digest"] == digest(values),
        "封存评估回执不一致",
    )
    cpu = profile["device"] == "cpu"
    if cpu:
        guard(
            stamp["threads"] == 4 and stamp["batch"] == 1 and len(set(stamp["cores"])) == 4,
            "CPU 运行条件不符",
        )
    for v in values.values():
        guard(
            v["model"] == profile["model"]
            and v["device"] == profile["device"]
            and all(math.isfinite(v[k]) and v[k] >= 0 for k in (CPU_TIMES if cpu else TIMES))
            and v["elapsed_ms"] > 0,
            "推理设备或计时无效",
        )
        if cpu:
            guard(
                abs(v["request_ms"] - v["io_ms"] - v["transfer_ms"] - v["elapsed_ms"]) < 1e-5,
                "读盘与请求计时不一致",
            )


@contextmanager
def engine(p, home):
    if p["device"] == "gpu":
        with Engine(p["model"], home=home) as net:
            yield net
        return
    with (home / "audit/gpu.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cores = os.sched_getaffinity(0)
        threads = cv2.getNumThreads()
        try:
            os.sched_setaffinity(0, sorted(cores)[:4])
            cv2.setNumThreads(4)
            with CpuPair(p["origin"], p["model"] if p["mode"] != "native" else None, home) as net:
                yield net
        finally:
            os.sched_setaffinity(0, cores)
            cv2.setNumThreads(threads)


def signatures(values):
    """Do not include elapsed time in equality checks of model output."""
    semantic = (
        "nutrient",
        "basis",
        "operator",
        "value",
        "unit",
        "status",
        "nrv_percent",
        "reference_status",
        "issues",
    )
    return dict(
        output_digest=digest(
            {
                u: {k: v[k] for k in ("regions", "raw", "fields", "reference_ocr")}
                for u, v in values.items()
            }
        ),
        field_digest=digest(
            {u: [{k: r[k] for k in semantic} for r in v["fields"]] for u, v in values.items()}
        ),
    )


def load_trial(path, p, key, version, order, direction):
    receipt = read(safe_artifact(path, "receipt.json"))
    guard(receipt["signature"] == digest(receipt["record"]), "已完成试次回执损坏")
    stamp = receipt["record"]
    outputs = safe_artifact(path, "predictions.json")
    guard(sha(outputs) == stamp["file_sha256"], "已保存预测发生变化")
    values = read(outputs)
    verify_trial(p, stamp, values, key, version, order, direction)
    return stamp, values


def run_trial(path, p, key, version, images, refs, direction, home):
    """Persist a whole trial or nothing. Interrupted partial timings never enter the percentile."""
    order = sorted(images, reverse=direction == "reverse")
    if path.exists():
        load_trial(path, p, key, version, order, direction)
        return
    guard(
        direction in POLICY[p["device"] + "_passes"] and len(order) == POLICY["images"],
        "方向或图片数量不符合协议",
    )
    started = now()
    clock = time.perf_counter()
    results = {}
    with engine(p, home) as net:
        load_ms = (time.perf_counter() - clock) * 1000
        cores = sorted(os.sched_getaffinity(0))
        for uid in order[: POLICY["warmup"]]:
            net.recognize(images[uid], uid)
        for i, u in enumerate(order, 1):
            # Additional reference boxes are handled by the same diagnostic OCR pass as M4,
            # strictly after full-image detection, OCR, parsing and timing have completed.
            boxes = [r.box for r in refs[u][1] if r.kind != "table" and r.readability == "readable"]
            results[u] = net.recognize(images[u], u, boxes)
            if i % 10 == 0:
                print(p["name"], direction, i, "/", len(order), flush=True)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as t:
        loc = Path(t) / "complete"
        stored = loc / "predictions.json"
        atomic_json(stored, results)
        stamp = dict(
            name=p["name"],
            model=p["model"],
            mode=p["mode"],
            device=p["device"],
            direction=direction,
            version=version,
            seal=key,
            started=started,
            finished=now(),
            order=order,
            warmup=POLICY["warmup"],
            load_ms=load_ms,
            raw_digest=digest(results),
            file_sha256=sha(stored),
            cores=cores,
            threads=4 if p["device"] == "cpu" else None,
            batch=1 if p["device"] == "cpu" else None,
        )
        verify_trial(p, stamp, results, key, version, order, direction)
        freeze_json(loc / "receipt.json", dict(record=stamp, signature=digest(stamp)))
        for f in loc.iterdir():
            f.chmod(0o400)
        loc.rename(path)


def distribution(times):
    """Use a single ordered list of measurements, never the mean of two quantiles."""

    def entry(x):
        return dict(p50_ms=float(np.percentile(x, 50)), p95_ms=float(np.percentile(x, 95)))

    return {k: entry([r[k] for r in times]) for k in times[0]}


def measured(p, base, key, version, refs):
    """Check signed trial inputs before reconstructing every numerator and denominator."""
    ordered = sorted(refs)
    stats = None
    trials = []
    timings = []
    sig = None
    for direction in POLICY[p["device"] + "_passes"]:
        path = base / p["name"] / direction
        order = ordered[::-1] if direction == "reverse" else ordered
        stamp, values = load_trial(path, p, key, version, order, direction)
        scored = score(values, refs)
        signatures_now = signatures(values)
        if stats is None:
            stats = scored
            sig = signatures_now
        else:
            guard(
                sig["field_digest"] == signatures_now["field_digest"]
                and comparable(stats["metrics"]) == comparable(scored["metrics"])
                and stats["counts"] == scored["counts"]
                and stats["errors"] == scored["errors"]
                and stamp["cores"] == trials[0]["cores"],
                "同一 CPU 方案两次的字段、指标或设备不一致",
            )
        metrics = CPU_TIMES if p["device"] == "cpu" else TIMES
        sample_times = [{k: values[u][k] for k in metrics} for u in order]
        timings.extend(sample_times)
        trials.append(
            dict(
                direction=direction,
                load_ms=stamp["load_ms"],
                warmup=stamp["warmup"],
                started=stamp["started"],
                finished=stamp["finished"],
                order_digest=digest(order),
                receipt=sha(path / "receipt.json"),
                output_file=stamp["file_sha256"],
                cores=stamp["cores"],
                threads=stamp["threads"],
                batch=stamp["batch"],
                times=sample_times,
                **signatures_now,
            )
        )
    stats["metrics"]["latency"] = distribution(timings)
    return dict(
        **p,
        **stats,
        **sig,
        scope="locked",
        seal=key,
        version=version,
        image_ids=ordered,
        trials=trials,
        measurements=len(timings),
        cold_ms=mean(t["load_ms"] for t in trials),
    )


def schedule(cards):
    """Precommitted order. Each native GPU version once, paired CPU passes in opposite orders."""
    cpu = [p for p in cards if p["device"] == "cpu"]
    return [(p, "forward") for p in cards] + [(p, "reverse") for p in reversed(cpu)]


def phase_paths(home, key):
    guard(
        isinstance(key, str) and len(key) == 64 and all(ch in "abcdef0123456789" for ch in key),
        "封存编号格式错误",
    )
    path = home / "m6/private/formal" / key
    guard(path.resolve() == path, "归档目录异常")
    return path


def finished(home, key):
    """Check the evaluation manifest before permitting a replay or a dashboard export."""
    base = phase_paths(home, key)
    index = read(safe_artifact(base, "complete.json"))
    guard(
        index["seal"] == key
        and index["signature"] == digest(index["files"])
        and set(index["files"]) == {"summary.json", "records.json"},
        "正式结果清单无效",
    )
    for name, h in index["files"].items():
        guard(sha(safe_artifact(base, name)) == h, "正式结果摘要变化")
    return base, index


def evaluate_locked(key, *, home=HOME, check_only=False):
    """Only a complete, fixed list can produce a formal report. No partial leaderboard."""
    with session(home):
        body, images, refs = locked_reference(home, "M0-s17", key)
        base = phase_paths(home, key)
        version = body["holdout"]["version"]
        plan = schedule(body["models"])
        if check_only:
            finished(home, key)
        else:
            for i, (p, direction) in enumerate(plan, 1):
                path = base / p["name"] / direction
                if not path.exists():
                    print("trial", i, "/", len(plan), p["name"], direction, flush=True)
                    run_trial(path, p, key, version, images, refs, direction, home)
                else:
                    order = sorted(images, reverse=direction == "reverse")
                    load_trial(path, p, key, version, order, direction)
                atomic_json(
                    home / "audit/m6/progress.json",
                    dict(
                        seal=key,
                        finished=i,
                        total=len(plan),
                        name=p["name"],
                        direction=direction,
                        when=now(),
                    ),
                )
        # Reload all inputs after the long run, then compute the entire ledger at once.
        new_body, new_images, new_refs = locked_reference(home, "M0-s17", key)
        guard(
            new_body == body and images == new_images and new_refs == refs, "评估期间封存材料变化"
        )
        records = [measured(p, base, key, version, refs) for p in body["models"]]
        summary = summarize(records)
        if not check_only:
            for name, data in (("records.json", records), ("summary.json", summary)):
                freeze_json(base / name, data)
                (base / name).chmod(0o400)
            index = {name: sha(base / name) for name in ("records.json", "summary.json")}
            freeze_json(
                base / "complete.json", dict(files=index, signature=digest(index), seal=key)
            )
            (base / "complete.json").chmod(0o400)
        _, verified = finished(home, key)
        guard(
            read(base / "records.json") == records and read(base / "summary.json") == summary,
            "原始预测重算与账本不一致",
        )
        print(
            "verified",
            len(records),
            "profiles",
            len(plan),
            "trials",
            sum(r["measurements"] for r in records),
            "measurements",
            verified["signature"],
            flush=True,
        )
        return summary


def replay_one(model_id, key, home):
    """Recalculate the original from its saved outputs and then run a fresh, separately timed inference."""
    base, index = finished(home, key)
    body, images, refs = locked_reference(home, model_id, key)
    version = body["holdout"]["version"]
    (profile,) = [p for p in body["models"] if p["name"] == model_id]
    (old,) = [p for p in read(base / "records.json") if p["name"] == model_id]
    guard(measured(profile, base, key, version, refs) == old, "正式结果与原预测不一致")
    rid = uuid.uuid4().hex
    dest = home / "m6/private/replays" / rid
    guard(dest.resolve() == dest and not dest.exists(), "重放目录有冲突")
    for way in POLICY[profile["device"] + "_passes"]:
        run_trial(dest / model_id / way, profile, key, version, images, refs, way, home)
    new = measured(profile, dest, key, version, refs)
    checks = compare(old, new)
    guard(finished(home, key)[1] == index, "历史回执发生变化")
    # All sealed inputs are rechecked, even if an operator changed a file during a request.
    locked_reference(home, model_id, key)

    def compact(r):
        m = r["metrics"]
        return dict(
            map50=m["map50"],
            text_accuracy=m["text"]["accuracy"],
            cer=m["text"]["cer"],
            field_f1=m["e2e"]["f1"],
            table_accuracy=m["table_accuracy"],
            nrv_accuracy=m["e2e"]["nrv_accuracy"],
            tp=m["e2e"]["tp"],
            fp=m["e2e"]["fp"],
            fn=m["e2e"]["fn"],
            **m["latency"]["elapsed_ms"],
        )

    a, b = compact(old), compact(new)
    receipt = dict(
        when=now(),
        scope="locked",
        seal=key,
        version=version,
        name=model_id,
        model=profile["model"],
        device=profile["device"],
        request=rid,
        images=len(images),
        fields=new["metrics"]["e2e"]["reference_fields"],
        image_ids_sha256=digest(old["image_ids"]),
        counts_sha256=digest(new["counts"]),
        historical=index["signature"],
        original=a,
        replayed=b,
        delta={k: b[k] - a[k] for k in a},
        checks=checks,
        files_preserved=True,
        passed=all(checks.values()),
        new_outputs=[t["output_file"] for t in new["trials"]],
        old_outputs=[t["output_file"] for t in old["trials"]],
    )
    freeze_json(dest / "replay.json", receipt)
    freeze_json(home / "audit/m6/replays" / (rid + ".json"), receipt)
    return receipt
