"""Secondary replay of every pair, in reverse evaluation order. Never rewrite primary metrics."""

from __future__ import annotations

import json
import math
import os
import subprocess
from statistics import mean

from nutri.experiment.rounds import ARMS, SEEDS, read
from nutri.studio.reference import now
from nutri.train.supervise import atomic_json
from scripts.assets import HOME
from scripts.m4_replay import replay


def order():
    # The original evaluation loop is R0-17..89 and then R1..3, seeds 17/43/89, A before B.
    first = [(0, "R0", s) for s in SEEDS]
    later = [(n, a, s) for n in (1, 2, 3) for s in SEEDS for a in ARMS]
    return list(reversed(first + later))


def confirm(card, result):
    if (
        any(
            card[k] != result[k]
            for k in ("model", "round", "strategy", "seed", "config", "dataset", "validation")
        )
        or any(card["metrics"][k] != result[k] for k in ("field_f1", "text_accuracy", "map50"))
        or card["source"]["commit"] != result["code"]
        or card["source"]["sha256"] != result["archive"]
        or card["metrics"]["p95_ms"] != result["original_latency"]["p95_ms"]
        or not 0 < result["replay_latency"]["p95_ms"] < math.inf
        or result["scope"] != "validation"
        or result["training_run"]
        or result["training_set_present"]
        or result["locked_test_present"]
        or result["images"] != 30
        or result["fields"] != 150
        or result["device"] != "gpu:0"
        or not result["checks"]
        or not all(result["checks"].values())
    ):
        raise ValueError("重放结果与登记的历史模型不符")


def device_state():
    """Record a point observation. It cannot establish that the device was idle for the whole trial."""
    p = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        timeout=15,
        text=True,
        capture_output=True,
        check=True,
    )
    free, load = p.stdout.splitlines()[0].split(",")
    return dict(free_mib=int(free), gpu_percent=float(load), when=now())


def repeat(home=HOME):
    area = home / "audit/m4"
    stage = read(area / "milestone.json")
    if not stage["completed"] or stage["models"] != 21 or stage["scope"] != "validation":
        raise ValueError("需要完整三轮对照才能执行统一重放")
    cards = {(c["round"], c["strategy"], c["seed"]): c for c in read(area / "model-cards.json")}
    if set(cards) != set(order()) or len({c["model"] for c in cards.values()}) != 21:
        raise ValueError("缺少完整的历史模型")
    rows = []
    start = now()
    for n, a, s in order():
        print("replay", len(rows) + 1, "/ 21", f"R{n}", a, s, flush=True)
        before = device_state()
        r = replay(n, a, s, home)
        confirm(cards[n, a, s], r)
        rows.append(dict(**r, before=before, after=device_state()))
    summary = {}
    for n in range(4):
        for a in ARMS if n else ("R0",):
            chosen = [row for row in rows if row["round"] == n and row["strategy"] == a]
            summary[f"R{n}-{a}" if n else "R0"] = dict(
                original_mean_p95_ms=mean(r["original_latency"]["p95_ms"] for r in chosen),
                replay_mean_p95_ms=mean(r["replay_latency"]["p95_ms"] for r in chosen),
                mean_field_f1=mean(r["field_f1"] for r in chosen),
            )
    report = dict(
        scope="validation",
        validation=stage["validation"],
        started=start,
        finished=now(),
        order="reverse_of_primary_evaluation",
        models=len(rows),
        unique_images=30,
        image_evaluations=30 * len(rows),
        field_evaluations=150 * len(rows),
        original_measurements_preserved=True,
        secondary_measurements_only=True,
        grouped=summary,
        records=rows,
    )
    atomic_json(area / "replayed.json", report)
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    print(json.dumps(repeat(), ensure_ascii=False))
