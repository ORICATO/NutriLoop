"""Local M3 acceptance. Outstanding human actions are surfaced explicitly, never filled by tests."""

from __future__ import annotations

import argparse
import json
import math
import os
from statistics import mean

from nutri.data.freeze import part
from nutri.studio.cold import active_split, assigned, stage_dir
from nutri.studio.reference import now
from nutri.studio.timing import summarize_trials
from nutri.train.common import stable
from nutri.train.pair import confirmed_receipt, read_card, training_data
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, sha
from scripts.cold_stage import load_reviewed
from scripts.workbench import configuration


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def gate(study, reviewed):
    missing = []
    if not study:
        missing.append("paired_timing")
    else:
        require(
            study.get("source") == "human_crossover"
            and study.get("paired_images") == 12
            and study.get("reviewer") == "01",
            "计时来源或独立复核人不符",
        )
        for key in ("manual", "assisted"):
            require(
                study[key]["images"] == 12 and study[key]["operators"] == {"02": 6, "03": 6},
                "交叉计时不完整",
            )
    if not reviewed:
        missing.append("feedback_review")
    return missing


def curve_check(history, n):
    require(
        n >= 50 and len(history) == n and [r["step"] for r in history] == list(range(1, n + 1)),
        "更新序号有缺失或重复",
    )
    require(
        all(
            math.isfinite(r[k]) and r[k] >= 0
            for r in history
            for k in ["loss", "ms", "lr", "save_s"]
        )
        and all(r["ms"] > 0 and r["lr"] > 0 for r in history),
        "曲线数据有误",
    )
    return mean(r["ms"] for r in history[-50:])


def timing_check(home):
    # Keep the offline handoff runtime out of isolated training workers.
    from nutri.handoff.crypto import read_return
    from nutri.handoff.study import validate_response

    path = home / "audit/m3/timing-results.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    folder = stage_dir(home, "timing") / "study"
    verified = load_reviewed(home, "timing")
    from dataclasses import asdict

    refs = {r.sample.image_id: [asdict(t) for t in r.regions] for r in verified}
    ordered = {uid: refs[uid] for uid in assigned(home, "timing")}
    trials = []
    for actor in ("02", "03"):
        info = json.loads((folder / (actor + ".json")).read_text())
        require(
            info["model"] == record["model"] and info["split"] == active_split(home),
            "计时模型版本错误",
        )
        raw = (folder / "received" / (actor + ".nlreturn")).read_bytes()
        trials += validate_response(
            info, read_return((folder / (actor + ".key")).read_text().strip(), raw)
        )
    stats = summarize_trials(trials, ordered)
    from nutri.studio.comparison import from_batch

    model_batch = json.loads((folder.parent / "predictions.json").read_text())
    require(
        record["model"] == model_batch["model"]
        and json.loads((home / "audit/m3/timing-comparison.json").read_text())
        == from_batch(trials, ordered, model_batch),
        "计时图与预标注结果有变化",
    )
    require(
        stats.pop("rows") == json.loads((folder / "per-image.json").read_text())
        and sha(folder / "per-image.json") == record["measurements_sha256"]
        and all(record[k] == v for k, v in stats.items()),
        "计时统计与真实回传不符",
    )
    return record


def restored_at_50(prof):
    events = prof.get("resume_events")
    if events is None:
        # Previously verified single-restart cards remain immutable.
        return prof.get("resume_step") == 50 and prof.get("restore_s", 0) > 0
    steps = [x["step"] for x in events]
    return bool(
        steps
        and steps == sorted(steps)
        and steps[0] == 50
        and steps[-1] == prof["resume_step"] <= prof["steps"]
        and all(x["binding"] == prof["binding"] and x["restore_s"] > 0 for x in events)
    )


def progress(home=HOME):
    folder = home / "audit/m3"

    def get(name):
        return json.loads((folder / (name + ".json")).read_text())

    split = active_split(home)
    warm = training_data(home, "warm")
    full = training_data(home, "baseline")
    require(
        full["parent"] == warm["version"] and set(warm["ids"]) < set(full["ids"]),
        "起步版本和累计版本不一致",
    )
    blocked = {
        r["image_id"]
        for role in ("validation", "test", "pool", "timing", "demo")
        for r in part(home / "m2/private/frozen", role)
    }
    require(not blocked.intersection(full["ids"]), "训练图与其他分区重叠")
    for stage, n in (("start", 10), ("prefill", 20), ("timing", 12)):
        info = get(stage)
        require(
            info["approved"] == n
            and info["independent_review"] is True
            and info["split"] == split
            and sha(stage_dir(home, stage) / "reviewed.json") == info["reviewed_sha256"],
            "独立复核文件不完整",
        )
    require(
        len(load_reviewed(home, "timing")) == 12 and "dataset" not in get("timing"),
        "计时参考意外变为训练数据",
    )
    prediction = get("initial-predictions")
    warm_card = get("warm-models")["models"]["17"]
    require(
        prediction["model"] == warm_card and prediction["source"] == "model_only", "预测版本不正确"
    )
    for stage, n in (("prefill", 20), ("timing", 12)):
        require(
            prediction[stage]["images"] == n
            and sha(stage_dir(home, stage) / "predictions.json") == prediction[stage]["sha256"],
            "原始预测快照发生变化",
        )
    protocol = get("protocol")
    require(
        protocol["real_inference"]
        and protocol["version"] == warm_card
        and protocol["requests"]["predict"] > 0
        and protocol["coordinate_error_px"] <= 1
        and protocol["matched_regions"] > 0
        and protocol["approved_export_counts"]["prefill"] == 20,
        "真实预测协议没有覆盖本次起步版本",
    )
    recipes = get("frozen-recipe")
    require(
        recipes["recipe_sha256"] == stable(recipes["config"])
        and recipes["trial_model"] == warm_card,
        "配方冻结缺失",
    )
    best, rows = configuration(home)
    from nutri.experiment.diagnostics import breakdown

    metrics = get("warm-validation")["models"] + rows
    atomic_json(folder / "validation-diagnostics.json", [breakdown(home, r) for r in metrics])
    receipts = []
    capacity = []
    disk = 0
    for mode, snapshot, seeds in (("warm", warm, [17]), ("baseline", full, [17, 43, 89])):
        receipt = confirmed_receipt(get(mode + "-models"), snapshot["version"], mode, seeds, home)
        for seed, model_id in receipt["models"].items():
            card = read_card(model_id, home)
            require(card["split"] == split and card["mode"] == mode, "模型分区错误")
            receipts.append(
                dict(
                    model_id=model_id,
                    mode=mode,
                    dataset=card["dataset"],
                    seed=card["seed"],
                    source=card["source"],
                    initial_sha256=card["initial"],
                    dictionary_sha256=card["dictionary"],
                    recipe=card["recipe"],
                    binding=card["binding"],
                    weights={
                        k: dict(
                            sha256=v["sha256"], bytes=v["bytes"], trace_sha256=v["trace_sha256"]
                        )
                        for k, v in card["weights"].items()
                    },
                )
            )
            run = home / "runs/m3" / card["binding"]
            disk += sum(p.stat().st_size for p in run.rglob("*") if p.is_file())
            for kind, weight in card["weights"].items():
                prof = weight["profile"]
                curve = run / kind / "curve.json"
                ms = curve_check(
                    json.loads(curve.read_text()), card["recipe"][kind][mode + "_steps"]
                )
                require(
                    sha(curve) == weight["trace_sha256"]
                    and abs(ms - prof["mean_step_ms_last50"]) < 0.00001
                    and prof["device"] == "gpu:0"
                    and prof["changed_parameters"] > 0
                    and prof["peak_allocated_bytes"] > 0,
                    "权重或更新记录缺失",
                )
                if mode == "warm":
                    require(restored_at_50(prof), "没有完成真实恢复")
                require(prof["seed"] == int(seed), "训练曲线与模型种子不一致")
                capacity.append(dict(mode=mode, component=kind, **prof))
    issued = get("timing-issued")
    browser = get("packaged-study-check")
    require(
        issued["model"] == warm_card
        and len(issued["packets"]) == 2
        and issued["pairs"] == 12
        and not issued["independent_reference_included"]
        and {p["actor"] for p in issued["packets"]} == {"02", "03"}
        and all(
            c["blank"] == 6 and c["shown"] == 6 and c["decoded"] == 12 for c in browser["checks"]
        )
        and len(browser["checks"]) == 2
        and browser["formal_trials_started"] == 0,
        "计时包未通过交叉检查",
    )
    study = timing_check(home)
    # Always reconcile the current ticket and annotation. A cached approval can be stale.
    from scripts.m3_protocol import feedback_check

    feedback = feedback_check(home)
    require(
        feedback["source"] == "demo"
        and feedback["training_eligible"] is False
        and feedback["platform_task_verified"]
        and feedback["model"] == best["model"]
        and feedback["identical_retry_deduplicated"]
        and feedback["source_prediction_preserved"],
        "真实演示任务链不完整",
    )
    needs = gate(study, feedback["human_approved"] and feedback["final_status"] == "reviewed")
    record = dict(
        stage="M3",
        when=now(),
        state="awaiting_human" if needs else "verified",
        completed=not needs,
        pending=needs,
        split=split,
        training_holdout_overlap=0,
        training=dict(start=warm["stats"], baseline=full["stats"], version=full["version"]),
        prefill_regions=prediction["prefill"]["proposed_regions"],
        timing_reference=12,
        paired_trials=24 if study else None,
        feedback=dict(
            source="demo",
            task=feedback["task_id"],
            status=feedback["final_status"],
            training_eligible=False,
        ),
        validation=dict(
            images=30,
            scope="validation",
            chosen_seed=best["seed"],
            chosen_model=best["model"],
            mean_field_f1=mean(r["e2e"]["f1"] for r in rows),
            model_count=len(rows),
        ),
        next="M3" if needs else "M4",
    )
    atomic_json(folder / "model-cards.json", receipts)
    usage = dict(
        runs=capacity,
        verified_run_files_bytes=disk,
        training_tasks=8,
        timed_active_minutes=(
            sum(study[k]["mean_active_s"] * 12 for k in ("manual", "assisted")) / 60
            if study
            else None
        ),
    )
    atomic_json(folder / "capacity.json", usage)
    atomic_json(home / "audit/capacity.json", usage)
    atomic_json(folder / "milestone.json", record)
    return record


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    status = progress()
    print(json.dumps(status, ensure_ascii=False, indent=2))
    if args.require_complete and not status["completed"]:
        raise SystemExit("等待未完成的真实操作")
