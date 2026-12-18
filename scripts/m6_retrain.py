"""Reconstruct one historical R0 in a private root. No path here reads the test reference."""

from __future__ import annotations

import fcntl
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from nutri.data.intake import store_bytes
from nutri.data.snapshot import verify_snapshot
from nutri.experiment.rounds import freeze_json, read
from nutri.experiment.train import check_program, segment_end, verify_code
from nutri.service.evolve import isolated_project, validation_only
from nutri.studio.client import digest
from nutri.studio.reference import now
from nutri.train.pair import check_dataset, gpu_window, read_card, run_component
from scripts.assets import HOME, INDEX, OCR_DIR, ROOT, sha, validate
from scripts.m4_replay import field_digest, target
from scripts.verify_m3 import curve_check


def require(ok, message):
    if not ok:
        raise ValueError(message)


def identity_for(card):
    names = {"mode", "seed", "source", "dataset", "dictionary", "initial", "recipe", "split"}
    identity = {k: card[k] for k in sorted(names)}
    require(
        card["mode"] == "baseline"
        and card["seed"] == 17
        and digest(identity) == card["binding"]
        and card["recipe"].get("mode") == "baseline"
        and card["recipe"].get("seed") == 17,
        "R0 种子 17 的训练三元组或绑定改变",
    )
    return identity


def check_work(work):
    if work.is_symlink() or any(
        (work / name).exists() or (work / name).is_symlink()
        for name in (
            "data/validation",
            "data/test",
            "evaluation",
            "m2/private/frozen",
            "m3/private",
            "m4/private",
        )
    ):
        raise ValueError("复训目录中混入非训练材料")


def verify_inputs(home, card):
    """Validate the archived recipe, both official initializations and the exact historical tree."""
    identity = identity_for(card)
    source = verify_code(card["source"], home)
    check_program(source, ROOT)
    cfg = yaml.safe_load((source / "configs/experiment.yaml").read_text())
    require(
        dict(cfg, seed=17, mode="baseline") == card["recipe"]
        and read(home / "audit/m3/frozen-recipe.json")["config"] == cfg,
        "原训练配置不一致",
    )
    require(
        [w["sha256"] for w in INDEX["models"][:2]] == card["initial"]
        and all(validate(home / w["path"], w) for w in INDEX["models"][:2]),
        "官方初始权重不一致",
    )
    dictionary = home / "vendor" / OCR_DIR / "ppocr/utils/dict/ppocrv5_dict.txt"
    require(
        card["dictionary"] == sha(dictionary)
        and all(sha(ROOT / "locks" / k) == v for k, v in card["source"]["locks"].items()),
        "字典或依赖锁变动",
    )
    folder = home / "runs/m3" / card["binding"]
    require(read(folder / "spec.json") == identity, "原始训练任务描述不匹配")
    approved = read(ROOT / "evidence/m4/model-cards.json")
    registered = [r for r in approved if r["seed"] == 17 and r["round"] == 0]
    require(
        len(registered) == 1
        and registered[0]["model"] == card["id"]
        and registered[0]["dataset"] == card["dataset"],
        "与 M4 已验收历史不符",
    )
    return identity, dictionary


def repeat(home, work, card, identity, dictionary):
    """Only the 30-image snapshot and public starting assets exist before training finishes."""
    check_work(work)
    isolated_project(work, home, card["source"])
    code = verify_code(card["source"], work)
    version = card["dataset"]
    initial = home / "data/versions" / version
    data = verify_snapshot(initial)
    check_dataset(data, "baseline")
    dst = work / "data/versions" / version
    for key in [*data["files"], "manifest.json"]:
        require(
            not (initial / key).is_symlink() and (initial / key).resolve().is_relative_to(initial),
            "数据副本引用越界",
        )
        store_bytes(dst / key, (initial / key).read_bytes())
    require(
        verify_snapshot(dst) == data and list((work / "data/versions").iterdir()) == [dst],
        "独立目录只能有原始训练版本",
    )
    binding = card["binding"]
    root = work / "runs/m3" / binding
    freeze_json(root / "spec.json", identity)
    settings = dict(card["recipe"], binding=binding)
    weights = {}
    with gpu_window(binding, work, foreground=True) as lease:
        for kind in ("det", "rec"):
            check_work(work)
            require(verify_snapshot(dst) == data, "训练版本变化")
            w = run_component(
                kind, root, data, settings, lease, code, work, segment_planner=segment_end
            )
            curve_check(read(root / kind / "curve.json"), card["recipe"][kind]["baseline_steps"])
            weights[kind] = w
            print(kind, "done", w["sha256"], flush=True)
    body = dict(**identity, weights=weights, binding=binding)
    mid = digest(body)
    require(mid != card["id"], "副本标识不能覆盖原模型")
    reg = work / "registry/models" / mid
    store_bytes(reg / "dict.txt", dictionary.read_bytes())
    freeze_json(reg / "card.json", dict(body, id=mid))
    read_card(mid, work)
    check_work(work)
    freeze_json(
        work / "trained.json",
        dict(
            model=mid,
            binding=binding,
            training_ids=digest(data["ids"]),
            version=version,
            images=len(data["ids"]),
            validation_present=False,
            locked_present=False,
            finished=now(),
        ),
    )


def verify_params(home, work, card, replica):
    results = {}
    for name in ("det", "rec"):
        w = card["weights"][name]
        c = replica["weights"][name]
        with tempfile.TemporaryDirectory(dir=work) as t:
            output = Path(t) / "diff.json"
            subprocess.run(
                [
                    home / "env" / name / "bin/python",
                    ROOT / "scripts/m6_tensors.py",
                    name,
                    home / w["path"],
                    work / c["path"],
                    output,
                ],
                check=True,
                timeout=180,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void"),
            )
            params = read(output)
        curve = work / "runs/m3" / card["binding"] / name / "curve.json"
        curve_check(read(curve), card["recipe"][name]["baseline_steps"])
        require(
            sha(curve) == c["trace_sha256"]
            and c["profile"]["device"] == "gpu:0"
            and c["profile"]["steps"] == w["profile"]["steps"]
            and c["profile"]["changed_parameters"] > 0,
            "复训更新证据无效",
        )
        results[name] = dict(
            file_equal=w["sha256"] == c["sha256"],
            original_file=w["sha256"],
            repeated_file=c["sha256"],
            parameters=params,
            steps=c["profile"]["steps"],
            changed_parameters=c["profile"]["changed_parameters"],
            curve=sha(curve),
            resume_step=c["profile"]["resume_step"],
        )
    return results


def validate_repeat(home, work, card, replica, original, record):
    """Copy validation only after trained.json and the card exist. Execute the archived evaluator."""
    validation_only(work, home, card["split"])
    base = work / "runs/m3" / card["binding"] / "validation"
    code = verify_code(card["source"], work)
    if not (base / "metrics.json").exists():
        env = dict(
            os.environ,
            NUTRI_HOME=str(work),
            PYTHONPATH=str(code),
            PYTHONNOUSERSITE="1",
            YOLO_CONFIG_DIR=str(work / "cache/yolo"),
            CUDA_VISIBLE_DEVICES="",
            NVIDIA_VISIBLE_DEVICES="void",
        )
        # Engine acquires the same OS-level GPU lock via the private home's link.
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from nutri.experiment.evaluate import evaluate; evaluate(sys.argv[1])",
                replica["id"],
            ],
            cwd=code,
            env=env,
            check=True,
            timeout=540,
        )
    m = read(base / "metrics.json")
    require(
        m["model"] == replica["id"]
        and m["dataset"] == card["dataset"]
        and m["scope"] == "validation"
        and m["version"] == record["version"]
        and m["images"] == 30
        and m["device"] == "gpu:0"
        and m["code"] == record["code"]
        and sha(base / "predictions.json") == m["outputs_sha256"]
        and sha(original / "predictions.json") == record["outputs_sha256"],
        "复训验证记录异常",
    )
    a = read(original / "predictions.json")
    b = read(base / "predictions.json")
    require(
        set(a) == set(b)
        and len(a) == 30
        and all(row["model"] == replica["id"] for row in b.values()),
        "复训副本与验证商品不匹配",
    )

    def outputs(values):
        return {
            u: {k: r[k] for k in ("fields", "regions", "raw", "reference_ocr")}
            for u, r in values.items()
        }

    def metrics(row):
        return {
            k: row[k]
            for k in (
                "map50",
                "ap50",
                "text",
                "e2e",
                "manual_ocr",
                "manual_text",
                "tables_exact",
                "table_accuracy",
                "errors",
                "serious_basis_or_unit",
            )
        }

    return dict(
        scope="validation",
        version=m["version"],
        images=30,
        fields=150,
        original=metrics(record),
        repeat=metrics(m),
        scores_equal=metrics(record) == metrics(m),
        field_content_equal=field_digest(a) == field_digest(b),
        original_fields=field_digest(a),
        repeat_fields=field_digest(b),
        non_timing_outputs_equal=outputs(a) == outputs(b),
        original_prediction_digest=digest(outputs(a)),
        repeat_prediction_digest=digest(outputs(b)),
        original_prediction_file=record["outputs_sha256"],
        repeat_prediction_file=m["outputs_sha256"],
        original_latency=record["latency"]["elapsed_ms"],
        repeat_latency=m["latency"]["elapsed_ms"],
    )


def run(home=HOME):
    card, record, original = target(0, "R0", 17, home)
    identity, dictionary = verify_inputs(home, card)
    work = home / "m6/private/retraining" / card["binding"]
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (work / "owner.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (work / "trained.json").exists():
            repeat(home, work, card, identity, dictionary)
        trained = read(work / "trained.json")
        copy = read_card(trained["model"], work)
        require(
            copy["id"] != card["id"]
            and identity_for(copy) == identity
            and not (home / "registry/models" / copy["id"]).exists()
            and not (work / "evaluation").exists()
            and not (work / "data/test").exists()
            and trained["images"] == 30
            and not trained["locked_present"]
            and not trained["validation_present"]
            and verify_snapshot(work / "data/versions" / card["dataset"])
            == verify_snapshot(home / "data/versions" / card["dataset"]),
            "复训绑定或隔离失败",
        )
        params = verify_params(home, work, card, copy)
        result = validate_repeat(home, work, card, copy, original, record)
        lease = read(work / "audit/m4-training-window.json")
        require(
            lease["state"] == "closed"
            and lease["binding"] == card["binding"]
            and lease["window"]["mode"] == "foreground",
            "复训设备回执不符",
        )
        source_files = (
            "scripts/m6_supervisor.py",
            "scripts/m6_retrain.py",
            "scripts/m6_tensors.py",
            "nutri/train/common.py",
            "nutri/train/window.py",
            "nutri/train/pair.py",
        )
        out = dict(
            schema=1,
            stage="M6",
            name="M0-s17",
            original=card["id"],
            replica=copy["id"],
            dataset=card["dataset"],
            config=digest(card["recipe"]),
            source=card["source"],
            binding=card["binding"],
            seed=card["seed"],
            initial=card["initial"],
            dictionary=card["dictionary"],
            controller={p: sha(ROOT / p) for p in source_files},
            supervisor="foreground_owner_check_only",
            steps_completed_at=trained["finished"],
            training_images=trained["images"],
            locked_data_present=False,
            included_as_test_model=False,
            validation_after_training=True,
            components=params,
            validation=result,
            all_parameters_equal=all(v["parameters"]["equal"] for v in params.values()),
        )
        freeze_json(home / "audit/m6/reproduction.json", out)
        print(
            "Reproduction",
            out["name"],
            out["replica"],
            "params",
            out["all_parameters_equal"],
            "fields",
            result["field_content_equal"],
            "metrics",
            result["scores_equal"],
            flush=True,
        )
        return out


if __name__ == "__main__":
    os.umask(0o077)
    run()
