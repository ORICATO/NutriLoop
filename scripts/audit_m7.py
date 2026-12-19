"""Read-only evidence checks for the local rehearsal and final release.

This tool never opens an evaluation vault, a queue, or a training folder. It
compares separately captured receipts with the frozen public M6 reference.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from scripts.bundle_contract import PIN, check_zip, require, sha

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "evidence/m6"
INITIAL = ROOT / "evidence/m7/rehearsal.json"
CHECKS = {
    "scores_equal",
    "errors_equal",
    "field_equal",
    "counts_equal",
    "output_equal",
    "all_passes_equal",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_history(key, rows, ref):
    # Actual inference and timing are distinct. Timings can differ, but neither
    # the identities nor the counts/outputs may change during a claimed exact rerun.
    original = load(REFERENCE / "replay.json")
    previous = {"gpu": original, "cpu": load(REFERENCE / "checks/cpu-replay.json")}
    expected = {"gpu": ("M0-s17", ["forward"]), "cpu": ("M-CPU-w16", ["forward", "reverse"])}
    require(set(rows) == set(expected), "必须分别提供 GPU 和 CPU 重放记录")
    for device, (name, order) in expected.items():
        row = rows[device]
        prof = ref["summary"]["profiles"][name]
        require(
            row["release"] == key
            and row["seal"] == ref["summary"]["seal"] == PIN
            and row["device"] == prof["device"] == device
            and row["scope"] == "locked"
            and row["model"] == prof["model"]
            and row["name"] == name
            and row["package_weights"] == prof["weights"]
            and row["independent_model_home"]
            and row["historical"] == ref["formal_signature"]
            and row["scoring_code"] == ref["evaluation_source"]["commit"]
            and row["version"] == ref["summary"]["version"]
            and row["image_ids_sha256"] == original["image_ids_sha256"]
            and row["images"] == 40
            and row["fields"] == 200
            and row["pass_order"] == order
            and row["old_outputs"] == previous[device]["old_outputs"]
            and previous[device]["name"] == name
            and previous[device]["seal"] == PIN
            and (device != "gpu" or row["counts_sha256"] == original["counts_sha256"])
            and len(row["old_outputs"]) == len(row["new_outputs"]) == len(order)
            and row["reference_source"] == "external_M6_readonly"
            and not row["test_files_in_bundle"]
            and row["files_preserved"]
            and row["passed"]
            and set(row["checks"]) == CHECKS
            and all(v is True for v in row["checks"].values()),
            "重放身份、顺序或逐项结果不符 " + name,
        )
        names = {
            "cer",
            "field_f1",
            "fn",
            "fp",
            "map50",
            "nrv_accuracy",
            "p50_ms",
            "p95_ms",
            "table_accuracy",
            "text_accuracy",
            "tp",
        }
        require(
            set(row["original"]) == set(row["replayed"]) == set(row["delta"]) == names,
            "重放指标缺件",
        )
        for metric in names:
            a, b = row["original"][metric], row["replayed"][metric]
            require(
                a == prof[metric]
                and row["delta"][metric] == b - a
                and (metric in {"p50_ms", "p95_ms"} and b > 0 or b == a),
                "指标或差值不符 " + metric,
            )


def check_training(t):
    ref = load(REFERENCE / "reproduction.json")
    require(
        t["scope"] == "training_only"
        and t["device"] == "gpu:0"
        and t["training_images"] == 30
        and t["locked_images"] == t["validation_images"] == 0
        and t["all_files_equal"]
        and t["all_parameters_equal"]
        and t["replica"] != t["original"]
        and set(t["components"]) == {"det", "rec"}
        and all(
            t[k] == ref[k]
            for k in (
                "original",
                "seed",
                "initial",
                "config",
                "dictionary",
                "source",
                "binding",
                "name",
                "dataset",
            )
        ),
        "独立复训范围或三元组不符",
    )
    for k in ("det", "rec"):
        p = t["components"][k]
        prior = ref["components"][k]
        a = p["parameters"]
        require(
            p["steps"] == prior["steps"]
            and p["changed_parameters"] > 0
            and p["file_equal"]
            and p["original_file"] == p["repeated_file"] == prior["original_file"]
            and a["equal"]
            and a["original"] == a["repeat"] == prior["parameters"]["original"]
            and a["values"] == prior["parameters"]["values"]
            and a["tensors"] == prior["parameters"]["tensors"]
            and a["changed_tensors"] == a["different_values"] == 0,
            "复训差异 " + k,
        )


def check_service(x, key):
    a = x["manual_review"]
    g, d = x["workflow"], x["dry_run"]
    q = g["task"]
    require(
        a == load(ROOT / "evidence/m7/human-review.json")
        and a["verified_public_api"]
        and a["status"] == "reviewed"
        and a["actor"] == "AI"
        and a["reviewer"] == "01"
        and a["image"] == "A1866"
        and a["initial_regions"] == 21
        and a["reviewed_regions"] == 20
        and a["reviewed_row_count"] == 6
        and not a["training_eligible"]
        and q["input"] == a["sample"]
        and q["original"] == a["request"]
        and all(
            q[k] == a[k]
            for k in (
                "task",
                "project",
                "reviewer",
                "model",
                "deployment",
                "result_sha",
                "revision",
                "prediction",
            )
        )
        and q["reports"] == 1
        and not q["eligible"]
        and q["disposition"] == "demo_excluded"
        and q["decision"] == a["status"]
        and not q["job"]
        and not q["dataset"]
        and a["stats"] == g["previous_stats"] == g["stats"]
        and a["stats"]["events"] == 1
        and a["stats"]["ingested"] == 0
        and g["idempotent_retry"]
        and g["original_preserved"]
        and g["preserved_snapshots"],
        "独立项目核准、去重或隔离记录不符",
    )
    require(
        d["release"] == g["release"] == key
        and d["empty_queue_at_install"]
        and d["blocked_int8"] == 422
        and d["stale_write"] == d["replay_without_authorized_vault"] == 409
        and d["matched_archived_snapshots"]
        and d["preserved_snapshots"]
        and d["steps"] == ["w16", "fp32", "w16"]
        and g["steps"] == ["native", "w16", "native"]
        and g["before"] != g["after"]
        and g["requests"][0]["model"] == g["requests"][2]["model"] == q["model"]
        and g["requests"][0]["field_digest"] == g["requests"][2]["field_digest"]
        and g["requests"][0]["region_digest"] == g["requests"][2]["region_digest"]
        and all(r["regions"] == 17 and r["fields"] == 5 for r in d["requests"])
        and len(d["requests"]) == 2
        and [r["mode"] for r in g["requests"]] == g["steps"]
        and [r["mode"] for r in d["requests"]] == d["steps"][:2],
        "部署和回滚、未授权重放或快照证据不完整",
    )


def check_install(x, key, pack):
    hosts = x["archive_isolation"]
    require(hosts["release"] == key and hosts["seal"] == PIN, "安装记录与交付版本不符")
    for dev, port, names in (
        ("cpu", 8851, {"web", "ls"}),
        ("gpu", 8841, {"web", "ls", "det", "rec"}),
    ):
        h = hosts["hosts"][dev]
        p = h["profile"]
        require(
            p["package"] == key
            and p["commit"] == pack["source"]
            and p["physical_files"] == pack["physical_files"]
            and p["logical_files"] == pack["logical_files"]
            and p["profiles"] == 25
            and p["measurements"] == 1160
            and p["paired"] == 9
            and not p["locked_material"]
            and h["port"] == port
            and h["no_user_site"]
            and h["no_install_network_runtime"]
            and h["private_home"]
            and h["package_source"]
            and h["model_cache_isolated"]
            and not h["test_subtree_included"]
            and h["reference_enabled"] == (dev == "gpu")
            and set(h["independent_envs"]) == names
            and all(
                v["packages"] > 0
                and v["files"] > 0
                and v["developer_shared_files"] == 0
                and v["version_lock"] == sha(ROOT / "locks" / (k + ".txt"))
                for k, v in h["independent_envs"].items()
            ),
            "未通过独立安装核查 " + dev,
        )
    for mode, count in (("cpu-standalone", 7), ("cpu-ref", 4), ("gpu-ref", 9)):
        b = x["browsers"][mode]
        require(
            b["phase"] == mode
            and b["release"] == key
            and len(b["pages"]) == count
            and set(b["pages"]) == set(b["screens"])
            and not b["script_errors"]
            and b["review_chain_checked"] == (mode == "gpu-ref")
            and all(m["width"] + 1 >= m["doc"] for m in b["pages"].values()),
            "浏览器核对失败 " + mode,
        )


def check_release(x, pack):
    a, b, s, w = x["build"], x["prebuild"], x["software"], x["windows"]
    guide = x["guide"]
    require(
        a["version"] == pack["release"] == w["release"]
        and a["sha256"] == pack["sha256"]
        and a["bytes"] == pack["bytes"]
        and a["commit"] == pack["source"] == b["commit"] == s["code_commit"]
        and a["files"] == b["files"] == pack["logical_files"]
        and a["physical_files"] == pack["physical_files"]
        and all(
            i["required_files_present"]
            and i["hashes_verified"]
            and not i["secrets_found"]
            and not i["private_uploads_included"]
            and not i["files_without_distribution_clearance"]
            and i["seal"] == PIN
            for i in (a, b)
        )
        and s["failed"] == s["skipped"] == 0
        and s["tests_passed"] == sum(s["modules"].values()) > 500
        and s["all_previous_cases_retained"]
        and s["previous_cases"] == 500
        and not guide["errors"]
        and not guide["remote"]
        and len(guide["screens"]) == 14
        and guide["html"] == sha(ROOT / "docs/M7-闭环演示地图.html")
        and set(w["passed"])
        == {
            "verify",
            "start-cpu",
            "stop-cpu",
            "replay-cpu",
            "start-default",
            "stop-default",
            "replay-default",
            "retrain-default",
            "restart-default",
        }
        and all(v is True for v in w["passed"].values()),
        "最终 ZIP、命令、导图或整套软件测试记录不一致",
    )


def audit(x, archive=None):
    mode = x["scope"]
    key = x["release"]
    packages = {row["release"]: row for row in x["packages"]}
    require(
        x["stage"] == "M7"
        and mode in {"local_rehearsal", "local_release"}
        and len(packages) == len(x["packages"]) == (2 if mode == "local_rehearsal" else 1)
        and key in packages
        and set(packages) == {key, x["retraining"]["release"]}
        and all(
            re.fullmatch("[a-f0-9]{64}", tag) and re.fullmatch("[a-f0-9]{64}", pkg["sha256"])
            for tag, pkg in packages.items()
        )
        and x["instructor_computer"] == "undecided"
        and not x["external_transfer"]
        and not x["locked_reference_copied"]
        and not x["operator_store_copied"],
        "演练版本、交付版本或使用范围不符",
    )
    pack = packages[key]
    check_install(x, key, pack)
    check_service(x, key)
    check_training(x["retraining"])
    check_history(key, x["replays"], load(REFERENCE / "ledger.json"))
    if mode == "local_release":
        check_release(x, pack)
    if archive is not None:
        require(
            mode == "local_release"
            and archive.is_file()
            and archive.stat().st_size == pack["bytes"]
            and sha(archive) == pack["sha256"],
            "交付压缩包与验收记录不匹配",
        )
        delivery = check_zip(archive)
        require(
            delivery["version"] == key and delivery["body"]["commit"] == pack["source"],
            "压缩包内部身份不符",
        )
    return dict(
        scope=mode,
        release=key,
        distinct_builds=len(packages),
        test_images=40,
        training_images=30,
        tasks=1,
        new_training_from_demo=0,
        target_verified=False,
        zip_checked=archive is not None,
        replay_matches=True,
        training_matches=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("receipt", nargs="?", type=Path, default=INITIAL)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    result = audit(load(args.receipt), args.archive)
    print("交付记录核对通过", json.dumps(result, ensure_ascii=False))
    print("仅核验已保存的结果。未启动训练或评估，也未在其他答辩设备复测。")
