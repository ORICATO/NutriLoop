"""Portable M8 receipt checks. Uses only Python's standard library.

Recompute reported rates, count identities, paired differences, time summaries
and provenance. No server, training or evaluation archive is needed or opened.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evidence/m8"
SEEDS = (17, 43, 89)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(key):
    check(bool(re.fullmatch(r"[a-z0-9-]+", key)), "不允许自定义读取路径")
    return json.loads((DATA / (key + ".json")).read_text(encoding="utf8"))


def check_hashes(root, hashes):
    base = root.resolve()
    check(hashes, "没有校验文件")
    for name, expected in hashes.items():
        check(
            name
            and not any(ch in name for ch in "\\:")
            and not any(k in ("", ".", "..") for k in name.split("/"))
            and re.fullmatch("[a-f0-9]{64}", expected),
            "核查清单包含无效路径或摘要",
        )
        path = base / name
        check(
            path.resolve() == path and path.is_file() and sha(path) == expected,
            "文件缺失或变化 " + name,
        )


def almost(a, b):
    return type(a) in (int, float) and math.isfinite(a) and abs(a - b) <= 1e-9


def percentile(samples, q):
    check(
        samples
        and all(type(x) in (int, float) and x > 0 and math.isfinite(x) for x in samples)
        and 0 <= q <= 1,
        "时延无效",
    )
    data = sorted(samples)
    index = (len(data) - 1) * q
    i = int(index)
    return data[i] + (data[math.ceil(index)] - data[i]) * (index - i)


def check_scores(row, n):
    total = 5 * n
    check(row["images"] == n and row["reference_fields"] == total, "验证分母错误")
    for key in (
        "tp",
        "fp",
        "fn",
        "amount_emitted",
        "nrv_emitted",
        "nrv_correct",
        "nrv_wrong",
    ):
        check(type(row[key]) is int and 0 <= row[key] <= total, "非法计数 " + key)
    tp, fp, fn = [row[k] for k in ("tp", "fp", "fn")]
    check(
        tp + fn == total
        and tp + fp == row["amount_emitted"]
        and row["nrv_correct"] + row["nrv_wrong"] == row["nrv_emitted"]
        and 0 <= row["tables_exact"] <= n
        and row["tables_exact"] * 5 <= min(tp, row["nrv_correct"]),
        "含量、参考值或整表累计错误",
    )
    check(
        almost(row["field_f1"], 2 * tp / (2 * tp + fp + fn))
        and almost(row["nrv_accuracy"], row["nrv_correct"] / total)
        and almost(row["coverage"], (tp + fp) / total),
        "F1、NRV 或覆盖率不能复算",
    )


def verify_changes(changes, old, new):
    for kind, metric in (("amount", "tp"), ("nrv", "nrv_correct")):
        d = changes[kind]
        check(
            sum(d.values()) == old["reference_fields"]
            and d["retained"] + d["regressed"] == old[metric]
            and d["retained"] + d["repaired"] == new[metric],
            "修复、退化与正确项不一致",
        )


def check_pilot(x, v):
    h = x["human"]
    p = x["protocol"]
    check(
        p["scope"] == "independent_pilot_only"
        and p["locked_set_accessed"] is False
        and p["inputs"] == ["P01", "P03", "P05", "P06"]
        and p["excludes_training"] is True
        and p["model"] == v["model"]
        and p["parser"] == v["parser"]
        and p["batch"] == h["batch"]
        and h["receipts"] == 24,
        "独立商品划分或实验版本不符",
    )
    check_hashes(ROOT, p["code"])
    check(p["validation_receipt"] == sha(DATA / "validation.json"), "基准摘要变化")
    for phase in ("baseline", "full"):
        check_scores(x["external"][phase], 4)
        for g in x["external"]["by_condition"].values():
            check_scores(g[phase], g[phase]["images"])
    verify_changes(
        x["external"]["changes"], x["external"]["baseline"], x["external"]["full"]
    )
    t = h["timing"]
    a = h["external"]
    check(
        a["fields"] == 20
        and sum(a["disagreements"].values()) == 20 - a["agreement_fields"]
        and t["paired_images"] == 4
        and len(t["paired_saved_s"]) == 4,
        "双人复标或者配对数错误",
    )
    check(0 < t["no_hints"] < 4, "无建议图需保留")
    for mode in ("manual", "assisted"):
        d = t[mode]
        parts = [t[k][mode] for k in ("hints_subset", "no_hints_subset")]
        check(
            t["trial_operator_counts"][mode] == {"02": 2, "03": 2}
            and d["images"] == 4
            and parts[1]["images"] == t["no_hints"]
            and all(
                sum(p[k] for p in parts) == d[k]
                for k in (
                    "reference",
                    "numbers",
                    "number_hits",
                    "text_hits",
                    "rows",
                    "linked",
                    "missed",
                    "extra",
                )
            )
            and almost(
                d["active_s"], sum(x["images"] * x["active_s"] for x in parts) / 4
            ),
            "配对条件或分层用时异常",
        )
    for r in [a["blind_agreement"], t["manual"], t["assisted"]]:
        check(
            r["matched"] + r["missed"] == r["reference"]
            and almost(r["miss_rate"], r["missed"] / r["reference"])
            and almost(r["number_accuracy"], r["number_hits"] / r["numbers"])
            and almost(r["text_accuracy"], r["text_hits"] / r["readable"])
            and almost(r["row_accuracy"], r["linked"] / r["rows"]),
            "标注质量统计不一致",
        )
    m = t["manual"]["active_s"]
    b = t["assisted"]["active_s"]
    check(
        almost(t["saved_fraction"], 1 - b / m)
        and almost(mean(t["paired_saved_s"]), m - b),
        "计时节省比例不符",
    )


def check_contrast(delta, x, y):
    for mode, key in (("baseline", "field_f1"), ("full", "full_f1")):
        d = delta[mode]
        diffs = [100 * (left[key] - right[key]) for left, right in zip(x, y)]
        check(
            len(x) == len(y) == len(d["per_seed_pp"]) == 3
            and d["products"] == 30
            and all(almost(a, b) for a, b in zip(d["per_seed_pp"], diffs))
            and almost(d["mean_pp"], mean(diffs)),
            "种子配对与平均增量不符",
        )


def check_controls(data, version):
    check(
        data["scope"] == "retrospective_validation_only"
        and data["no_release_decision"]
        and data["no_test_inference"]
        and data["seeds"] == list(SEEDS)
        and len(data["records"]) == 18,
        "补充对照数量不符",
    )
    c = data["cost"]
    check(
        len(c["pairs"]) == 9
        and c["cap_s"] == 150
        and all(0 < r[a]["seconds"] <= 150 for r in c["pairs"] for a in "AB"),
        "超出复核时限",
    )
    for arm in "AB":
        check(
            almost(
                c["time"][arm]["review_s"], sum(r[arm]["seconds"] for r in c["pairs"])
            ),
            "复核总工时不同",
        )
        for seed in SEEDS:
            orig, limited, extra = [
                data["records"][k + "-" + arm + str(seed)]
                for k in ("original", "time", "exposure")
            ]
            check(
                all(
                    r["validation"] == version and r["seed"] == seed and r["arm"] == arm
                    for r in (orig, limited, extra)
                )
                and orig["images"] == extra["images"] == 90
                and extra["dataset"] == orig["dataset"]
                and limited["images"]
                == 30 + sum(r[arm]["images"] for r in c["pairs"] if r["seed"] == seed)
                and orig["config_hash"] == limited["config_hash"]
                and limited["components"]["det"]["steps"] == 540
                and limited["components"]["rec"]["steps"] == 120
                and extra["components"]["det"]["steps"] == 1620
                and extra["components"]["rec"]["steps"]
                == (240 * extra["texts"] + 542) // 1084,
                "学习次数或训练集对照不同",
            )
    for name in ("time", "exposure", "original"):
        check_contrast(
            data["differences"][name + "_B_minus_A"],
            *[[data["records"][name + "-" + a + str(s)] for s in SEEDS] for a in "BA"],
        )


def check_exploration(d, v):
    check(
        d["validation"] == v
        and d["no_release_decision"]
        and d["no_test_inference"]
        and len(d["records"]) == 12
        and len(d["sizes"]) == 3
        and d["exploration"] == 4
        and d["per_draw"] == 20
        and d["strata_preserved"]
        and all(20 <= s["C"] <= s["D"] <= 40 for s in d["sizes"]),
        "探索对照分母不符",
    )
    for x, y in ("CB", "DC", "DB", "CA", "DA"):
        check_contrast(
            d["deltas"][x + "_minus_" + y],
            *[[d["records"][a + str(s)] for s in SEEDS] for a in (x, y)],
        )


def check_devices(data, session, v):
    check(
        data["scope"] == "validation"
        and data["parent"] == v["model"]
        and data["version"] == v["version"]
        and not data["locked_inference"]
        and set(data["runs"]) == {"native_gpu", "native_cpu", "fp32", "w16"},
        "轻量化对照信息不匹配",
    )
    check_hashes(ROOT, data["code"])
    for run in data["runs"].values():
        raw = run["raw"]
        scores = run["summary"]
        check(
            [x["direction"] for x in raw["trial"]] == ["forward", "reverse"]
            and raw["trial"][0]["raw_hash"] == raw["trial"][1]["raw_hash"]
            and almost(scores["cold_with_load_ms"], raw["load_ms"] + raw["cold_ms"]),
            "缺少双向测量或首次请求",
        )
        for mode in ("baseline", "full"):
            check_scores(scores[mode], 30)
            values = [s for x in raw["trial"] for s in x[mode]]
            check(
                len(values) == 60
                and almost(scores[mode]["p95_ms"], percentile(values, 0.95))
                and almost(scores[mode]["p50_ms"], median(values)),
                "热推理时延不符",
            )
    r = session["summary"]
    check(
        session["isolated"]
        and session["history_reopened"]
        and session["feedback_written"] == 0
        and r["idle_s"] >= 180
        and r["same_gpu_fields"]
        and r["original"] != r["restored"]
        and [x["status"] for x in session["transitions"]] == [200, 422, 200, 200]
        and almost(
            r["warm_median_ms"],
            median(
                x["display_ms"] for x in session["observations"] if x["phase"] == "warm"
            ),
        ),
        "浏览器计时或切换记录错误",
    )


def check_trace(t, v):
    check(
        t["source"] == "local_human_feedback"
        and not t["published"]
        and t["parent_model"] == v["model"]
        and t["validation"] == v["version"]
        and t["gate"]["passed"] == (t["state"] == "candidate")
        and t["state"] in ("candidate", "rejected")
        and t["parent_images"] == 50
        and t["child_stats"]["images"] == 50 + len(t["feedback"])
        and t["child_stats"]["sources"]["live-reviewed"] == len(t["feedback"])
        and t["weights"]["det"]["steps"] == 540
        and t["weights"]["rec"]["steps"] == 120
        and all(
            r["reviewer"] == "01"
            and r["sample"] in ("P02", "P07", "P08")
            and r["job"] == t["job"]
            and r["reports"] >= 1
            and r["review_id"]
            and r["result_sha"]
            for r in t["feedback"]
        ),
        "反馈训练或发布边界不符",
    )
    check_scores(t["before"], 30)
    check_scores(t["after"], 30)


def check_fit(data, trace):
    check(
        data["scope"] == "training_image_only"
        and data["sample"] == "P07"
        and data["job"] == trace["job"]
        and data["model"] == trace["trained_model"]
        and data["parent"] == trace["parent_model"]
        and data["published"] is False
        and data["used_for_admission"] is False
        and data["new_test_observations"] == 0,
        "训练图自检不得参与评估或发布",
    )
    for key in ("before", "after"):
        r = data[key]
        check(
            r["reference"] == data["before"]["reference"]
            and r["reference"] == r["matched"] + r["missed"]
            and r["predictions"] == r["matched"] + r["extra"]
            and all(
                0 <= r[k] <= data["removed"] for k in ("raw_repeat", "suggested_repeat")
            ),
            "训练图框数对照有误",
        )


def check_realtime(measured, cached):
    directions = measured["orders"]
    check(
        measured["model"] == cached["model"]
        and measured["parser"] == cached["parser"]
        and measured["suggestions"] == cached["predictions"]
        and measured["scope"] == "timing_only"
        and measured["device"] == "gpu"
        and measured["cached_digest"] == cached["output_digest"]
        and measured["uses_answers"] is False
        and measured["human_submissions"] == 0
        and measured["model_calls"] == 8
        and [r["direction"] for r in directions] == ["forward", "reverse"]
        and len({r["outputs_sha256"] for r in directions}) == 1
        and all(
            r["items"] == 4
            and r["with_hints"] == 3
            and r["no_hints"] == 1
            and r["batch_ms"] > 0
            and r["exact_api_match"] is True
            for r in directions
        ),
        "在线预测与原预标注不符",
    )


def base_checks():
    v = read("validation")
    check(
        v["scope"] == "validation"
        and not v["locked_data_used"]
        and v["gpu"]["decision"]["passed"],
        "验证凭据不符",
    )
    check_hashes(ROOT, v["code"])
    for row in v["ablation"].values():
        check_scores(row, 30)
    for row in v["gpu"]["timing"].values():
        check(
            len(row["ms"]) == 60 and almost(row["p95_ms"], percentile(row["ms"], 0.95)),
            "GPU 时延复算失败",
        )
    g = read("groups")
    check_hashes(ROOT, g["code"])
    check(
        v["version"] == g["version"]
        and v["model"] == g["model"]
        and g["scope"] == "validation",
        "分组目标不符",
    )
    for mode in ("baseline", "full"):
        groups = list(g["diagnostic"][mode].values())
        for r in groups:
            check_scores(r, r["images"])
        check(
            all(
                sum(x[k] for x in groups) == v["ablation"][mode][k]
                for k in (
                    "tp",
                    "fp",
                    "fn",
                    "nrv_correct",
                    "nrv_wrong",
                    "tables_exact",
                    "images",
                )
            ),
            "分组计数不能重建",
        )
    verify_changes(
        g["diagnostic"]["changes"], v["ablation"]["baseline"], v["ablation"]["full"]
    )
    check_pilot(read("independent"), v)
    b = read("backend")
    check_hashes(ROOT, b["code"])
    check(
        b["human_records"] == 0
        and b["model_runs"] == 0
        and b["recovery"]["verified"] == 4
        and b["matching_after_restart"]
        and b["retry"]["repaired"] == b["retry"]["created"] == 0,
        "预测恢复校验未通过",
    )
    return v


def main():
    manifest = ROOT / "M8-MANIFEST.json"
    if manifest.is_file():
        body = json.loads(manifest.read_text(encoding="utf8"))
        check_hashes(ROOT, body["files"])
        print("文件逐项一致", len(body["files"]))
    v = base_checks()
    print("开发验证与独立复测计数通过，人工记录 24 份。")
    check_controls(read("controls"), v["version"])
    check_exploration(read("exploration"), v["version"])
    check_trace(read("trace"), v)
    check_fit(read("fit"), read("trace"))
    check_realtime(read("realtime"), read("backend"))
    check_devices(read("fallback"), read("runtime"), v)
    print("工时、曝光、商品覆盖、真实增量训练和本机切换记录通过。")
    print("本次只核对归档数据，没有启动模型或接入锁定测试资料。")


if __name__ == "__main__":
    main()
