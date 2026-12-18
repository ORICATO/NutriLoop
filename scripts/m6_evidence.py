"""Export only the sealed summaries and anonymous error counts. No pixel or label export."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from nutri.experiment.locked import finished
from nutri.experiment.rounds import read
from nutri.fields.types import NUTRIENTS
from nutri.release.catalog import confirm_anchor
from nutri.release.replay import authorize
from nutri.studio.client import digest
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha
from scripts.audit_m6 import DATA_FILES, PRODUCTS, audit, require

PUBLIC = ROOT / "evidence/m6"
CATEGORIES = (
    "correct",
    "table_missing",
    "basis",
    "name_missing",
    "amount_or_row",
    "value",
    "unit",
    "decimal_scale",
    "operator",
)


def draw_bytes():
    # Save the indices in the same order as the fixed NumPy generator to make the audit portable.
    rng = np.random.default_rng(17)
    sample = rng.integers(0, 40, size=(5000, 40))
    return gzip.compress(
        "".join(",".join(map(str, r)) + "\n" for r in sample).encode("ascii"), mtime=0
    )


def product_rows(r):
    result = []
    for label in PRODUCTS:
        tp, fp, fn = r["counts"][label]
        errors = {k: r["errors"][label + "/" + k] for k in NUTRIENTS}
        require(
            tp == sum(v == "correct" for v in errors.values())
            and tp + fn == 5
            and 0 <= fp <= 5 - tp,
            "匿名计数与逐项检查不一致",
        )
        result.append(
            dict(
                name=r["name"],
                product=label,
                tp=tp,
                fp=fp,
                fn=fn,
                nrv_hits=sum(r["nrv_correct"][label + "/" + k] for k in NUTRIENTS),
                **errors,
            )
        )
    return result


def verify_replay(proof, old, root_hash):
    require(
        proof["scope"] == "locked"
        and proof["passed"]
        and proof["files_preserved"]
        and all(proof[k] == old[k] for k in ("seal", "name", "model", "version"))
        and proof["name"] == "M0-s17"
        and proof["images"] == 40
        and proof["fields"] == 200
        and proof["historical"] == root_hash
        and proof["counts_sha256"] == digest(old["counts"])
        and proof["image_ids_sha256"] == digest(old["image_ids"])
        and proof["old_outputs"] == [r["output_file"] for r in old["trials"]]
        and len(proof["new_outputs"]) == len(proof["old_outputs"])
        and proof["new_outputs"] != proof["old_outputs"]
        and set(proof["checks"])
        == {"scores_equal", "output_equal", "counts_equal", "field_equal", "errors_equal"}
        and all(proof["checks"].values()),
        "缺少可核实的独立 M0-s17 重放",
    )


def write_csv(folder, name, rows):
    with (folder / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def tables(folder, records, s):
    flat = []
    errors = []
    individual = []
    times = []
    for r in records:
        name = r["name"]
        p = s["profiles"][name]
        m = r["metrics"]
        t = r["training"]
        inc = p.get("increment", {})
        flat.append(
            dict(
                name=name,
                model=r["model"],
                device=r["device"],
                mode=r["mode"],
                round=r["round"],
                arm=r["strategy"],
                seed=r["seed"],
                images=t["images"],
                boxes=t["boxes"],
                readable=t["readable_texts"],
                source="off-aws",
                public_images=t["sources"]["off-aws"],
                live_images=0,
                personal_images=0,
                new_images=inc.get("images"),
                new_boxes=inc.get("boxes"),
                new_texts=inc.get("readable"),
                review_seconds=inc.get("review_seconds"),
                screen_seconds=inc.get("screen_seconds"),
                dataset=r["dataset"],
                config=r["config"],
                training_commit=r["training_commit"],
                dictionary=r["dictionary"],
                det_sha256=r["weights"]["det"],
                rec_sha256=r["weights"]["rec"],
                **{
                    k: p.get(k)
                    for k in (
                        "field_f1",
                        "tp",
                        "fp",
                        "fn",
                        "coverage",
                        "map50",
                        "text_accuracy",
                        "cer",
                        "table_accuracy",
                        "nrv_accuracy",
                        "manual_text_f1",
                        "manual_ocr_f1",
                        "p50_ms",
                        "p95_ms",
                        "weights_bytes",
                        "serious",
                        "measurements",
                        "validation_f1",
                        "delta_f1_pp",
                        "gain_pp_per_image",
                        "gain_pp_per_review_hour",
                    )
                },
                delta_map50=p.get("increments", {}).get("map50"),
                delta_text_accuracy=p.get("increments", {}).get("text_accuracy"),
                delta_p95_ms=p.get("increments", {}).get("p95_ms"),
                delta_bytes=p.get("increments", {}).get("weights_bytes"),
                ocr_cells=m["text"]["cells"],
                ocr_correct=m["text"]["correct"],
                reference_characters=m["text"]["reference_characters"],
                edit_distance=m["text"]["errors"],
                nrv_count=m["e2e"]["nrv_count"],
                nrv_hits=sum(r["nrv_correct"].values()),
                tables_exact=m["tables_exact"],
                total_tables=40,
                load_ms=r["cold_ms"],
                eligible_at_m5=r["eligible_at_m5"],
                **{"ap50_" + k: v for k, v in sorted(m["ap50"].items())},
                **{"targets_" + k: v for k, v in sorted(r["targets"].items())},
            )
        )
        individual.extend(product_rows(r))
        require(set(p["errors"]) <= set(CATEGORIES), "新增错误类型未列全")
        for category in CATEGORIES:
            errors.append(
                dict(
                    name=name,
                    category=category,
                    count=p["errors"].get(category, 0),
                    raw_classifier=m["errors"].get(category, 0),
                    total_fields=200,
                    resolved_from_previous=p.get("resolved", {}).get(category, 0),
                    regressed_from_previous=p.get("regressed", {}).get(category, 0),
                )
            )
        for trial in r["trials"]:
            order = PRODUCTS[::-1] if trial["direction"] == "reverse" else PRODUCTS
            for tag, values in zip(order, trial["times"], strict=True):
                times.append(
                    dict(
                        name=name,
                        product=tag,
                        device=r["device"],
                        direction=trial["direction"],
                        **{
                            k: values.get(k)
                            for k in (
                                "elapsed_ms",
                                "det_ms",
                                "rec_ms",
                                "parse_ms",
                                "io_ms",
                                "transfer_ms",
                                "request_ms",
                            )
                        },
                        warmup=trial["warmup"],
                        cold_ms=trial["load_ms"],
                    )
                )
    groups = []
    for tag in ["R0", "R1-A", "R1-B", "R2-A", "R2-B", "R3-A", "R3-B"]:
        g = s["groups"][tag]
        groups.append(
            dict(
                group=tag,
                **{
                    k: g.get(k)
                    for k in (
                        "images",
                        "field_f1",
                        "map50",
                        "text_accuracy",
                        "cer",
                        "coverage",
                        "nrv_accuracy",
                        "table_accuracy",
                        "manual_text_f1",
                        "manual_ocr_f1",
                        "p50_ms",
                        "p95_ms",
                        "weights_bytes",
                        "delta_f1_pp",
                        "gain_pp_per_image",
                        "gain_pp_per_review_hour",
                        "mean_review_seconds",
                    )
                },
            )
        )
    pairs = []
    for pair in s["paired"]:
        x = s["comparisons"]["R" + str(pair["round"])]
        pairs.append(
            dict(
                **{k: v for k, v in pair.items() if k not in ("regressed", "resolved")},
                resolved=sum(pair["resolved"].values()),
                regressed=sum(pair["regressed"].values()),
                a_f1=s["profiles"][pair["a"]]["field_f1"],
                b_f1=s["profiles"][pair["b"]]["field_f1"],
                round_mean_delta_pp=100 * x["delta"],
                round_ci_low_pp=100 * x["interval"][0],
                round_ci_high_pp=100 * x["interval"][1],
            )
        )
    for name, rows in (
        ("ledger", flat),
        ("groups", groups),
        ("errors", errors),
        ("field-counts", individual),
        ("timings", times),
        ("paired", pairs),
    ):
        write_csv(folder, name, rows)
    (folder / "bootstrap.csv.gz").write_bytes(draw_bytes())


def render(data):
    """The browser and the standalone file share one renderer. Embedded data never load a network script."""
    web = ROOT / "web/m6"
    html = (web / "index.html").read_text(encoding="utf8")
    js = (
        (web / "ledger.js")
        .read_text(encoding="utf8")
        .replace("export function mountLedger", "function mountLedger")
    )
    style = (web / "ledger.css").read_text(encoding="utf8")
    require(
        "</script" not in js.lower() and "mountLedger" in js and html.count("__M6_PAYLOAD__") == 1,
        "离线模板异常",
    )
    value = json.dumps(
        data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).replace("<", "\\u003c")
    return (
        html.replace("__M6_STYLE__", style)
        .replace("__M6_SCRIPT__", js)
        .replace("__M6_PAYLOAD__", value)
    )


def public_record(home):
    seal = read(PUBLIC / "seal.json")["seal"]
    body = authorize(home, "M0-s17", seal)
    confirm_anchor(home, body, seal)
    base, index = finished(home, seal)
    records = read(base / "records.json")
    s = read(base / "summary.json")
    require(len(records) == 25 and s["seal"] == seal and s["measurements"] == 1160, "缺少正式评估")
    # Look up the first independently saved R0-s17 rerun. Later demos never rewrite the proof.
    attempts = sorted(
        (read(p) for p in (home / "audit/m6/replays").glob("*.json")), key=lambda x: x["when"]
    )
    chosen = [p for p in attempts if p["name"] == "M0-s17" and p["seal"] == seal]
    require(chosen, "需先实际重放 M0-s17")
    proof = chosen[0]
    verify_replay(proof, records[0], index["signature"])
    require(
        read(home / "m6/private/replays" / proof["request"] / "replay.json") == proof,
        "重放凭据不符",
    )
    rep = read(PUBLIC / "reproduction.json")
    diagnostics = {
        r["name"]: dict(
            metrics=r["metrics"],
            targets=r["targets"],
            nutrient_hits=r["nutrient_hits"],
            field_digest=r["field_digest"],
            output_digest=r["output_digest"],
            cold_ms=r["cold_ms"],
            trials=[{k: v for k, v in t.items() if k != "times"} for t in r["trials"]],
        )
        for r in records
    }
    m4 = read(ROOT / "evidence/m4/milestone.json")
    other = dict(
        source="Open Food Facts",
        coarse="ai_review",
        approved=m4["approved_unique"],
        review_seconds=m4["review_seconds"],
        union_sizes=[read(ROOT / f"evidence/m4/R{n}.json")["approved_images"] for n in (1, 2, 3)],
        live_training=0,
        synthetic_training=0,
        separate_retraining=True,
    )
    data = dict(
        summary=s,
        diagnostics=diagnostics,
        replay=proof,
        reproduction=rep,
        policy=body["policy"],
        decision=body["decision"],
        testing=body["holdout"],
        evaluation_source=body["evaluation_source"],
        review=other,
        formal_signature=index["signature"],
        cpu=read(ROOT / "evidence/m5/benchmark.json")["cpu"],
    )
    return data, records


def export(home=HOME):
    data, records = public_record(home)
    s = data["summary"]
    with tempfile.TemporaryDirectory(dir=home / "audit/m6") as tmp:
        folder = Path(tmp)
        for f in ("seal.json", "reproduction.json"):
            (folder / f).write_bytes((PUBLIC / f).read_bytes())
        tables(folder, records, s)
        atomic_json(folder / "ledger.json", data)
        atomic_json(folder / "replay.json", data["replay"])
        atomic_json(
            folder / "milestone.json",
            dict(
                stage="M6",
                scope="locked",
                state="verified",
                next="M7",
                completed=True,
                seal=s["seal"],
                test=s["version"],
                products=40,
                fields_per_profile=200,
                formal_signature=data["formal_signature"],
                native=21,
                cpu=4,
                measurements=s["measurements"],
                trials=sum(len(r["trials"]) for r in records),
                primary=s["primary"],
                replay="M0-s17",
                evaluation_commit=data["evaluation_source"]["commit"],
                deployment=data["decision"]["active_id"],
                version=data["decision"]["active_model"],
                locked_results_used_for_selection=False,
            ),
        )
        (folder / "index.html").write_text(render(data), encoding="utf8")
        require(set(p.name for p in folder.iterdir()) == DATA_FILES, "公开导出文件清单多余或缺失")
        atomic_json(folder / "files.json", {k: sha(folder / k) for k in sorted(DATA_FILES)})
        summary = audit(folder)
        for name in [*sorted(DATA_FILES), "files.json"]:
            out = PUBLIC / name
            require(not out.is_symlink(), "禁止链接到其他目录")
            if out.exists() and sha(out) == sha(folder / name):
                continue
            require(name not in ("seal.json", "reproduction.json"), "禁止改写封存凭据")
            with tempfile.NamedTemporaryFile(dir=PUBLIC, delete=False) as file:
                file.write((folder / name).read_bytes())
            Path(file.name).replace(out)
        require(audit(PUBLIC) == summary, "公开副本校验失败")
        atomic_json(home / "audit/m6/milestone.json", read(PUBLIC / "milestone.json"))
        return summary


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--publish", action="store_true", help="只生成本地 evidence/m6 报表，不改变部署或向外传输"
    )
    args = parser.parse_args()
    print(json.dumps(export() if args.publish else audit(PUBLIC), ensure_ascii=False))
