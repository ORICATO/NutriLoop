"""Release catalog derived from audited M4 model cards, never from client-provided scores."""

from __future__ import annotations

from pathlib import Path

from nutri.experiment.rounds import read
from nutri.release.gate import admit, rank
from nutri.studio.client import digest
from nutri.train.pair import read_card
from scripts.assets import HOME, ROOT, sha


def verify_files(folder, files, dictionary):
    if set(files) != {"det", "rec", "dictionary"} or files["dictionary"]["sha256"] != dictionary:
        raise ValueError("双模型或字典不完整")
    for name, item in files.items():
        rel = Path(item["path"])
        if rel.is_absolute() or len(rel.parts) != 1:
            raise ValueError("非发布文件")
        path = folder / rel
        if (
            path.is_symlink()
            or not path.is_file()
            or path.resolve().parent != folder.resolve()
            or path.stat().st_size != item["bytes"]
            or sha(path) != item["sha256"]
        ):
            raise ValueError(f"{name} 文件或摘要不符")
    if len({item["path"] for item in files.values()}) != 3:
        raise ValueError("模型文件重名")


def folder_for(key, home=HOME):
    if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("模型版本无效")
    return home / "registry/m5/variants" / key


def native_row(card, metrics):
    return dict(
        id=card["id"],
        mode="native",
        parent=None,
        round=card.get("round", 0),
        strategy=card.get("strategy", "R0"),
        seed=card["seed"],
        scope=metrics["scope"],
        images=metrics["images"],
        version=metrics["version"],
        device="gpu",
        dataset=card["dataset"],
        dictionary=card["dictionary"],
        split=card["split"],
        field_f1=metrics["e2e"]["f1"],
        map50=metrics["map50"],
        text_accuracy=metrics["text"]["accuracy"],
        serious=metrics["serious_basis_or_unit"],
        p50_ms=metrics["latency"]["elapsed_ms"]["p50_ms"],
        p95_ms=metrics["latency"]["elapsed_ms"]["p95_ms"],
        bytes=metrics["weights_bytes"],
        decimal=metrics["errors"].get("decimal_scale", 0),
        unit=metrics["errors"].get("unit", 0),
        weights={k: r["sha256"] for k, r in card["weights"].items()},
        source_commit=card["source"]["commit"],
    )


def native_catalog(home=HOME):
    frozen = read(home / "audit/m3/frozen-recipe.json")
    milestone = read(home / "audit/m4/milestone.json")
    saved = ROOT / "evidence/m4"
    fixed = read(saved / "milestone.json")
    proof = read(saved / "files.json")
    if (
        not milestone["completed"]
        or milestone["state"] != "verified"
        or milestone["scope"] != "validation"
        or any(milestone[k] != fixed[k] for k in fixed if k != "checked_at")
        or digest(frozen["config"]) != fixed["recipe"]
        or frozen["recipe_sha256"] != fixed["recipe"]
        or frozen["validation_version"] != fixed["validation"]
        or any(sha(saved / k) != proof[k] for k in ("milestone.json", "model-cards.json"))
        or sha(home / "audit/m4/model-cards.json") != proof["model-cards.json"]
    ):
        raise ValueError("M4 证据、验证版本或冻结配方变动")
    limits = frozen["config"]["gate"]
    catalog = {}
    for row in read(saved / "model-cards.json"):
        c = read_card(row["model"], home)
        folder = home / "runs/m3" / c["binding"] / "validation"
        m = read(folder / "metrics.json")
        if (
            m["model"] != c["id"]
            or c["split"] != fixed["split"]
            or m["dataset"] != c["dataset"]
            or m["device"] != "gpu:0"
            or m["scope"] != "validation"
            or m["version"] != fixed["validation"]
            or c["recipe"] != row["recipe"]
            or c["dictionary"] != row["dictionary"]
            or sha(folder / "metrics.json") != row["metrics_sha256"]
            or sha(folder / "predictions.json") != m["outputs_sha256"]
            or any(sha(ROOT / k) != h for k, h in m["code"].items())
        ):
            raise ValueError("模型与正式验证依据不一致")
        catalog[c["id"]] = native_row(c, m)
    if len(catalog) != 21:
        raise ValueError("缺少正式双模型")
    base = read(home / "audit/m3/milestone.json")["validation"]["chosen_model"]
    incumbent = catalog[base]
    if incumbent["round"] != 0 or incumbent["seed"] != 43:
        raise ValueError("起始部署不符")
    passing = rank(list(catalog.values()), incumbent, limits)
    parent = passing[0]["id"] if passing else base
    body = dict(
        initial=base,
        parent=parent,
        recipe=fixed["recipe"],
        limits=limits,
        validation=fixed["validation"],
        native=catalog,
        results={k: admit(row, incumbent, limits) for k, row in catalog.items() if k != base},
    )
    return dict(**body, signature=digest(body))
