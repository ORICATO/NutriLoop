"""Paired validation ledger. No filtering or reranking from locked test scores."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from statistics import mean

import numpy as np

from nutri.experiment.evaluate import classify, validation_reference
from nutri.experiment.rounds import (
    ARMS,
    SEEDS,
    directory,
    previous_round,
    read,
    selection,
    tag,
)
from nutri.fields.metrics import score_fields
from nutri.fields.parse import parse
from nutri.fields.types import Region
from nutri.studio.reference import truth
from nutri.train.pair import read_card
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, sha


def paired_bootstrap(rows, draws=5000):
    """Resample products, not fields or individual runs. One sampled index applies to both arms and all seeds."""
    if set(rows) != set(SEEDS):
        raise ValueError("种子不完整")
    keys = sorted(rows[17]["A"])
    if not keys or any(sorted(rows[s][a]) != keys for s in SEEDS for a in ARMS):
        raise ValueError("配对图片集合不一致")
    counts = np.asarray(
        [[[rows[s][a][u] for u in keys] for a in ARMS] for s in SEEDS], dtype=np.float64
    )
    if counts.shape != (3, 2, len(keys), 3) or np.any(counts < 0):
        raise ValueError("缺少 TP FP FN 分项")

    def delta(batch):
        tp, fp, fn = np.moveaxis(batch, -1, 0)
        den = 2 * tp + fp + fn
        if np.any(den <= 0):
            raise ValueError("空参考无法评分")
        f = 2 * tp / den
        return np.mean(f[:, 1] - f[:, 0], axis=0)

    rng = np.random.default_rng(17)
    indices = rng.integers(0, len(keys), size=(draws, len(keys)))
    weights = np.stack([np.bincount(ids, minlength=len(keys)) for ids in indices])
    samples = delta(np.einsum("sakv,dk->sadv", counts, weights))
    return dict(
        scope="validation",
        unit="product",
        draws=draws,
        seed=17,
        groups=len(keys),
        delta=float(delta(counts.sum(axis=2))),
        interval=np.percentile(samples, [2.5, 97.5]).tolist(),
    )


def diagnostics(card, refs, home):
    folder = home / "runs/m3" / card["binding"] / "validation"
    m = read(folder / "metrics.json")
    if (
        m["scope"] != "validation"
        or m["model"] != card["id"]
        or sha(folder / "predictions.json") != m["outputs_sha256"]
    ):
        raise ValueError("不能混入其他评估")
    outputs = read(folder / "predictions.json")
    if set(outputs) != set(refs):
        raise ValueError("验证样本不一致")
    errors = {}
    per_image = {}
    for uid, (s, regions) in refs.items():
        original = truth(s, regions)
        visible = [Region(**r) for r in outputs[uid]["regions"]]
        fields = {f.nutrient: replace(f, image_id=uid) for f in parse(visible)}
        scored = score_fields(list(fields.values()), original)
        per_image[uid] = [scored[k] for k in ("tp", "fp", "fn")]
        for field in original:
            got = fields[field.nutrient]
            err = classify(field, got, any(r.kind == "table" for r in visible))
            if err == "name_missing" and "amount_missing" in got.issues:
                err = "amount_or_row"
            errors[uid + "/" + field.nutrient] = err
    if np.sum(list(per_image.values()), axis=0).tolist() != [
        m["e2e"][k] for k in ("tp", "fp", "fn")
    ]:
        raise ValueError("逐图贡献与总体计数不一致")
    return m, errors, per_image


def values(m):
    return dict(
        field_f1=m["e2e"]["f1"],
        automatic_coverage=m["e2e"]["coverage"],
        map50=m["map50"],
        text_accuracy=m["text"]["accuracy"],
        cer=m["text"]["cer"],
        nrv_accuracy=m["e2e"]["nrv_accuracy"],
        table_accuracy=m["table_accuracy"],
        p50_ms=m["latency"]["elapsed_ms"]["p50_ms"],
        p95_ms=m["latency"]["elapsed_ms"]["p95_ms"],
        weights_bytes=m["weights_bytes"],
    )


def update(n, home=HOME):
    loc = directory(n, home)
    locked = selection(n, home)
    approved = read(loc / "approved.json")
    models = previous_round(n, home)
    current = read(loc / "versions.json")
    _, refs, version = validation_reference(home)
    coarse = read(home / "audit/m4" / tag(n) / "selection.json")
    prior = (
        read(home / "audit/m3/baseline-models.json")["models"]
        if n == 1
        else previous_round(n - 1, home)["arms"]
    )
    results = {}
    pairs = {}
    private = {}
    for seed in SEEDS:
        key = str(seed)
        results[key] = {}
        pairs[seed] = {}
        private[key] = {}
        for arm in ARMS:
            old_id = prior[key] if n == 1 else prior[key][arm]["model"]
            c = read_card(models["arms"][key][arm]["model"], home)
            now, errors, counts = diagnostics(c, refs, home)
            prev, original, _ = diagnostics(read_card(old_id, home), refs, home)
            if now["version"] != version or prev["version"] != version:
                raise ValueError("验证基准发生变化")
            v = values(now)
            increment = {k: v[k] - value for k, value in values(prev).items()}
            restored = Counter(
                old
                for point, old in original.items()
                if old != "correct" and errors[point] == "correct"
            )
            lost = Counter(
                errors[point]
                for point, old in original.items()
                if old == "correct" and errors[point] != "correct"
            )
            pairs[seed][arm] = counts
            slot = current["sets"][key][arm]
            seconds = slot["review_ms"] / 1000
            coarse_seconds = 0 if arm == "A" else coarse["coarse_seconds"]
            seconds_with_screen = None if coarse_seconds is None else seconds + coarse_seconds
            results[key][arm] = dict(
                model=c["id"],
                seed=seed,
                strategy=arm,
                dataset=c["dataset"],
                parent=slot["parent"],
                metrics=v,
                increment=increment,
                per_image_f1_pp=100 * increment["field_f1"] / 20,
                previous_model=old_id,
                validation=version,
                errors=dict(Counter(errors.values())),
                resolved=dict(restored),
                regressions=dict(lost),
                boxes_added=slot["added_boxes"],
                readable_added=slot["added_texts"],
                stats=slot["stats"],
                sample_errors=coarse["seeds"][key]["selected"][arm],
                affected=coarse["seeds"][key]["affected"][arm],
                corrected_seconds=seconds,
                screen_seconds_whole_batch=coarse_seconds,
                f1_pp_per_review_hour=increment["field_f1"] * 360000 / seconds if seconds else None,
                f1_pp_per_charged_hour=increment["field_f1"] * 360000 / seconds_with_screen
                if seconds_with_screen
                else None,
                steps={k: w["profile"]["steps"] for k, w in c["weights"].items()},
            )
            private[key][arm] = dict(errors=errors, counts=counts)
    comparison = paired_bootstrap(pairs)
    delta = {
        s: results[s]["B"]["metrics"]["field_f1"] - results[s]["A"]["metrics"]["field_f1"]
        for s in results
    }
    if abs(comparison["delta"] - mean(delta.values())) > 1e-9:
        raise ValueError("配对平均差不一致")
    averages = {
        a: {
            m: mean(r[a]["metrics"][m] for r in results.values())
            for m in results["17"][a]["metrics"]
        }
        for a in ARMS
    }
    summary = dict(
        round=n,
        images=30 + 20 * n,
        scope="validation",
        version=version,
        allocation=locked["signature"],
        approved_images=len(approved["items"]),
        feedback=locked["source"],
        means=averages,
        comparison=comparison,
        paired_delta=delta,
        by_seed=results,
    )
    atomic_json(loc / "per-image-validation.json", private)
    atomic_json(home / "audit/m4" / tag(n) / "ledger.json", summary)
    return dict(round=n, comparison=comparison, paired_delta=delta, means=averages)


def status(n, home=HOME):
    loc = directory(n, home)
    return dict(
        round=n,
        predictions=len(list((loc / "predict").glob("*/*.json"))),
        coarse=len(list((loc / "votes").glob("*.json"))),
        locked=(loc / "locked.json").is_file(),
        approved=(loc / "approved.json").is_file(),
        snapshots=(loc / "versions.json").is_file(),
        trained=len(list((loc / "models").glob("*.json"))),
        validated=(loc / "validated.json").is_file(),
    )
