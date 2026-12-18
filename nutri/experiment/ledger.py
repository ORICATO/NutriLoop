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


def paired_bootstrap(rows, draws=5000, *, scope="validation"):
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
        scope=scope,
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


def changes(a, b):
    """Transitions keep one (product, nutrient) identity. A different wrong type is still an error."""
    if set(a) != set(b):
        raise ValueError("同图字段未配对")
    fixed = Counter()
    lost = Counter()
    kept = still = 0
    for k, x in a.items():
        y = b[k]
        if x != "correct" and y == "correct":
            fixed[x] += 1
        elif x == "correct" and y != "correct":
            lost[y] += 1
        elif x == y == "correct":
            kept += 1
        else:
            still += 1
    return dict(resolved=dict(fixed), regressed=dict(lost), kept=kept, still_wrong=still)


def _totals(dictionaries):
    total = Counter()
    for values in dictionaries:
        total.update(values)
    return dict(total)


def summarize(records):
    """Frozen 3-seed estimate. GPU receives equal weight per seed; CPU is a separate comparison."""
    from nutri.release.catalog import POLICY, model_name, planned
    from nutri.release.replay import guard

    roster = planned()
    guard(len(records) == len(roster) == 25, "正式账本必须包含所有候选及 CPU 比较基准")
    first = records[0]
    tags = [f"T{i:02d}" for i in range(1, 41)]
    guard(
        len(first["image_ids"]) == len(set(first["image_ids"])) == 40
        and len(first["errors"]) == 200,
        "必须使用同一组 40 款与 200 个核心字段",
    )
    by_name = {}
    profiles = {}
    for source, row in zip(roster, records, strict=True):
        guard(
            all(row.get(k) == value for k, value in source.items())
            and row["scope"] == "locked"
            and row["seal"] == first["seal"]
            and row["version"] == first["version"]
            and row["image_ids"] == first["image_ids"]
            and set(row["counts"]) == set(tags)
            and set(row["errors"]) == set(first["errors"])
            and row["measurements"] == (80 if source["device"] == "cpu" else 40),
            "试次、来源或配对不一致",
        )
        m = row["metrics"]
        e = m["e2e"]
        for k, (tp, fp, fn) in row["counts"].items():
            guard(
                all(type(v) is int and v >= 0 for v in (tp, fp, fn))
                and tp + fn == 5
                and tp + fp <= 5
                and sum(t.startswith(k + "/") and v == "correct" for t, v in row["errors"].items())
                == tp,
                "逐图字段计数无效",
            )
        guard(
            [sum(z) for z in zip(*row["counts"].values())] == [e[k] for k in ("tp", "fp", "fn")]
            and e["tp"] + e["fn"] == e["reference_fields"] == 200
            and abs(e["f1"] - 2 * e["tp"] / (2 * e["tp"] + e["fp"] + e["fn"])) < 1e-12,
            "逐图与总分不相符",
        )
        name = row["name"]
        by_name[name] = row
        profiles[name] = dict(
            **source,
            field_f1=e["f1"],
            tp=e["tp"],
            fp=e["fp"],
            fn=e["fn"],
            coverage=e["coverage"],
            map50=m["map50"],
            text_accuracy=m["text"]["accuracy"],
            cer=m["text"]["cer"],
            table_accuracy=m["table_accuracy"],
            nrv_accuracy=e["nrv_accuracy"],
            manual_text_f1=m["manual_text"]["f1"],
            manual_ocr_f1=m["manual_ocr"]["f1"],
            serious=m["serious_basis_or_unit"],
            errors=dict(Counter(row["errors"].values())),
            **m["latency"]["elapsed_ms"],
            measurements=row["measurements"],
        )
    pairs = []
    groups = {}
    comparisons = {}
    columns = (
        "field_f1",
        "map50",
        "text_accuracy",
        "cer",
        "coverage",
        "table_accuracy",
        "nrv_accuracy",
        "manual_text_f1",
        "manual_ocr_f1",
        "p50_ms",
        "p95_ms",
        "weights_bytes",
    )
    for n in range(4):
        for arm in ARMS if n else ("R0",):
            group = f"R{n}-{arm}" if n else "R0"
            current = []
            for s in SEEDS:
                tag = model_name(n, arm, s)
                r = profiles[tag]
                if n:
                    prev = model_name(n - 1, arm, s)
                    old = profiles[prev]
                    added = r["increment"]
                    guard(
                        added["previous_model"] == old["model"]
                        and added["parent"] == old["dataset"]
                        and r["training"]["images"] - old["training"]["images"]
                        == added["images"]
                        == 20
                        and added["review_seconds"] > 0,
                        "样本增量、时间或前序版本变动",
                    )
                    delta = 100 * (r["field_f1"] - old["field_f1"])
                    r.update(
                        previous=prev,
                        delta_f1_pp=delta,
                        gain_pp_per_image=delta / 20,
                        gain_pp_per_review_hour=delta * 3600 / added["review_seconds"],
                        increments={c: r[c] - old[c] for c in columns},
                        **changes(by_name[prev]["errors"], by_name[tag]["errors"]),
                    )
                current.append(r)
            g = dict(
                round=n,
                arm=arm,
                images=30 + 20 * n,
                names=[r["name"] for r in current],
                errors=_totals(r["errors"] for r in current),
                **{c: mean(r[c] for r in current) for c in columns},
            )
            if n:
                g.update(
                    resolved=_totals(r["resolved"] for r in current),
                    regressed=_totals(r["regressed"] for r in current),
                    mean_review_seconds=mean(r["increment"]["review_seconds"] for r in current),
                    added_error_images=_totals(r["increment"]["error_images"] for r in current),
                    confirmed_fields=_totals(r["increment"]["confirmed_fields"] for r in current),
                    **{
                        k: mean(r[k] for r in current)
                        for k in ("delta_f1_pp", "gain_pp_per_image", "gain_pp_per_review_hour")
                    },
                )
            groups[group] = g
        if not n:
            continue
        draws = {}
        effects = []
        for s in SEEDS:
            a, b = [model_name(n, k, s) for k in ARMS]
            old, new = profiles[a], profiles[b]
            draws[s] = {k: by_name[t]["counts"] for k, t in zip(ARMS, (a, b))}
            delta = new["field_f1"] - old["field_f1"]
            effects.append(delta)
            pairs.append(
                dict(
                    round=n,
                    seed=s,
                    a=a,
                    b=b,
                    delta_pp=100 * delta,
                    a_review_s=old["increment"]["review_seconds"],
                    b_review_s=new["increment"]["review_seconds"],
                    overlap=new["increment"]["overlap"],
                    **changes(by_name[a]["errors"], by_name[b]["errors"]),
                )
            )
        stat = paired_bootstrap(draws, draws=POLICY["bootstrap"]["draws"], scope="locked")
        guard(abs(stat["delta"] - mean(effects)) < 1e-12, "重抽与种子均值不符")
        low, hi = stat["interval"]
        label = (
            "feedback"
            if low > 0 and min(effects) > 0
            else "random"
            if hi < 0 and max(effects) < 0
            else "uncertain"
        )
        comparisons[f"R{n}"] = dict(stat, by_seed=effects, interpretation=label)
    return dict(
        scope="locked",
        version=first["version"],
        seal=first["seal"],
        groups=groups,
        profiles=profiles,
        primary=comparisons["R3"],
        comparisons=comparisons,
        paired=pairs,
        products=40,
        fields=200,
        measurements=sum(r["measurements"] for r in records),
        cpu_profiles=4,
        native_profiles=21,
    )
