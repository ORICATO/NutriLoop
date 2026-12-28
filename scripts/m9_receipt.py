"""Export a model-blind commitment before opening either new evaluation partition."""

from __future__ import annotations

import json
from collections import Counter

from nutri.data.intake import store_bytes
from nutri.experiment.rounds import read
from scripts.assets import ROOT, sha
from scripts.bundle_contract import require
from scripts.m9_check import OUT, SPLITS, verify_commitment
from scripts.m9_extra import check_reference
from scripts.m9_study import BASE, load_study
from scripts.m9_unseen import EXTRA, SPEC, make_manifest


def publish():
    require(
        not (BASE / "assessment").exists() and not (EXTRA / "predictions").exists(),
        "评估开始后不能重新生成预登记摘要",
    )
    plan, records = load_study()
    study, references = make_manifest(), read(EXTRA / "locked.json")
    _, rows = check_reference(
        references,
        study,
        sha(ROOT / "scripts/m9_unseen.py"),
        EXTRA / "images",
        {x.sample.product_group for x in records.values()},
    )
    basis = Counter({"G": "g", "M": "ml"}.get(v["basis"], "serving") for v in rows.values())
    summary = dict(
        reference=references["signature"],
        screening=references["study"],
        candidates=len(study["order"]),
        positions=len(references["entries"]),
        included=len(rows),
        repeat=len(references["repeat"]),
        exclusions=references["exclusions"],
        human_verified=False,
        basis=dict(basis),
    )
    body = dict(
        schema=1,
        plan=plan["signature"],
        primary=plan["primary"],
        products=SPLITS,
        scope=plan["scope"],
        seeds=plan["seeds"],
        arms=plan["arms"],
        candidates=list(map(len, plan["pool"])),
        workers=plan["source"]["commit"],
        models=65,
        reused=3,
        nboot=plan["draws"],
        rng=plan["bootstrap_seed"],
        protocol=plan["code"],
        scoring={k: sha(ROOT / k) for k in ("scripts/m9_report.py", "scripts/m9_check.py")},
        extra_code={
            k: sha(ROOT / k)
            for k in (
                "scripts/m9_extra.py",
                "scripts/m9_unseen.py",
                SPEC.relative_to(ROOT).as_posix(),
            )
        },
        supplementary=summary,
    )
    verify_commitment(body, body, summary)
    store_bytes(
        OUT / "protocol.json",
        json.dumps(body, ensure_ascii=False, indent=2, sort_keys=True).encode() + b"\n",
    )
    print("committed inputs", body["plan"], summary["reference"], summary["included"])


if __name__ == "__main__":
    publish()
