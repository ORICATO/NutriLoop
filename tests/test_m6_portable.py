"""Round-trip the portable pipeline in a temporary tree using toy scores only."""

from __future__ import annotations

import shutil

import pytest


def miniature(dest):
    from test_m6_ledger import toy

    from nutri.experiment.ledger import summarize
    from nutri.experiment.rounds import read
    from nutri.fields.types import NUTRIENTS, REGION_KINDS
    from nutri.studio.client import digest
    from nutri.train.supervise import atomic_json
    from scripts.assets import ROOT, sha
    from scripts.audit_m6 import DATA_FILES
    from scripts.m6_evidence import render, tables

    for k in ("reproduction.json", "seal.json"):
        shutil.copyfile(ROOT / "evidence/m6" / k, dest / k)
    fixed = read(dest / "seal.json")
    stamp = fixed["body"]
    rows = toy()
    diagnostics = {}
    for r in rows:
        r["seal"] = fixed["seal"]
        r["version"] = stamp["holdout"]["version"]
        r["errors"] = {
            t.split("/")[0] + "/" + NUTRIENTS[int(t.split("/")[1])]: v
            for t, v in r["errors"].items()
        }
        r["nrv_correct"] = {k: (i < 140) for i, k in enumerate(r["errors"])}
        m = r["metrics"]
        m["images"] = 40
        m["tables_exact"] = 20
        m["ap50"] = dict.fromkeys(REGION_KINDS, 0.8)
        m["text"].update(correct=70, cells=100, reference_characters=400, errors=40)
        e = m["e2e"]
        e["nrv_count"] = 200
        m["manual_text"].update(tp=170, fp=30, fn=30)
        m["manual_ocr"].update(tp=164, fp=36, fn=36)
        m["errors"] = dict(correct=e["tp"], amount_or_row=e["fn"])
        m["errors"] = {k: v for k, v in m["errors"].items() if v}
        r["cold_ms"] = 25.0
        r["targets"] = dict.fromkeys(REGION_KINDS, 40)
        r["trials"] = [
            dict(
                direction=d,
                load_ms=25.0,
                warmup=5,
                times=[dict(elapsed_ms=50 if i < 20 else 100) for i in range(40)],
            )
            for d in (["forward"] if r["device"] == "gpu" else ["forward", "reverse"])
        ]
        m["latency"]["elapsed_ms"]["p50_ms"] = 75.0
        diagnostics[r["name"]] = dict(metrics=m, targets=r["targets"], cold_ms=25.0)
    summary = summarize(rows)
    proof = dict(
        seal=fixed["seal"],
        name="M0-s17",
        scope="locked",
        fields=200,
        images=40,
        model=rows[0]["model"],
        version=summary["version"],
        historical="synthetic-only",
        passed=True,
        files_preserved=True,
        old_outputs=["a"],
        new_outputs=["b"],
        counts_sha256=digest(rows[0]["counts"]),
        checks={
            k: True
            for k in ("field_equal", "scores_equal", "errors_equal", "counts_equal", "output_equal")
        },
        delta={"field_f1": 0},
    )
    data = dict(
        summary=summary,
        testing=stamp["holdout"],
        diagnostics=diagnostics,
        decision=stamp["decision"],
        policy=stamp["policy"],
        replay=proof,
        reproduction=read(dest / "reproduction.json"),
        formal_signature="synthetic-only",
    )
    tables(dest, rows, summary)
    atomic_json(dest / "ledger.json", data)
    atomic_json(dest / "replay.json", proof)
    atomic_json(
        dest / "milestone.json",
        dict(
            scope="locked",
            measurements=1160,
            seal=fixed["seal"],
            completed=True,
            primary=summary["primary"],
            formal_signature="synthetic-only",
            locked_results_used_for_selection=False,
        ),
    )
    (dest / "index.html").write_text(render(data))
    atomic_json(dest / "files.json", {k: sha(dest / k) for k in DATA_FILES})


def test_portable_sample_rebuilds_all_9_pairs(tmp_path):
    from scripts.audit_m6 import audit

    miniature(tmp_path)
    assert audit(tmp_path)["paired"] == 9


@pytest.mark.parametrize(
    "error", ["interval", "delta", "cost", "replay", "verdict", "target", "withdraw"]
)
def test_tampering_cannot_be_hidden_by_regenerating_checksums(tmp_path, error):
    from nutri.experiment.rounds import read
    from nutri.train.supervise import atomic_json
    from scripts.assets import sha
    from scripts.audit_m6 import audit
    from scripts.m6_evidence import render

    miniature(tmp_path)
    data = read(tmp_path / "ledger.json")
    s = data["summary"]
    if error == "interval":
        s["comparisons"]["R1"]["interval"] = [-1, 1]
    if error == "delta":
        s["paired"][0]["delta_pp"] = 66
    if error == "cost":
        s["profiles"]["M-R2-s89"]["gain_pp_per_review_hour"] = 999
    if error == "replay":
        data["replay"]["files_preserved"] = False
    if error == "verdict":
        s["comparisons"]["R1"]["interpretation"] = "random"
    if error == "target":
        data["diagnostics"]["M0-s17"]["metrics"]["text"]["cells"] += 1
    if error == "withdraw":
        data["decision"]["active_id"] = "different"
    atomic_json(tmp_path / "ledger.json", data)
    (tmp_path / "index.html").write_text(render(data))
    links = read(tmp_path / "files.json")
    atomic_json(tmp_path / "files.json", {k: sha(tmp_path / k) for k in links})
    with pytest.raises(ValueError):
        audit(tmp_path)
