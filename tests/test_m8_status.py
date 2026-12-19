"""Real field parsing, exports, and queue round-trips on temporary, synthetic inputs."""

import csv
from dataclasses import asdict, replace
from io import StringIO

import pytest

from nutri.fields.parse import parse
from nutri.service.api import as_csv


def snapshot(regions):
    from test_feedback import prediction

    data = prediction()
    data.update(
        request_id="r1",
        regions=[asdict(r) for r in regions],
        fields=[r.as_record() for r in parse(regions)],
    )
    return data


def variant(five, case):
    src = list(five)
    r = {r.region_id: r for r in src}
    if case == "reference":
        src.append(replace(r["p5"], region_id="p6", text="9%"))
    elif case == "amount":
        src.append(replace(r["a5"], region_id="a6", text="321毫克"))
    elif case == "duplicate":
        src.append(replace(r["n5"], region_id="n6"))
    elif case == "missing":
        src = [r for r in src if r.region_id not in ("n5", "a5", "p5")]
    elif case == "zero":
        src = [
            replace(r, text={"a5": "0毫克", "p5": "0%"}.get(r.region_id, r.text))
            for r in src
        ]
    return src


@pytest.mark.parametrize(
    "case,amt,ref,state,code,value,nrv",
    [
        ("reference", "ok", "review", "review", "reference_review", "320", ""),
        ("amount", "review", "ok", "review", "amount_review", "", "16"),
        ("duplicate", "review", "missing", "review", "duplicate_name", "", ""),
        ("missing", "missing", "missing", "missing", "missing_name", "", ""),
        ("zero", "ok", "ok", "ok", "", "0", "0"),
    ],
)
def test_summary_never_admits_only_half_a_row(
    five, case, amt, ref, state, code, value, nrv
):
    item = snapshot(variant(five, case))
    row = list(csv.DictReader(StringIO(as_csv(item).decode("utf-8-sig"))))[-1]
    assert row["状态"] == state
    assert row["含量状态"] == amt and row["NRV状态"] == ref
    assert row["整行待核对"] == ("否" if state == "ok" else "是")
    assert row["问题码"] == code
    assert row["数值"] == value and row["NRV%"] == nrv
    assert row["计量基准"] == "每100克"


def test_ambiguous_candidates_keep_raw_evidence_but_no_accepted_quantity(five):
    from nutri.service.presentation import present

    item = snapshot(variant(five, "duplicate"))
    result = present(item)
    f = result["fields"][-1]
    assert "row_status" not in item["fields"][-1]
    assert result["review_count"] == 1 and f["row_status"] == "review"
    assert f["amount_status"] == "review" and f["row_needs_review"] is True
    assert f["value"] is None and f["basis_text"] == "每100克"
    assert {x["id"] for x in f["candidates"]} == {"n5", "n6", "a5", "p5"}
    assert set(next(x["owners"] for x in f["candidates"] if x["id"] == "a5")) == {
        "n5",
        "n6",
    }
    assert present(result) == result


def test_csv_does_not_publish_invalid_numeric_value_or_formula(five):
    r = [replace(x, text="320g") if x.region_id == "a5" else x for x in five]
    item = snapshot(r)
    item["fields"][0]["raw_text"]["amount"] = "=2+5"
    rows = list(csv.DictReader(StringIO(as_csv(item).decode("utf-8-sig"))))
    assert rows[0]["含量原文"] == "'=2+5"
    assert rows[-1]["数值"] == "" and rows[-1]["单位"] == ""
    assert rows[-1]["含量原文"] == "320g"


def test_api_history_preserves_original_and_exports_identical_review_semantics(
    tmp_path, five
):
    from fastapi.testclient import TestClient
    from test_feedback import photo, queue_case

    from nutri.service.api import make_app

    db, _ = queue_case(tmp_path)

    class Model:
        model_id = "snap"
        deployment_id = "d1"

        def __call__(self, *args):
            row = snapshot(variant(five, "reference"))
            row.pop("request_id")
            return row

    model = Model()
    previous = db.record_prediction(photo(), model(), source="demo")
    original = db.prediction(previous["request_id"])
    base = "http://127.0.0.1:8811"
    with TestClient(
        make_app(db, model, {}, blocked=set()), base_url=base, headers={"Origin": base}
    ) as c:
        body = c.post("/api/recognize", files={"file": ("x.png", photo())}).json()
        for rid in (previous["request_id"], body["request_id"]):
            record = c.get("/api/requests/" + rid).json()
            f = record["fields"][-1]
            assert f["status"] == "ok" and f["row_status"] == "review"
            assert (
                f["row_needs_review"]
                and f["reference_status"] == "review"
                and not f["needs_review"]
            )
            assert record["review_count"] == 1
            csv_file = c.get("/api/requests/" + rid + "/export.csv")
            row = list(csv.DictReader(StringIO(csv_file.content.decode("utf-8-sig"))))[
                -1
            ]
            assert (
                row["状态"] == f["row_status"] and row["含量状态"] == f["amount_status"]
            )
            if rid == body["request_id"]:
                assert body == record
    assert db.prediction(previous["request_id"]) == original
    assert "row_status" not in original["fields"][-1]


def test_explicit_feedback_targets_preserve_aliases_and_reject_foreign_boxes(
    tmp_path, five
):
    from test_feedback import event, photo, queue_case

    db, ls = queue_case(tmp_path)
    shot = db.record_prediction(photo(), snapshot(five), source="demo")
    body = dict(
        event(shot, kind="cross_row"),
        region_ids=["a1", "n2"],
        nutrients=["energy", "protein"],
        error_types=["cross_row", "duplicate_box"],
    )
    ticket = db.record_feedback(body)
    assert db.record_feedback(body)["duplicate"]
    stored = db.details(ticket["uid"])["events"][0]
    assert stored["region_ids"] == ["a1", "n2"]
    assert stored["nutrients"] == ["energy", "protein"]
    assert stored["error_types"] == ["cross_row", "duplicate_box"]
    assert len(ls.rows) == 1 and db.stats()["events"] == 1
    for broken in (
        {"region_ids": ["outside"]},
        {"nutrients": ["bad"]},
        {"region_ids": "a1"},
        {"region_ids": ["a1", "a1"]},
        {"error_types": ["cross_row", "bogus"]},
        {"region_id": "n5"},
        {"error_types": []},
        {"nutrients": [{}]},
    ):
        with pytest.raises(ValueError):
            db.record_feedback(dict(body, event_id="invalid", **broken))
    assert db.stats()["events"] == 1
