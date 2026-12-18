from copy import deepcopy

import pytest


def fixture():
    from nutri.studio.timing import design

    ids = [f"I{i}" for i in range(12)]
    row = [
        dict(kind="basis", region_id="base", text="每100克", box=[10, 10, 25, 18]),
        dict(
            kind="name", region_id="n", row_id="r1", basis_id="base", box=[5, 20, 12, 25], text="钠"
        ),
        dict(
            kind="amount",
            region_id="a",
            row_id="r1",
            basis_id="base",
            box=[15, 20, 35, 25],
            text="12毫克",
        ),
    ]
    ref = {u: row for u in ids}
    records = []
    for op, rows in design(ids, 17).items():
        for d in rows:
            uid = d["uid"]
            manual = d["condition"] == "manual"
            ms = 1000 if manual else 500 if uid != "I11" else 3000
            regions = deepcopy(row)
            if manual:
                regions[1]["text"] = ""
            if not manual and uid == "I0":
                regions[2]["text"] = "120毫克"
            records.append(
                dict(
                    **d,
                    annotator=op,
                    regions=regions,
                    active_ms=ms,
                    wait_ms=10,
                    pause_ms=0,
                    total_ms=ms + 10,
                    confirmed=True,
                    restores=0,
                    pauses=0,
                )
            )
    return ref, records, {u: dict(regions=0 if u == "I11" else 3, ms=210.0) for u in ids}


def test_comparison_keeps_empty_predictions_and_blank_transcriptions():
    from nutri.studio.comparison import report

    ref, records, source = fixture()
    r = report(records, ref, source)
    assert r["faster"] == 11 and len(r["pairs"]) == 12
    assert r["manual"]["blank_names"] == 12 and r["manual"]["non_name_accuracy"] == 1
    assert r["assisted"]["non_name_accuracy"] == pytest.approx(23 / 24)
    assert r["median_saved_s"] == 0.5
    assert r["assisted"]["mean_active_s"] == pytest.approx(8.5 / 12)
    assert r["pairs"][-1]["proposals"] == 0 and r["pairs"][-1]["saved_s"] == -2
    assert r["groups"]["without_hints"]["n"] == 1
    assert r["groups"]["with_hints"]["n"] == 11
    assert r == report(records, ref, source)
    assert r["pairs"][0]["manual"]["annotator"] == "02"
    assert r["manual"]["missed"] == 0


def test_incomplete_pair_or_wrong_source_is_not_a_result():
    from nutri.studio.comparison import report

    ref, records, source = fixture()
    with pytest.raises(ValueError):
        report(records[:-1], ref, source)
    del source["I10"]
    with pytest.raises(ValueError):
        report(records, ref, source)
