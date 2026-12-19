"""All tests use the synthetic fixture in a disposable, disconnected ledger."""

from dataclasses import asdict, replace

import pytest
from test_m8_study import action, case

from nutri.studio.codec import link_rows


def completed(tmp_path, five):
    book, clients, plan = case(tmp_path, five)
    plan["T04"]["regions"] = []
    # Recreate the batch after changing the hints, so signatures match.
    from nutri.studio.supplement import Study

    book = Study(tmp_path / "trial", clients, plan)
    for uid in plan:
        for actor in ("02", "03", "01"):
            data = action(uid, actor, five)
            if book.task(actor, uid)["condition"] == "assisted":
                data.update(active_ms=8000, total_ms=8245)
            if actor == "02" and uid in ("P01", "T01"):
                data["regions"][3]["text"] = "990千焦"
            book.submit(actor, data)
    return book


def test_scoring_requires_all_records_and_rechecks_the_platform(tmp_path, five):
    from scripts.m8_results import verified

    book, _, _ = case(tmp_path / "empty", five)
    with pytest.raises(ValueError, match="未集齐"):
        verified(book)
    book = completed(tmp_path / "complete", five)
    book.clients["03"].rows[0]["annotations"][0]["was_cancelled"] = True
    with pytest.raises(ValueError, match="撤销"):
        verified(book)


def test_assisted_empty_hints_and_printed_numbers_stay_in_denominators(tmp_path, five):
    from scripts.m8_results import human_metrics, verified

    book = completed(tmp_path, five)
    rows = verified(book)
    report = human_metrics(book, rows)
    assert report["external"]["agreement_fields"] == 19
    assert report["external"]["blind_agreement"]["number_hits"] == 43
    assert report["external"]["blind_agreement"]["basis_hits"] == 4
    m = report["timing"]
    assert m["paired_images"] == 4 and m["no_hints"] == 1
    assert m["assisted"]["active_s"] == 8 and m["assisted"]["numbers"] == 44
    assert m["manual"]["number_hits"] == 43
    assert m["manual"]["missed"] == 0 and m["manual"]["readable"] == 64
    assert m["saved_fraction"] == 0.5 and m["assisted"]["pauses"] == 4
    assert m["assisted"]["pause_s"] == pytest.approx(0.21)
    assert m["paired_saved_s"] == [8] * 4
    assert m["no_hints_subset"]["assisted"]["images"] == 1
    assert m["paired_savings_interval"] == [0.5, 0.5]
    assert "千焦" not in str(report) and "regions" not in str(report)


def test_external_inputs_are_exactly_the_four_preassigned_products(tmp_path, five):
    from scripts.m8_results import external_refs, verified

    book = completed(tmp_path, five)
    rows = verified(book)
    refs = external_refs(book, rows)
    assert sorted(refs) == ["P01", "P03", "P05", "P06"]
    assert all(r[0].usage == "external_check" for r in refs.values())
    assert refs["P01"][1][3].text != "990千焦"
    del rows["03", "P01"]
    with pytest.raises(ValueError):
        external_refs(book, rows)
    book.plan["T04"]["sample"] = replace(
        book.plan["T04"]["sample"], usage="external_check"
    )
    with pytest.raises(ValueError):
        external_refs(book, verified(book))


def test_external_paired_score_checks_identity_and_reports_conditions(tmp_path, five):
    from scripts.m8_results import compare, external_refs, verified

    book = completed(tmp_path, five)
    refs = external_refs(book, verified(book))
    factors = {u: ["curve", "small"] if u in {"P01", "P03"} else ["tilt"] for u in refs}
    predictions = {
        u: dict(model="m", raw=[], regions=[dict(asdict(x), image_id=u) for x in five])
        for u in refs
    }
    scores = compare(refs, predictions, factors, "m")
    assert scores["full"]["reference_fields"] == 20
    assert scores["by_condition"]["curve"]["baseline"]["images"] == 2
    assert scores["full"]["tp"] == 20 and scores["baseline"]["nrv_correct"] == 20
    assert scores["by_condition"]["tilt"]["full"]["tables_exact"] == 2
    assert scores["changes"]["amount"]["retained"] == 20
    assert scores["extra_rows"]["reference_rows"] == 0
    assert scores["extra_rows"]["reference_hit_rate"] is None
    assert "千焦" not in str(scores)
    with pytest.raises(ValueError):
        compare(refs, dict(predictions, P04=predictions["P01"]), factors, "m")
    with pytest.raises(ValueError):
        compare(refs, predictions, factors, "other")
    with pytest.raises(ValueError):
        compare(refs, dict(predictions, P01=predictions["P03"]), factors, "m")
    with pytest.raises(ValueError):
        compare(refs, predictions, dict(factors, P01=[]), "m")


def test_extra_metric_matches_printed_rows_only_and_allows_absent_percent(five):
    from types import SimpleNamespace

    from nutri.fields.types import Region
    from scripts.m8_results import extra_counts

    truth = link_rows(five)
    name = Region(
        "demo-01", "x", "name", (16, 231, 85, 244), "膳食纤维", row_id="f", basis_id="b"
    )
    amount = Region(
        "demo-01",
        "v",
        "amount",
        (144, 231, 225, 244),
        "4.0克",
        row_id="f",
        basis_id="b",
    )
    expected = [*truth, name, amount]
    extra = dict(
        evidence=dict(name="x", amount="v"), status="ok", reference_status="missing"
    )
    output = SimpleNamespace(
        extra=[
            extra,
            dict(
                evidence=dict(name="n1"), status="missing", reference_status="missing"
            ),
        ]
    )
    metrics = extra_counts(expected, expected, output)
    assert [
        metrics[k]
        for k in ("reference_rows", "predicted_rows", "matched_names", "exact_rows")
    ] == [1, 2, 1, 1]
    bad = [*truth, name, replace(amount, text="40克")]
    assert extra_counts(expected, bad, output)["exact_rows"] == 0
    assert (
        extra_counts(
            expected, expected, SimpleNamespace(extra=[dict(extra, status="review")])
        )["exact_rows"]
        == 0
    )


def test_retry_never_runs_inference_again_or_accepts_a_changed_plan(
    tmp_path, five, monkeypatch
):
    import scripts.m8_results as m
    from scripts.assets import sha

    out = tmp_path / "predictions"
    book = completed(tmp_path, five)
    calls = []
    for u in m.EXTERNAL:
        path = tmp_path / (u + ".png")
        path.write_bytes(("synthetic " + u).encode())
        it = book.plan[u]
        it["path"] = path
        it["sample"] = replace(it["sample"], sanitized_sha256=sha(path))

    class Stub:
        def __init__(self, model, home):
            self.model = model

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def recognize(self, path, uid):
            calls.append(uid)
            return dict(model=self.model, device="gpu", raw=[], regions=[])

    monkeypatch.setattr(m, "Engine", Stub)
    first = m.observations(book, out, dict(model="fixed"))
    assert first == m.observations(book, out, dict(model="fixed"))
    with pytest.raises(ValueError):
        m.observations(book, out, dict(model="other"))
    assert calls == list(m.EXTERNAL)
    assert all(u not in calls for u in m.TIMED)


def test_changed_or_external_platform_media_are_rejected():
    from scripts.m8_results import check_assigned_media

    media = "http://127.0.0.1:8864/media/P01/example"
    expected = dict(image_id="P01", asset="b" * 64, actor="03", image=media)
    check_assigned_media(expected, "P01", "03", "b" * 64, media)
    for change in (
        dict(image_id="P02"),
        dict(actor="02"),
        dict(asset="a" * 64),
        dict(image="https://example.org/"),
    ):
        with pytest.raises(ValueError):
            check_assigned_media(dict(expected, **change), "P01", "03", "b" * 64, media)
