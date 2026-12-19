"""Only a real independent, explicitly confirmed submission may close a reference row."""

from dataclasses import asdict

import pytest
from test_feedback import Studio

from nutri.studio.codec import link_rows


def case(tmp_path, five):
    from nutri.fields.types import Sample
    from nutri.studio.supplement import Study

    classes = {a: Studio() for a in ("01", "02", "03")}
    plan = {}
    for i, uid in enumerate(["P01", "P03", "P05", "P06", "T01", "T02", "T03", "T04"]):
        what = "timing" if uid.startswith("T") else "external_check"
        sample = Sample(
            uid,
            "group" + uid,
            "fixture",
            "1",
            "dev",
            "zh",
            "package",
            "local",
            "a" * 64,
            "b" * 64,
            350,
            250,
            what,
        )
        rows = [dict(asdict(r), image_id=uid) for r in link_rows(five)]
        plan[uid] = dict(
            sample=sample, regions=rows if what == "timing" else [], image="/i/" + uid
        )
        for a, client in classes.items():
            client.project_id = int(a)
            client.import_tasks([dict(data=dict(image_id=uid, actor=a))])
            client.rows[-1]["project"] = client.project_id
    return Study(tmp_path, classes, plan), classes, plan


def action(uid, a, five):
    return dict(
        uid=uid,
        operator=a,
        confirmed=True,
        numbers_confirmed=True,
        active_ms=16000,
        pause_ms=210,
        wait_ms=35,
        total_ms=16245,
        pauses=1,
        restores=0,
        regions=[dict(asdict(r), image_id=uid) for r in link_rows(five)],
    )


def test_blind_assignments_do_not_expose_answers_or_mix_conditions(tmp_path, five):
    book, ls, plan = case(tmp_path, five)
    for uid in plan:
        two, three = [book.task(a, uid) for a in ("02", "03")]
        if uid.startswith("P"):
            assert two["regions"] == three["regions"] == []
            assert two["condition"] == three["condition"] == "blind"
        else:
            assert {two["condition"], three["condition"]} == {"manual", "assisted"}
            assert bool(two["regions"]) != (bool(three["regions"]))
            assert book.task("01", uid)["regions"] == []
    assert sum(book.task("02", u)["condition"] == "manual" for u in plan) == 2
    with pytest.raises(ValueError):
        book.task("01", "P01")
    with pytest.raises(ValueError):
        book.task("02", "P04")
    with pytest.raises(ValueError):
        book.task("guest", "P01")


def test_human_approval_waits_for_two_distinct_submissions_and_is_idempotent(
    tmp_path, five
):
    book, ls, plan = case(tmp_path, five)
    x = action("P01", "02", five)
    for values in (
        dict(confirmed=False),
        dict(numbers_confirmed=False),
        dict(active_ms=0),
        dict(total_ms=40),
    ):
        with pytest.raises(ValueError):
            book.submit("02", dict(x, **values))
    with pytest.raises(ValueError):
        book.submit("03", x)
    with pytest.raises(ValueError):
        book.submit("01", action("P01", "01", five))
    book.submit("02", x)
    book.submit("02", x)
    assert book.counts()["02"] == 1
    with pytest.raises(ValueError):
        book.task("01", "P01")
    assert not book.task("03", "P01")["regions"]
    book.submit("03", action("P01", "03", five))
    assert len(book.task("01", "P01")["regions"]) == 17
    book.submit("01", action("P01", "01", five))
    assert book.counts()["01"] == 1 and book.read("01", "P01")["actor"] == "01"
    with pytest.raises(ValueError):
        book.scores()
    ls["01"].rows[0]["annotations"][0]["was_cancelled"] = True
    with pytest.raises(ValueError):
        book.read("01", "P01")


def test_complete_synthetic_trials_measure_disagreement_without_inflating_times(
    tmp_path, five
):
    book, ls, plan = case(tmp_path, five)
    for uid in plan:
        for actor in ("02", "03", "01"):
            data = action(uid, actor, five)
            if uid == "P06" and actor == "03":
                data["regions"][3]["text"] = "999千焦"
            if book.task(actor, uid)["condition"] == "assisted":
                data.update(active_ms=8000, total_ms=8245)
            book.submit(actor, data)
    score = book.scores()
    assert (
        score["external"]["images"] == 4 and score["external"]["agreement_fields"] == 19
    )
    assert score["timing"]["pairs"] == 4 and score["timing"]["saved_fraction"] == 0.5
    assert score["timing"]["manual"]["missed"] == 0
    assert score["timing"]["assisted"]["seconds"] == 8
    assert len(book.pending("02")) == 0


def test_new_prefill_keeps_ordered_box_types_and_removes_redundant_names(five):
    from dataclasses import replace

    from nutri.fields.parse import parse
    from nutri.fields.refine import render
    from nutri.studio.supplement import prefill

    rs = five + [replace(five[-3], region_id="weak", detection_confidence=0.19)]
    payload = dict(
        regions=[asdict(x) for x in rs],
        fields=[f.as_record() for f in parse(rs)],
        elapsed_ms=4,
    )
    out = prefill(render(payload))
    assert len(out) == 17 and sum(r["text"] == "钠" for r in out) == 1
    assert len({r["region_id"] for r in out}) == 17 and len(rs) == 18


def test_only_timing_samples_enter_suggestion_runner(tmp_path, five):
    import hashlib
    from dataclasses import asdict

    from PIL import Image

    from nutri.fields.parse import parse
    from nutri.fields.types import Sample
    from scripts.m8_study import generate_hints

    p = tmp_path / "image.png"
    Image.new("RGB", (350, 250), "green").save(p)
    h = hashlib.sha256(p.read_bytes()).hexdigest()

    def sample(uid, role):
        return Sample(
            uid,
            "group" + uid,
            "off-aws",
            "v",
            "dev",
            "zh",
            "package",
            "local",
            h,
            h,
            350,
            250,
            role,
        )

    class Engine:
        def recognize(self, path, uid):
            if uid != "T01":
                raise AssertionError("held out media reached model")
            return dict(
                elapsed_ms=5.0,
                fields=[f.as_record() for f in parse(five)],
                regions=[asdict(r) for r in five],
            )

    assert len(generate_hints(sample("T01", "timing"), p, Engine())["regions"]) == 17
    for usage in ("external_check", "validation", "demo", "test", "pool"):
        with pytest.raises(ValueError):
            generate_hints(sample("P03", usage), p, Engine())


def test_study_http_rejects_incorrect_actor_stale_or_incomplete_payload(tmp_path, five):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from scripts.m8_study import study_api

    book, _, _ = case(tmp_path, five)
    app = FastAPI()
    study_api(app, book)
    with TestClient(app) as c:
        assert c.get("/progress").json()["counts"] == {"01": 0, "02": 0, "03": 0}
        assert c.get("/desk/09").status_code == 404
        t = c.post("/work/02/next", json={"operator": "02"}).json()["task"]
        assert not t["regions"] and t["condition"] == "blind"
        assert c.post("/work/02/next", json={"operator": "03"}).status_code == 403
        row = action(t["uid"], "02", five)
        assert c.post("/work/02/label", json=row).status_code == 409
        assert (
            c.post(
                "/work/02/label", json=dict(row, batch=t["batch"], revision=1)
            ).status_code
            == 200
        )
        assert c.get("/progress").json()["counts"]["02"] == 1
        assert (
            c.post(
                "/work/02/label",
                json=dict(row, uid="other", batch=t["batch"], revision=1),
            ).status_code
            == 409
        )
