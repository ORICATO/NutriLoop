"""Real review path with generated pixels and no running platform or actual customer data."""

import pytest
from fastapi.testclient import TestClient

from test_iteration import make


def reviewed(tmp_path, five):
    q, it, ls, body, item = make(tmp_path, five)
    it.model.state = lambda: dict(model=item["model"], id=item["deployment_id"])
    q.review(body["uid"], body)
    proof = it.register(body["uid"], 2, "12345678", True)
    return q, it, ls, item, proof


def test_recommendation_reads_the_actual_platform_revision_without_queuing(tmp_path, five):
    from nutri.service.api import make_app

    q, it, ls, item, proof = reviewed(tmp_path, five)
    base = "http://127.0.0.1:8811"
    with TestClient(make_app(q, it.model, {}, blocked=set(), iterations=it), base_url=base) as c:
        c.headers["Origin"] = base
        path = "/api/iterations/recommend"
        good = c.post(path, json={"limit": 1})
        assert good.status_code == 200
        result = good.json()
        assert result["selected"] == [proof["review_id"]]
        assert result["items"][0]["counts"] == {"det": 5}
        assert result["items"][0]["score"] == 3
        assert not it.list() and len(it.available()) == 1
        for invalid in ({"limit": True}, {"limit": 21}, {"limit": 0}, {"limit": 2, "scores": [1]}):
            assert c.post(path, json=invalid).status_code == 422
        ls.rows[0]["annotations"][0]["was_cancelled"] = True
        stale = c.post(path, json={"limit": 1}).json()
        assert not stale["selected"] and stale["invalidated"] == 1
        assert not it.list()


def test_recommendation_ignores_different_models_and_occupied_reviews(tmp_path, five):
    from nutri.service.recommend import advise

    q, it, ls, item, proof = reviewed(tmp_path, five)
    it.model.state = lambda: dict(model="other", id="D2")
    result = advise(it, 2)
    assert not result["selected"] and result["items"][0]["status"] == "other_model"
    task = it.start_iteration([proof["review_id"]])
    assert not advise(it, 2)["items"]
    assert it.get(task)["state"] == "queued"


def test_deployment_switch_or_new_review_during_computation_invalidates_advice(tmp_path, five):
    from nutri.service.recommend import advise

    q, it, ls, item, proof = reviewed(tmp_path, five)
    states = iter([it.model.state(), dict(model="other", id="different")])
    it.model.state = lambda: next(states)
    with pytest.raises(ValueError):
        advise(it, 2)


def test_confirmed_history_explains_det_ocr_and_parser_without_new_inference(tmp_path, five):
    from nutri.service.lineage import comparison

    q, it, _, item, _ = reviewed(tmp_path, five)
    detail = comparison(q, it, item["image_sha256"])
    assert detail["training_signal"]["counts"] == {"det": 5}
    assert detail["training_signal"]["score"] == 3
    assert not it.list()


def test_ranking_handles_ties_and_never_assigns_a_training_slot_to_parser_only_issues():
    from nutri.service.recommend import choose

    rows = [dict(review_id=str(i), score=1 + i % 4, status="scored") for i in range(11)]
    rows.extend(
        [
            dict(review_id="only-parser", score=0, status="scored"),
            dict(review_id="old", score=4, status="other_model"),
        ]
    )
    got = choose(rows, 5)
    assert got == choose(list(reversed(rows)), 5)
    assert len(set(got)) == 5 and {"old", "only-parser"}.isdisjoint(got)
    assert set(choose(rows, 2)) == {"3", "7"}
    assert choose(rows[-2:], 5) == []
