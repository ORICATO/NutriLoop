import copy
from dataclasses import replace

import pytest


def test_discussed_work_is_only_cold_even_if_otherwise_eligible():
    from test_partition_m2 import unit

    from nutri.data.split import PROFILES, partition

    data = [unit(i) for i in range(260)]
    data[244]["uid"] = "A0555"
    for seed in [17, 43, 89]:
        p = partition(data, PROFILES["public240"], seed)
        assert any(r["uid"] == "A0555" for r in p["cold"])
        assert not any(r["uid"] == "A0555" for k, v in p.items() if k != "cold" for r in v)


def test_portion_weight_colon_matches_printed_serving():
    from decimal import Decimal

    from nutri.fields.parse import parse_basis
    from nutri.fields.types import Basis

    assert parse_basis("每份：30克") == Basis("serving", Decimal("30"), "g")
    assert parse_basis("每份:30毫升") == Basis("serving", Decimal("30"), "mL")
    assert parse_basis("每份:3 0克") is None


def test_rotation_matches_upright_screen_coordinate_system():
    from nutri.studio.hints import orient

    assert orient((12, 8), 100, 65, 1) == (57, 12)
    assert orient((12, 8), 100, 65, 2) == (88, 57)
    assert orient((12, 8), 100, 65, 3) == (8, 88)


def test_suggestions_do_not_invent_transcriptions(five):
    from nutri.studio.hints import propose

    words = [(r.text, r.box) for r in five if r.kind != "table"]
    result = propose("demo-01", 350, 250, words)
    assert len(result) == 17 and {r.text for r in result if r.kind != "table"} == set(
        w[0] for w in words
    )
    sparse = propose("demo-01", 350, 250, [w for w in words if w[0] != "8.4 克"])
    assert "8.4 克" not in {r.text for r in sparse}
    assert not propose("demo-01", 350, 250, [])


def test_reference_must_have_explicit_links_and_all_five(five):
    from nutri.fields.types import Sample
    from nutri.studio.codec import link_rows
    from nutri.studio.reference import truth

    sample = Sample(
        "demo-01",
        "1",
        "fixture",
        "v1",
        "train",
        "zh",
        "package",
        "local",
        "a" * 64,
        "b" * 64,
        350,
        250,
        "validation",
    )
    rows = link_rows(five)
    assert len(truth(sample, rows)) == 5
    with pytest.raises(ValueError):
        truth(sample, five)
    for bad in [
        {"row_id": "r5"},
        {"basis_id": "other"},
        {"text": "4%"},
        {"text": "3.1mg"},
        {"readability": "unreadable"},
    ]:
        with pytest.raises(ValueError):
            truth(sample, [replace(r, **bad) if r.region_id == "a2" else r for r in rows])
    with pytest.raises(ValueError):
        truth(sample, [r for r in rows if r.row_id != "r5"])
    with pytest.raises(ValueError):
        truth(sample, [r for r in rows if r.region_id != "p2"])


def test_no_accepting_a_stale_or_self_review(five, tmp_path):
    from nutri.fields.types import Sample
    from nutri.studio.codec import link_rows
    from nutri.studio.reference import Book

    sample = Sample(
        "demo-01",
        "1",
        "fixture",
        "v1",
        "train",
        "zh",
        "package",
        "local",
        "a" * 64,
        "b" * 64,
        350,
        250,
        "validation",
    )

    class Client:
        project_id = 1

        def __init__(self):
            self.current = []

        def task(self, task_id):
            return {
                "id": task_id,
                "project": 1,
                "data": {"image_id": "demo-01"},
                "annotations": self.current,
            }

        def submit(self, task_id, results):
            self.current = [
                {
                    "task": task_id,
                    "completed_by": 1,
                    "was_cancelled": False,
                    "id": 2,
                    "result": results,
                }
            ]
            return self.current[0]

        def revise(self, annotation_id, results):
            self.current[0]["result"] = results
            return self.current[0]

    client = Client()
    book = Book(tmp_path / "work", "abc", {"validation": client}, {"demo-01": (sample, 11)})
    rows = link_rows(five)
    assert book.pending("01", "label") == ["demo-01"]
    with pytest.raises(ValueError):
        book.label("demo-01", "01", 0, rows, False)
    book.label("demo-01", "01", 0, rows, True)
    assert not book.pending("01", "review")
    assert book.pending("02", "review") == ["demo-01"]
    with pytest.raises(ValueError):
        book.review("demo-01", "01", 1, True, "")
    with pytest.raises(ValueError):
        book.review("demo-01", "02", 0, True, "")
    with pytest.raises(ValueError):
        book.review("demo-01", "02", 1, False, "")
    book.review("demo-01", "02", 1, False, "请检查百分比")
    assert not book.pending("02", "label") and book.pending("01", "label") == ["demo-01"]
    book.label("demo-01", "01", 2, rows, True)
    original = copy.deepcopy(client.current)
    client.current[0]["result"][0]["id"] = "changed"
    with pytest.raises(ValueError):
        book.review("demo-01", "02", 3, True, "")
    client.current = original
    book.review("demo-01", "03", 3, True, "")
    assert book.counts()["approved"] == 1
    assert not book.pending("03", "review")
    assert book.proofs("validation")[11]["operator"] == "01"
    assert book.proofs("validation")[11]["reviewer"] == "03"
    with pytest.raises(ValueError):
        book.label("demo-01", "01", 4, rows, True)
    with pytest.raises(ValueError):
        Book(tmp_path / "work", "different", {"validation": client}, {"demo-01": (sample, 11)})
