import json
from dataclasses import replace

import pytest


class Interrupted:
    project_id = 9

    def __init__(self):
        self.target = []
        self.posts = 0
        self.fail = False

    def task(self, task_id):
        return {
            "id": task_id,
            "project": 9,
            "data": {"image_id": "demo-01"},
            "annotations": self.target,
        }

    def submit(self, task_id, results):
        self.posts += 1
        self.target = [
            {"id": 7, "task": task_id, "completed_by": 1, "was_cancelled": False, "result": results}
        ]
        if self.fail:
            raise TimeoutError("network dropped after commit")
        return self.target[0]

    def revise(self, annotation_id, results):
        self.posts += 1
        self.target[0]["result"] = results
        if self.fail:
            raise TimeoutError("network dropped after PATCH")
        return self.target[0]


def example():
    from nutri.fields.types import Sample

    return Sample(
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


@pytest.mark.parametrize("after_return", [False, True])
def test_interrupted_platform_write_survives_restart(five, tmp_path, after_return):
    from nutri.studio.codec import link_rows
    from nutri.studio.reference import Book

    client = Interrupted()

    def restart():
        return Book(tmp_path, "abc", {"validation": client}, {"demo-01": (example(), 11)})

    book = restart()
    rows = link_rows(five)
    if after_return:
        book.label("demo-01", "01", 0, rows, True)
        book.review("demo-01", "02", 1, False, "check")
    revised = [
        replace(r, text="9.4 克", box=(172, 91, 238, 109)) if r.region_id == "a2" else r
        for r in rows
    ]
    client.fail = True
    with pytest.raises(TimeoutError):
        book.label("demo-01", "01", 2 if after_return else 0, revised, True)
    client.fail = False
    other = restart()
    assert other.pending("02", "review") == ["demo-01"]
    assert other.state("demo-01")["operator"] == "01"
    assert "9.4 克" in other.state("demo-01")["payload"]
    assert client.posts == 1 + int(after_return)
    other.review("demo-01", "02", 3 if after_return else 1, True, "")
    assert other.counts()["approved"] == 1


@pytest.mark.parametrize(
    "label,unit", [("每百克", "g"), ("每一百毫升", "mL"), ("每一百克（g）", "g")]
)
def test_human_basis_chinese_hundred_is_retained(five, label, unit):
    from nutri.studio.codec import link_rows
    from nutri.studio.reference import truth

    fields = truth(
        example(), link_rows([replace(r, text=label) if r.kind == "basis" else r for r in five])
    )
    assert fields[0].basis.quantity == 100 and fields[0].basis.unit == unit
    assert fields[0].raw_text["basis"] == label


def test_training_reference_does_not_infer_rows_again(five, tmp_path):
    from PIL import Image

    from nutri.data.intake import ingest
    from nutri.data.snapshot import Reviewed, _write
    from nutri.studio.codec import link_rows

    raw = tmp_path / "raw.png"
    Image.new("RGB", (350, 350), "green").save(raw)
    sample = ingest(
        raw,
        dict(
            source_id="fixture",
            revision="v1",
            source_split="train",
            usage="cold",
            scope="package",
            handoff="local",
            image_id="demo-01",
            product_group="u",
            language="zh",
        ),
        [],
        home=tmp_path,
    )
    rows = []
    for r in link_rows(five):
        a, b, c, d = r.box
        if r.kind == "table":
            r = replace(r, box=(0, 0, 350, 340))
        elif r.kind != "basis":
            dy = round(0.26 * r.x)
            r = replace(r, box=(a, b + dy, c, d + dy))
        rows.append(r)
    snap = _write(
        None,
        [Reviewed(sample, tuple(rows), {"decision": "approved"})],
        home=tmp_path,
        training=True,
    )
    records = [json.loads(line) for line in (snap.root / "fields.jsonl").read_text().splitlines()]
    protein = records[1]
    assert protein["value"] == "8.4" and protein["evidence"]["amount"] == "a2"


def test_final_gate_must_recheck_all_frozen_bytes(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import scripts.m2 as cli

    home = tmp_path.resolve()
    q = SimpleNamespace(path=home / "screen.db", frozen=lambda: True)
    monkeypatch.setattr(cli, "live_queue", lambda _: q)
    monkeypatch.setattr(cli, "check_roundtrip", lambda _: {"diagnostic_version": "fixture"})

    def verify(path, *, verify_files=True):
        if not verify_files:
            pytest.fail("M2 skipped frozen image integrity")
        raise ValueError("冻结图片变动")

    monkeypatch.setattr(cli, "check_frozen", verify)
    with pytest.raises(ValueError, match="冻结图片"):
        cli.progress(home)


def test_stop_blocks_until_both_owned_ports_are_free(monkeypatch):
    from scripts.review import wait_for_shutdown

    busy = iter([False, False, True, True])
    checks = []

    def port_open(port):
        checks.append(port)
        return next(busy, True)

    wait_for_shutdown(lambda: False, port_open, 2)
    assert len(checks) >= 4 and set(checks) == {8812, 8813}
    with pytest.raises(TimeoutError):
        wait_for_shutdown(lambda: True, lambda p: True, 0.02)
