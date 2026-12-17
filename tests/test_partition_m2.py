import hashlib
import json
import random
from collections import Counter

import pytest


def unit(i, **overrides):
    def h(tag):
        return hashlib.sha256(f"{tag}-{i}".encode()).hexdigest()

    d = dict(
        uid=f"F{i:04d}",
        product_group=str(6100000000000 + i),
        image_id="2",
        source_id="fixture",
        revision="demo-1",
        source_split="train",
        language="zh",
        scope="package",
        is_crop=False,
        sha256=h("file"),
        pixel_sha256=h("pixel"),
        duplicate_group=str(i),
        condition=["clear", "glare", "small", "curve"][i % 4],
        screened=True,
        audit_viewed=False,
        official_holdout=False,
        quarantined=False,
        reviewed=False,
        handoff="local",
        license_url="https://creativecommons.org/licenses/by-sa/3.0/",
        layout="single",
        masks=[],
        turns=0,
    )
    return {**d, **overrides}


def test_stratified_six_splits_and_three_equal_batches():
    from nutri.data.split import PROFILES, assert_disjoint, partition

    rows = [unit(i) for i in range(260)]
    p = partition(rows, PROFILES["public240"], seed=17)
    assert {k: len(v) for k, v in p.items()} == dict(
        cold=30, pool=120, validation=30, test=40, timing=12, demo=8
    )
    assert len({x.product_group for x in p["test"]}) == 40
    assert not any(x.is_crop for x in p["test"])
    assert len({r["product_group"] for part in p.values() for r in part}) == 240
    assert Counter(r["batch"] for r in p["pool"]) == {"R1": 40, "R2": 40, "R3": 40}
    assert Counter(r["batch"] for r in p["cold"]) == {"start": 10, "prefill": 20}
    assert all(len({r["condition"] for r in p[use]}) == 4 for use in p)
    assert_disjoint(p)
    random.Random(42).shuffle(rows)
    assert partition(rows, PROFILES["public240"], 17) == p
    assert partition(rows, PROFILES["public240"], 43) != p


@pytest.mark.parametrize(
    "prop",
    [
        {"product_group": "6100000000000"},
        {"duplicate_group": "0"},
        {"pixel_sha256": unit(0)["pixel_sha256"]},
        {"parent_sha256": unit(0)["sha256"]},
        {"sha256": unit(0)["sha256"]},
        {"source_split": "test"},
        {"audit_viewed": True},
        {"scope": "crop", "is_crop": True},
        {"screened": False},
        {"quarantined": True},
        {"language": "en"},
        {"scope": "unknown"},
        {"layout": "multiple"},
        {"license_url": ""},
    ],
)
def test_bad_row_cannot_fill_quota(prop):
    from nutri.data.split import PROFILES, partition

    d = [unit(i) for i in range(239)] + [unit(239, **prop)]
    with pytest.raises(ValueError):
        partition(d, PROFILES["public240"], 17)


def test_transitive_ineligible_links_remove_the_entire_group():
    from nutri.data.split import PROFILES, partition

    a = unit(0)
    b = unit(300, product_group=a["product_group"])
    c = unit(301, sha256=b["sha256"], audit_viewed=True, screened=False)
    rows = [unit(i) for i in range(1, 241)] + [a, b, c]
    p = partition(rows, PROFILES["public240"], 17)
    assert all(k["product_group"] != a["product_group"] for group in p.values() for k in group)


def test_reduced_budget_is_explicit_and_never_automatic():
    from nutri.data.split import PROFILES, partition

    data = [unit(i) for i in range(180)]
    with pytest.raises(ValueError):
        partition(data, PROFILES["public240"], 17)
    parts = partition(data, PROFILES["public180"], 17)
    assert len(parts["pool"]) == 60 and len(parts["test"]) == 40
    assert Counter(r["batch"] for r in parts["pool"]) == {"R1": 20, "R2": 20, "R3": 20}


def synthetic_queue(home, count):
    from PIL import Image

    from nutri.screen.queue import Queue
    from scripts.assets import sha

    rows = []
    for i in range(count):
        raw = home / f"image{i}.png"
        Image.new("RGB", (350, 250), (i % 255, 27, 116)).save(raw)
        rows.append(unit(i, path=raw, sha256=sha(raw), width=350, height=250, priority=True))
    return Queue(home / "m2/private/screen.db", rows, target=240)


def record(q, n):
    for i in range(n):
        q.record(
            f"F{i:04d}",
            dict(
                operator="01",
                revision=0,
                decision="keep",
                condition="clear" if i % 2 else "glare",
                reason="",
                turns=0,
                masks=[],
                note="",
            ),
        )


def test_freeze_is_atomic_repeatable_and_does_not_expose_answers(tmp_path):
    from nutri.data.freeze import check_frozen, freeze, partition_summary
    from nutri.screen.queue import Conflict

    q = synthetic_queue(tmp_path, 240)
    first = partition_summary(q, "public240")
    assert first["remaining"] == 240 and not first["ready"]
    with pytest.raises(ValueError):
        freeze(q, "public240", 17)
    assert not q.frozen()
    record(q, 240)
    assert partition_summary(q, "public240")["ready"]
    report = freeze(q, "public240", 17)
    assert report["groups"] == 240 and report["counts"]["test"] == 40
    assert q.frozen() and check_frozen(q.path.parent / "frozen")["version"] == report["version"]
    assert freeze(q, "public240", 17)["version"] == report["version"]
    with pytest.raises(ValueError):
        freeze(q, "public180", 43)
    with pytest.raises(Conflict):
        q.record(
            "F0001",
            dict(
                operator="01",
                revision=2,
                decision="later",
                condition="clear",
                reason="",
                turns=0,
                masks=[],
                note="",
            ),
        )
    manifest = json.loads((q.path.parent / "frozen/manifest.json").read_text())
    assert "prediction" not in str(manifest) and "textAnnotations" not in str(manifest)
    assert not (tmp_path / "evaluation/locked").exists()
    with (q.path.parent / "frozen/parts/test.json").open("a") as out:
        out.write(" ")
    with pytest.raises(ValueError):
        check_frozen(q.path.parent / "frozen")


def test_screen_summary_excludes_remaining_and_rejected(tmp_path):
    from nutri.data.freeze import partition_summary

    q = synthetic_queue(tmp_path, 6)
    record(q, 3)
    q.record(
        "F0004",
        dict(
            operator="02",
            revision=0,
            decision="reject",
            condition="clear",
            reason="crop",
            turns=0,
            masks=[],
            note="",
        ),
    )
    result = partition_summary(q, "public240")
    assert (result["eligible"], result["remaining"], result["screened"]["rejected"]) == (3, 237, 1)
