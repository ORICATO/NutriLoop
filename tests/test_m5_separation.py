"""Only the isolated drill may submit the published M5 sample or its near duplicates."""

from __future__ import annotations

from dataclasses import asdict
from io import BytesIO

import pytest
from PIL import Image


@pytest.mark.parametrize("kind", ["renamed", "reencoded", "jpeg", "masked", "variant"])
def test_public_fixture_rejected_before_prediction_and_queue(tmp_path, kind):
    from fastapi.testclient import TestClient
    from test_feedback import prediction, queue_case

    from nutri.service.api import make_app
    from scripts.assets import ROOT
    from scripts.smoke_iteration import fixture

    db, studio = queue_case(tmp_path)
    seen = []

    def model(path, uid):
        seen.append(uid)
        return prediction()

    data = (ROOT / "evidence/m5/fixture.png").read_bytes()
    if kind == "variant":
        data = fixture(0)[0]
    if kind in {"jpeg", "reencoded"}:
        buf = BytesIO()
        with Image.open(BytesIO(data)) as pic:
            if kind == "jpeg":
                pic.save(buf, format="JPEG", quality=86)
            else:
                pic.save(buf, format="PNG", compress_level=9)
        assert buf.getvalue() != data
        data = buf.getvalue()
    origin = "http://127.0.0.1:8811"
    with TestClient(make_app(db, model, {}, blocked=set()), base_url=origin) as c:
        response = c.post(
            "/api/recognize",
            files={"file": ("renamed.png", data)},
            data={"masks": "[[0,0,700,400]]" if kind == "masked" else "[]"},
            headers={"Origin": origin},
        )
    assert response.status_code == 422 and "自检" in response.json()["detail"]
    assert not seen and not db.recent() and not studio.rows and not db.queue()


def test_even_legacy_live_ticket_cannot_train_on_fixture(tmp_path):
    """Old versions could have stored a synthetic package as a new photo before upload filtering."""
    from dataclasses import replace

    from test_feedback import event, prediction, queue_case

    from nutri.service.iteration import Iterations, Protection
    from scripts.assets import ROOT
    from scripts.smoke_iteration import fixture

    db, _ = queue_case(tmp_path / "old")
    data = (ROOT / "evidence/m5/fixture.png").read_bytes()
    snap = db.record_prediction(data, prediction(), source="live_unverified")
    uid = snap["image_sha256"]
    db.record_feedback(event(snap))
    _, regions = fixture(3)
    db.review(
        uid,
        dict(
            confirmed=True,
            operator="01",
            revision=1,
            uid=uid,
            regions=[asdict(replace(r, image_id=uid)) for r in regions],
        ),
    )
    it = Iterations(db, None, tmp_path / "it", Protection(set(), set(), set()))
    with pytest.raises(ValueError, match="自检"):
        it.register(uid, 2, "another-product", True)
    assert not it.available() and not it.registrations()


def test_demo_archive_compares_json_representation_and_rejects_numeric_changes():
    from scripts.m5_archive import compare_prediction

    source = dict(
        device="cpu",
        model="m",
        raw=[{"box": [2.0, 1, 3, 4]}],
        regions=[{"box": [2.0, 1, 3, 4]}],
        fields=[{"issues": []}],
    )
    replay = dict(source, fields=[{"issues": ()}], regions=[{"box": (2.0, 1, 3, 4)}])
    assert all(compare_prediction(replay, source).values())
    for update in (
        dict(fields=[{"issues": ["missing"]}]),
        dict(regions=[{"box": [2.001, 1, 3, 4]}]),
        dict(raw=[]),
        dict(model="wrong"),
        dict(device="gpu"),
    ):
        with pytest.raises(ValueError):
            compare_prediction(dict(replay, **update), source)


def test_protect_whole_components_and_official_barcode_when_photo_differs():
    from nutri.data.sources import product_hash
    from nutri.service.iteration import Protection

    def data(uid, component, **kw):
        return dict(
            uid=uid,
            product_group="id-" + uid,
            sha256=uid + "-raw",
            pixel_sha256=uid + "-pixel",
            duplicate_group=component,
            phash="0" * 16,
            **kw,
        )

    a = data("a", "one")
    rows = [dict(a, image_id="a", sanitized_sha256="sanitized")]
    members = [
        a,
        data("b", "one"),
        data("c", "two", quarantined=True),
        data("d", "two"),
        data("e", "three", audit_viewed=True),
        data("f", "four"),
    ]
    guard = Protection.from_inventory(rows, members, {product_hash("12345678")})
    other = dict(phash="f" * 16, pixel_sha256="new-pixels", sha256="new-file")
    guard.check(product_hash("id-f"), "new", "f-raw", other)
    for name in ["00000012345678", "id-a", "id-b", "id-c", "id-d", "id-e"]:
        with pytest.raises(ValueError):
            guard.check(product_hash(name), "new", "new", other)
    with pytest.raises(ValueError):
        guard.check(product_hash("new"), "new", "d-raw", other)
    with pytest.raises(ValueError):
        guard.check(product_hash("new"), "new", "different", dict(other, pixel_sha256="b-pixel"))
    with pytest.raises(ValueError):
        Protection.from_inventory(rows, members[1:], set())
    with pytest.raises(ValueError):
        Protection.from_inventory(rows, [dict(a, duplicate_group="other")], set())


def test_two_masks_and_two_names_cannot_duplicate_the_same_raw_photo(tmp_path, five):
    from test_feedback import event, prediction
    from test_iteration import make

    from nutri.data.inventory import describe

    q, it, _, body, snap = make(tmp_path, five)
    q.review(body["uid"], body)
    info = it.register(body["uid"], 2, "product-A", True)
    with Image.open(q.image_path(body["uid"])) as pic:
        pic.paste("black", (30, 30, 110, 110))
        buf = BytesIO()
        pic.save(buf, "PNG")
    data = buf.getvalue()
    assert (int(describe(data)["phash"], 16) ^ int(info["phash"], 16)).bit_count() > 6
    duplicate = q.record_prediction(
        data, prediction(), source="live_unverified", original_digest=snap["original_digest"]
    )
    uid = duplicate["image_sha256"]
    q.record_feedback(event(duplicate, 2))
    q.review(uid, dict(body, uid=uid, regions=[dict(r, image_id=uid) for r in body["regions"]]))
    with pytest.raises(ValueError):
        it.register(uid, 2, "second-name", True)
    assert len(it.registrations()) == 1


def test_snapshot_excludes_same_original_after_different_masks(tmp_path, five):
    from dataclasses import replace

    from test_snapshot import fixture

    from nutri.service.evolve import check_union

    r = fixture(tmp_path, five)
    old = replace(r, sample=replace(r.sample, usage="cold"), approval={"decision": "approved"})
    alt = replace(
        old,
        sample=replace(
            old.sample,
            usage="feedback",
            source_id="live-reviewed",
            image_id="other",
            product_group="group2",
            sanitized_sha256="f" * 64,
        ),
    )
    with pytest.raises(ValueError):
        check_union([old], [alt], False)


def test_registered_holdout_phash_is_checked_before_large_client_mask(tmp_path, five):
    from fastapi.testclient import TestClient
    from test_feedback import prediction
    from test_iteration import make

    from nutri.data.inventory import describe
    from nutri.service.api import make_app

    q, it, _, _, _ = make(tmp_path, five)
    buf = BytesIO()
    im = Image.new("RGB", (350, 250), "purple")
    im.paste("white", (5, 5, 175, 150))
    im.save(buf, "JPEG")
    raw = buf.getvalue()
    it.protected.phashes.add(int(describe(raw)["phash"], 16))
    url = "http://127.0.0.1:8811"
    with TestClient(
        make_app(q, lambda *args: prediction(), {}, blocked=set(), iterations=it), base_url=url
    ) as c:
        reply = c.post(
            "/api/recognize",
            files={"file": ("alt.jpg", raw)},
            data={"masks": "[[0,0,176,152]]"},
            headers={"Origin": url},
        )
    assert reply.status_code == 422 and len(q.recent()) == 1
