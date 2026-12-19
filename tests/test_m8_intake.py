"""Exercise roles and duplicate guards on generated inputs, never on actual user images."""

import hashlib
from io import BytesIO

import numpy as np
import pytest
from PIL import Image


def source(tmp_path):
    from nutri.data.sources import product_hash
    from nutri.service.iteration import Protection

    rng = np.random.default_rng(50)
    records = []
    for i in range(1, 9):
        pic = Image.fromarray(rng.integers(0, 255, (350, 350, 3), dtype=np.uint8))
        buf = BytesIO()
        exif = Image.Exif()
        exif[270] = "should not transfer"
        pic.save(buf, "JPEG", exif=exif)
        file = tmp_path / (str(i) + ".jpg")
        file.write_bytes(buf.getvalue())
        records.append(
            dict(
                id=f"P{i:02d}",
                group=product_hash("TEST-" + str(i)),
                group_source="owner_distinct",
                sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                conditions=["curve"],
                role="feedback_candidate"
                if i in (2, 7, 8)
                else "boundary"
                if i == 4
                else "external_check",
            )
        )
    return dict(
        schema=1,
        records=records,
        batch="supplement-01",
        set_before_inference=True,
        source="team_photo",
        consent="local_project_and_course_delivery",
    ), Protection(set(), set(), set())


def test_role_freeze_rejects_unknown_permission_reassignment_and_input_change(tmp_path):
    from scripts.m8_intake import load_intake, prepare

    plan, guard = source(tmp_path)
    root = tmp_path / "private"
    with pytest.raises(ValueError):
        prepare(tmp_path, root, dict(plan, consent=None), guard)
    data = prepare(tmp_path, root, plan, guard)
    assert prepare(tmp_path, root, plan, guard) == data
    assert load_intake(root, plan) == data
    rows = plan["records"]
    rows[0]["role"], rows[1]["role"] = rows[1]["role"], rows[0]["role"]
    with pytest.raises(ValueError):
        prepare(tmp_path, root, plan, guard)
    rows[0]["role"], rows[1]["role"] = rows[1]["role"], rows[0]["role"]
    (tmp_path / "1.jpg").write_bytes(b"unrelated")
    with pytest.raises(ValueError):
        prepare(tmp_path, root, plan, guard)


def test_prior_product_and_near_duplicate_cannot_enter_intake(tmp_path):
    from nutri.data.inventory import describe
    from scripts.m8_intake import prepare

    plan, guard = source(tmp_path)
    guard.products.add(plan["records"][1]["group"])
    with pytest.raises(ValueError):
        prepare(tmp_path, tmp_path / "a", plan, guard)
    guard.products.clear()
    guard.phashes.add(int(describe((tmp_path / "2.jpg").read_bytes())["phash"], 16) ^ 3)
    with pytest.raises(ValueError):
        prepare(tmp_path, tmp_path / "b", plan, guard)
    guard.phashes.clear()
    plan["records"][1]["group"] = plan["records"][2]["group"]
    with pytest.raises(ValueError):
        prepare(tmp_path, tmp_path / "c", plan, guard)


def test_external_check_is_inaccessible_to_scan_and_register(tmp_path):
    from nutri.data.inventory import describe
    from scripts.m8_intake import load_intake, prepare, supplements

    plan, guard = source(tmp_path)
    root = tmp_path / "private"
    data = prepare(tmp_path, root, plan, guard)
    gallery = supplements(root, plan, guard)
    assert set(gallery) == {"P02", "P04", "P07", "P08"}
    assert gallery["P04"]["source"] == "demo"
    assert gallery["P02"]["source"] == "live_unverified"
    for r in data["records"]:
        path = root / "media" / (r["id"] + ".png")
        assert not Image.open(path).getexif()
        if r["role"] != "feedback_candidate":
            with pytest.raises(ValueError):
                guard.check(
                    r["group"],
                    r["sanitized_sha256"],
                    r["sha256"],
                    describe(path.read_bytes()),
                )
    (root / "media/P03.png").write_bytes(b"changed")
    with pytest.raises(ValueError):
        load_intake(root, plan)


def test_phone_mpo_uses_only_the_primary_frame_and_preserves_origin(tmp_path):
    from fastapi.testclient import TestClient
    from test_feedback import prediction, queue_case

    from nutri.service.api import make_app

    raw = BytesIO()
    main = Image.new("RGB", (156, 120), "red")
    gain = Image.new("RGB", (80, 60), "blue")
    main.save(raw, "MPO", save_all=True, append_images=[gain])
    assert Image.open(BytesIO(raw.getvalue())).format == "MPO"

    class Model:
        model_id = "phone"
        deployment_id = "mock-gpu"

        def __call__(self, path, uid):
            with Image.open(path) as img:
                assert img.size == (156, 120) and img.format == "PNG"
                assert not img.getexif() and not img.info.get("mp")
                assert img.getpixel((75, 50))[0] > 200 and img.getpixel((2, 2)) == (
                    0,
                    0,
                    0,
                )
            return prediction()

    base = "http://127.0.0.1:8811"
    db, _ = queue_case(tmp_path)
    with TestClient(
        make_app(db, Model(), {}, blocked=set()),
        base_url=base,
        headers={"Origin": base},
    ) as c:
        r = c.post(
            "/api/recognize",
            files={"file": ("phone.jpg", raw.getvalue(), "image/jpeg")},
            data={"masks": "[[1,1,10,10]]"},
        )
        assert r.status_code == 200, r.text
        assert r.json()["original_digest"] == hashlib.sha256(raw.getvalue()).hexdigest()
