"""Only explicit, audited media is allowed. Snapshot identities must fail closed."""

import pytest


def test_reject_unknown_or_protected_material_and_contact_sheet():
    from scripts.m7_select import media_permission, training_member

    def row(uid, usage="pool"):
        return dict(
            image_id=uid,
            usage=usage,
            source_id="off-aws",
            handoff="cc-by-sa-3.0-conditional",
            screened_by="01",
        )

    good = row("A007")
    assert media_permission(good)
    for r in (
        row("A2163", "demo"),
        row("A2053", "validation"),
        row("A6350"),
        row("A2811"),
        row("A2222", "test"),
        row("A2222", "timing"),
        dict(good, handoff="unknown"),
        dict(good, source_id="self"),
        dict(good, screened_by=None),
    ):
        assert not media_permission(r)
    for path in ("ocr/crops/A2811--a1.png", "images/A2811.png"):
        assert not training_member(path, {"A2811": False})
    for path in (
        "images/A0000.png",
        "../other.png",
        "cache.bmp",
        "local-auth.json",
        "ocr/crops/image.png",
    ):
        with pytest.raises(ValueError):
            training_member(path, {"A2811": False})
    assert training_member("images/A1234.png", {"A1234": True})
    assert training_member("ocr/crops/A1234--a1.png", {"A1234": True})


def test_runtime_metadata_must_not_authorize_attachments():
    from scripts.m7_select import provenance

    assert provenance("registry/models/key/dict.txt") == ("dictionary", "Apache-2.0")
    for k in (
        "evaluation/locked/abc/images/sample.png",
        "m7/private/local-auth.json",
        "m3/private/workbench/feedback/events.sqlite",
        "data/raw/private.jpg",
        "m6/private/formal/hash/predictions.json",
    ):
        with pytest.raises(ValueError):
            provenance(k)


def test_runtime_objects_deduplicate_without_mutating_sealed_parent(tmp_path):
    from scripts.bundle_contract import member

    a = dict(path="runtime/data/versions/one/images/1.png", sha256="a" * 64)
    b = dict(a, path="runtime/data/versions/two/images/1.png")
    assert member(a) == member(b) and member(a).startswith("payload/")
    assert member(dict(a, path="project/web/app.js")) == "web/app.js"


def test_png_inspection_checks_bytes_and_metadata_separately(tmp_path):
    from PIL import Image, PngImagePlugin

    from scripts.m7_select import check_png

    s = tmp_path / "a.png"
    im = Image.new("RGB", (120, 72), "green")
    im.save(s)
    check_png(s)
    info = PngImagePlugin.PngInfo()
    info.add_text("Comment", "not approved")
    im.save(s, pnginfo=info)
    with pytest.raises(ValueError):
        check_png(s)
    im.save(s)
    s.write_bytes(s.read_bytes()[:50])
    with pytest.raises((OSError, ValueError, SyntaxError)):
        check_png(s)
