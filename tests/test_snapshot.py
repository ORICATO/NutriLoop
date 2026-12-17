from dataclasses import replace

import pytest
from PIL import Image


def fixture(tmp_path, five):
    from nutri.data.intake import ingest
    from nutri.data.snapshot import Reviewed
    from nutri.studio.codec import link_rows

    raw = tmp_path / "source.jpg"
    Image.new("RGB", (350, 250), "white").save(raw)
    sample = ingest(
        raw,
        dict(
            image_id="demo-01",
            product_group="001",
            source_id="fixture",
            revision="v1",
            source_split="development",
            language="zh",
            scope="package",
            handoff="local",
            usage="development",
        ),
        [],
        home=tmp_path,
    )
    return Reviewed(sample, tuple(link_rows(five)), None)


def test_ingest_rotation_metadata_and_masks(tmp_path):
    from nutri.data.intake import ingest, media_path

    picture = Image.new("RGB", (15, 30), "white")
    exif = Image.Exif()
    exif[274] = 6
    exif[270] = "do not retain"
    raw = tmp_path / "src.jpg"
    picture.save(raw, exif=exif)
    meta = dict(
        image_id="pic",
        product_group="001",
        source_id="fixture",
        revision="v1",
        source_split="train",
        language="zh",
        scope="package",
        handoff="local",
    )
    sample = ingest(raw, meta, [(0, 0, 6, 6)], home=tmp_path)
    assert (sample.width, sample.height) == (30, 15)
    with Image.open(media_path(tmp_path, sample)) as result:
        assert not result.getexif() and result.getpixel((3, 4)) == (0, 0, 0)
        assert result.getpixel((8, 7)) == (255, 255, 255)
    assert raw.read_bytes() == next((tmp_path / "data/raw").rglob("*.jpg")).read_bytes()
    assert sample == ingest(raw, meta, [(0, 0, 6, 6)], home=tmp_path)
    for mask in [(-1, 0, 5, 4), (1, 1, 1, 9), (3, 3, 44, 55)]:
        with pytest.raises(ValueError):
            ingest(raw, meta, [mask], home=tmp_path)
    with pytest.raises(ValueError):
        ingest(raw, dict(meta, image_id="../escape"), [], home=tmp_path)


def test_diagnostic_snapshot_has_auditable_training_formats(tmp_path, five):
    from nutri.data.snapshot import build_diagnostic, verify_snapshot

    record = fixture(tmp_path, five)
    snap = build_diagnostic([record], home=tmp_path)
    assert snap.root.is_relative_to(tmp_path / "audit")
    assert (snap.stats["boxes"], snap.stats["readable_texts"]) == (17, 16)
    labels = (snap.root / "labels/demo-01.txt").read_text().splitlines()
    assert len(labels) == 17 and sorted({int(l.split()[0]) for l in labels}) == [0, 1, 2, 3, 4]
    assert all(0 <= float(v) <= 1 for line in labels for v in line.split()[1:])
    ocr = (snap.root / "rec_train.txt").read_text().splitlines()
    assert len(ocr) == 16 and any(s.endswith("\t8.4 克") for s in ocr)
    assert all((snap.root / s.split("\t")[0]).is_file() for s in ocr)
    assert len((snap.root / "fields.jsonl").read_text().splitlines()) == 5
    assert not verify_snapshot(snap.root)["training_eligible"]
    assert build_diagnostic([record], home=tmp_path).version == snap.version
    (snap.root / "labels/demo-01.txt").write_text("wrong")
    with pytest.raises(ValueError):
        verify_snapshot(snap.root)
    with pytest.raises(ValueError):
        build_diagnostic([record], home=tmp_path)


def test_unreadable_crops_are_omitted(tmp_path, five):
    from nutri.data.snapshot import build_diagnostic

    item = fixture(tmp_path, five)
    rows = tuple(
        replace(r, text="", readability="unreadable") if r.region_id == "a2" else r
        for r in item.regions
    )
    snap = build_diagnostic([replace(item, regions=rows)], home=tmp_path)
    assert snap.stats["boxes"] == 17 and snap.stats["readable_texts"] == 15


@pytest.mark.parametrize(
    "issue",
    ["invalid_box", "row", "basis", "crop", "bad_id", "newline", "duplicate_id", "no_table"],
)
def test_invalid_snapshot_rejected(tmp_path, five, issue):
    from nutri.data.snapshot import build_diagnostic

    rec = fixture(tmp_path, five)
    rows = list(rec.regions)
    index = next(i for i, r in enumerate(rows) if r.region_id == "a2")
    change = {
        "invalid_box": dict(box=(3, 1, 360, 29)),
        "row": dict(row_id="missing"),
        "basis": dict(basis_id="missing"),
        "bad_id": dict(region_id="../a"),
        "newline": dict(text="ab\nline"),
        "duplicate_id": dict(region_id="a1"),
    }
    if issue in change:
        rows[index] = replace(rows[index], **change[issue])
    if issue == "no_table":
        rows = [r for r in rows if r.kind != "table"]
    if issue == "crop":
        rec = replace(rec, sample=replace(rec.sample, scope="crop"))
    with pytest.raises(ValueError):
        build_diagnostic([replace(rec, regions=tuple(rows))], home=tmp_path)


@pytest.mark.parametrize(
    "use", ["test", "validation", "timing", "demo", "development", "unassigned", "cold", "pool"]
)
def test_no_formal_snapshot_for_unreviewed_or_held_out(tmp_path, five, use):
    from nutri.data.snapshot import build_snapshot

    item = fixture(tmp_path, five)
    item = replace(item, sample=replace(item.sample, usage=use))
    with pytest.raises(ValueError):
        build_snapshot(None, [item], ["demo-01"], home=tmp_path)
