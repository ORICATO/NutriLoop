import io

from PIL import Image


def test_pixel_identity_survives_reencoding_and_groups_share_quarantine():
    from nutri.data.inventory import describe, duplicates

    image = Image.new("RGB", (64, 32), "green")

    def encode(compress):
        f = io.BytesIO()
        image.save(f, format="PNG", compress_level=compress)
        return f.getvalue()

    one = describe(encode(0))
    two = describe(encode(9))
    assert one["sha256"] != two["sha256"] and one["pixel_sha256"] == two["pixel_sha256"]
    data = [
        dict(one, product_group="1", official_holdout=True),
        dict(two, product_group="2"),
        dict(two, product_group="2", pixel_sha256="xx", phash="ffffffffffffffff"),
    ]
    result = duplicates(data)
    assert result["connected_groups"] == 1 and all(r["quarantined"] for r in data)


def test_candidate_order_excludes_reserved_and_uses_independent_views():
    from nutri.data.inventory import preview

    def row(i, src="nutrition-table-detection", **kw):
        r = dict(
            source_id=src,
            product_group=str(i),
            duplicate_group=str(i),
            uid=str(i),
            quarantined=False,
            han=False,
        )
        r.update(kw)
        return r

    data = [row(i) for i in range(20)] + [
        row(i, "nutrient-detection-layout", han=i % 2 == 0) for i in range(20, 40)
    ]
    data[2]["quarantined"] = True
    assert len(preview(data)) == 20 and "2" not in preview(data)
    assert preview(data) == preview(list(reversed(data)))


def test_bad_geometry_cannot_be_turned_into_confirmed_training_data():
    from nutri.data.inventory import layout_summary

    row = dict(
        tokens=["钠", "20mg"],
        bboxes=[[5, 2, 80, 9], [80, 9, 80, 9]],
        ner_tags=[0, 1],
        meta={"checked": True},
    )
    result = layout_summary(row, ["O", "B-SODIUM_100G"])
    assert result["invalid_boxes"] == 1 and result["han"] and not result["reviewed"]
    assert result["nutrient_tags"] == 1
