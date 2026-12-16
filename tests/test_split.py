"""M1 anti-contamination checks. M2 will assign and seal the actual partitions."""

import pytest


def example(**overrides):
    return {
        "source_id": "a",
        "revision": "v1",
        "product_group": "6901234567892",
        "image_id": "5",
        "sha256": "1" * 64,
        "pixel_sha256": "2" * 64,
        "source_split": "train",
        "scope": "package",
        "is_crop": False,
        "license_url": "https://creativecommons.org/licenses/by-sa/3.0/",
        "label_origin": "machine",
        "reviewed": False,
        **overrides,
    }


def test_machine_text_is_only_a_hint():
    from nutri.data.sources import audit_source

    result = audit_source(
        "a", "v1", [example(), example(image_id="6", sha256="3" * 64, pixel_sha256="4" * 64)]
    )
    assert result["images"] == 2 and result["groups"] == 1
    assert result["approved_labels"] == 0 and result["scope"] == {"package": 2}


@pytest.mark.parametrize(
    "bad",
    [
        {"source_id": ""},
        {"revision": "other"},
        {"license_url": ""},
        {"product_group": ""},
        {"sha256": "bad"},
        {"source_split": "val"},
        {"source_split": "test"},
        {"scope": "package", "is_crop": True},
        {"label_origin": "machine", "reviewed": True},
    ],
)
def test_rejects_missing_rights_bad_provenance_and_unverified_labels(bad):
    from nutri.data.sources import audit_source

    with pytest.raises(ValueError):
        audit_source("a", "v1", [example(**bad)])


@pytest.mark.parametrize(
    "overlap",
    [
        {"product_group": "06901234567892", "source_id": "b", "image_id": "9"},
        {"sha256": "1" * 64},
        {"pixel_sha256": "2" * 64},
        {"scope": "crop", "is_crop": True, "parent_sha256": "1" * 64},
        {"scope": "crop", "is_crop": True, "parent_sha256": "a" * 64},
    ],
)
def test_renames_crops_other_views_and_cross_source_duplicates_are_blocked(overlap):
    from nutri.data.split import assert_disjoint

    left = example()
    right = example(product_group="6910000000008", sha256="5" * 64, pixel_sha256="6" * 64)
    right.update(overlap)
    if right.get("parent_sha256") == "a" * 64:
        left.update(scope="crop", is_crop=True, parent_sha256="a" * 64)
    with pytest.raises(ValueError):
        assert_disjoint({"train": [left], "test": [right]})


def test_audited_ids_and_official_holdouts_never_used_in_blind_evaluation():
    from nutri.data.split import assert_disjoint

    for use in ("test", "timing", "validation", "pool"):
        with pytest.raises(ValueError):
            assert_disjoint({use: [example(audit_viewed=True)]})
    with pytest.raises(ValueError):
        assert_disjoint({"train": [example(official_holdout=True)]})
    assert_disjoint(
        {
            "cold": [example(audit_viewed=True)],
            "test": [
                example(product_group="6910000000008", sha256="5" * 64, pixel_sha256="6" * 64)
            ],
        }
    )
