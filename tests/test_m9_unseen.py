from decimal import Decimal

import pytest


def metadata(i):
    return dict(
        uid=f"A{i:04d}",
        product_group=f"p{i}",
        duplicate_group=f"d{i}",
        pixel_sha256=f"pix{i}",
        sha256=f"file{i}",
        phash=f"{i:016x}",
        source_id="off-aws",
        quarantined=False,
        official_holdout=False,
        audit_viewed=False,
    )


def test_unseen_excludes_conflicts_votes_near_duplicates_and_official_restrictions():
    from scripts.m9_unseen import eligible

    previous = [metadata(0)]
    okay = dict(metadata(1), phash="ffff0000ffffffff")
    new = [okay, dict(metadata(2), phash="00000000ffff0000")]
    for delta in (
        dict(uid="A0000"),
        dict(product_group="p0"),
        dict(duplicate_group="d0"),
        dict(sha256="file0"),
        dict(pixel_sha256="pix0"),
        dict(phash="000000000000003f"),
        dict(official_holdout=True),
        dict(audit_viewed=True),
        dict(quarantined=True),
        dict(source_id="other"),
    ):
        other = dict(metadata(3), phash="00000000ffffffff")
        assert eligible([*new, {**other, **delta}], previous, {"A0002"}) == [okay]
    duplicate = dict(metadata(4), phash="ffff0000fffffff0")
    result = eligible([duplicate, okay], previous, set())
    assert len(result) == 1 and eligible([okay, duplicate], previous, set()) == result


def test_reference_parser_keeps_zeros_comparators_and_serving_basis():
    from scripts.m9_unseen import parse_line

    row = parse_line("1 0 S25g 312/4 2.5/4 0/0 14.3/5 ≤5/0")
    assert row["basis"] == "S25g" and row["turns"] == 0
    from scripts.m9_unseen import as_fields

    result = as_fields("A", row)
    assert len(result) == 5 and result[0].basis.kind == "serving" and result[0].basis.quantity == 25
    assert result[1].value == Decimal("2.5") and result[2].value == 0
    assert result[-1].operator == "≤" and result[-1].unit == "mg" and result[-1].nrv_percent == 0
    assert parse_line("2 skip blur") == dict(index=2, skip="blur")
    for bad in (
        "1 skip other",
        "0 skip crop",
        "1 6 G 1/1 2/1 3/0 1/0 2/1",
        "1 0 G 3/4 4/0",
        "1 0 G NaN/0 1/1 4/4 0/0 2/0",
        "1 0 S0g 1/0 1/1 4/4 0/0 2/0",
    ):
        with pytest.raises(ValueError):
            parse_line(bad)


def test_no_skipped_gap_or_replacement_after_target():
    from scripts.m9_unseen import readings

    text = "1 skip crop\n2 0 G 830/10 5.2/9 1.3/2 42/14 0/0"
    assert len(readings(text, 2, goal=1)) == 2
    for bad in [text.replace("2 0", "3 0"), text + "\n3 skip blur", text.replace("2 0", "1 0")]:
        with pytest.raises(ValueError):
            readings(bad, 5, goal=1)
    with pytest.raises(ValueError):
        readings(text, 6, goal=2)


def test_ocr_coverage_does_not_match_substrings_or_collapse_decimals():
    from scripts.m9_unseen import crosscheck, parse_line

    r = parse_line("1 0 G 780/9 5.2/9 0/0 42/14 5/0")
    missing = crosscheck(r, "每100克 780千焦9% 5.2克9% 0克0% 142克14% 15毫克0%")
    assert "42" in missing and "5" in missing and "5.2" not in missing
    assert not crosscheck(r, "每100克 780千焦9% 5.20克9% 0克0% 42克14% 5毫克0%")
