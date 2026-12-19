"""Small synthetic package fixtures only. No test opens the M6 locked directory."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest


def example(tmp_path):
    from scripts.bundle_contract import Item

    files = []
    for path, kind, permit in [
        ("project/README.md", "source", "project"),
        ("runtime/models/demo/det.pt", "detector", "AGPL-3.0"),
        ("runtime/models/demo/rec.pdparams", "reader", "Apache-2.0"),
        ("runtime/models/demo/dict.txt", "dictionary", "Apache-2.0"),
    ]:
        src = tmp_path / Path(path).name
        src.write_bytes(("example file " + kind + "\n").encode())
        files.append(
            Item(path, src, hashlib.sha256(src.read_bytes()).hexdigest(), kind, permit, "fixture")
        )
    return files


@pytest.mark.parametrize(
    "bad",
    [
        "no_dictionary",
        "no_detector",
        "wrong_hash",
        "unknown",
        "missing_source",
        "token",
        "key",
        "url",
        "database",
        "private",
        "raw",
        "relative",
        "windows",
        "duplicate",
        "link",
    ],
)
def test_invalid_bundles_are_rejected_before_writing_anything(tmp_path, bad):
    from scripts.bundle_contract import validate
    from scripts.package import build_bundle

    files = example(tmp_path)
    if bad == "no_dictionary":
        files.pop()
    if bad == "no_detector":
        files.pop(1)
    if bad == "wrong_hash":
        files[1] = replace(files[1], sha256="f" * 64)
    if bad == "unknown":
        files[1] = replace(files[1], permit="pending")
    if bad == "missing_source":
        files[0] = replace(files[0], origin="")
    if bad in ("token", "key", "url"):
        source = files[0].src
        toy_value = "demo-" + "01234" * 5
        source.write_text(
            {
                "token": '{"token":"' + toy_value + '"}',
                "key": "Authorization: Bearer " + toy_value,
                "url": "https://test.invalid/media?access_token=" + toy_value,
            }[bad]
        )
        files[0] = replace(files[0], sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    if bad in ("database", "private", "raw", "relative", "windows"):
        path = {
            "database": "runtime/demo/label_studio.sqlite3",
            "private": "runtime/m3/private/workbench/feedback/images/photo.png",
            "raw": "runtime/data/raw/example.jpg",
            "relative": "project/../outside",
            "windows": "project/C:/secrets.txt",
        }[bad]
        files[0] = replace(files[0], path=path)
    if bad == "duplicate":
        files.append(replace(files[0], path="project/Readme.md"))
    if bad == "link":
        src = tmp_path / "alias"
        src.symlink_to(files[0].src)
        files[0] = replace(files[0], src=src)
    with pytest.raises(ValueError):
        validate(files)
    with pytest.raises(ValueError):
        build_bundle(files, destination=tmp_path / "bad.zip")
    assert not (tmp_path / "bad.zip").exists()


def test_correct_files_are_verified_by_content_and_identity(tmp_path):
    from scripts.bundle_contract import validate

    info = validate(example(tmp_path))
    assert info["required_files_present"] and info["hashes_verified"]
    assert not info["secrets_found"] and not info["private_uploads_included"]
    assert not info["files_without_distribution_clearance"]


def test_nested_code_archive_cannot_hide_an_unauthorized_file(tmp_path):
    import zipfile

    from scripts.bundle_contract import validate

    entries = example(tmp_path)
    src = tmp_path / "code.zip"
    with zipfile.ZipFile(src, "w") as file:
        file.writestr("scripts/x.py", "pass")
        file.writestr("local-auth.json", '{"password":"' + "01234" * 5 + '"}')
    entries.append(
        replace(
            entries[0],
            path="runtime/registry/code/1/code.zip",
            src=src,
            sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        )
    )
    with pytest.raises(ValueError):
        validate(entries)
