import zipfile

import pytest


def test_allowed_files_cannot_include_private_material_or_untracked_media():
    from scripts.m8_bundle import included

    for path in [
        "nutri/fields/parse.py",
        "tests/test_m8_results.py",
        "M8-启动工作台.cmd",
        "configs/m8-intake.json",
        "web/Verification.vue",
        "evidence/m8/independent.json",
        "docs/M8-预登记.md",
        "LICENSE",
    ]:
        assert included(path)
    for path in [
        "evidence/m8/labels.json",
        "web/upload.jpg",
        "evidence/m8/object.png",
        "outputs/records.sqlite",
        "web/custom.tgz",
        "photos/a.jpeg",
        "docs/m2-examples/label-check.png",
        "evidence/m2/example/annotations.jsonl",
        "configs/local-auth.json",
        "scripts/.env",
        "data/test/n.png",
        "nutri/../m.py",
        "/web/script.js",
        "unrelated.ps1",
        "docs/notices.md",
        "evidence/m6/bootstrap.csv.gz",
        "outputs/m8/desk/index.html",
        "nutri/private/results.py",
        "web\\bad.js",
    ]:
        assert not included(path), path


def test_bundle_rejects_secret_material_and_command_files_with_bad_newlines():
    from scripts.m8_bundle import check_bytes

    check_bytes("M8-启动工作台.cmd", b"@echo off\r\nexit /b 0\r\n")
    for bad in [b"@echo off\nrun now\n", b"@echo off\r\nmixed\n"]:
        with pytest.raises(ValueError):
            check_bytes("M8-启动工作台.cmd", bad)
    for data in [
        b'{"token":"aabb"}',
        b'{"path":"C:/Users/user/P07.png"}',
        b'{"regions":[]}',
        b'{"img":"data:image/png;base64,AA="}',
        b'{"x":"/home/private/study.json"}',
    ]:
        with pytest.raises(ValueError):
            check_bytes("evidence/m8/independent.json", data)


def test_archive_cannot_substitute_hashes_or_add_undeclared_entries(tmp_path):
    from scripts.m8_bundle import make_zip, verify_zip

    p = tmp_path / "supplement.zip"
    files = {"LICENSE": b"accept", "docs/M8-Guide.md": b"offline docs"}
    make_zip(p, files, "1" * 40)
    verify_zip(p, files)
    with zipfile.ZipFile(p, "a") as z:
        z.writestr("NutriLoop-M8/private-photo.jpg", b"x")
    with pytest.raises(ValueError):
        verify_zip(p, files)
