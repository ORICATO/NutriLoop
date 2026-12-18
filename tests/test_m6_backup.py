"""Historical weight package integrity independent of the inference frameworks."""

import hashlib
import json
from zipfile import ZipFile

import pytest


def test_weight_export_rejects_new_photos_wrong_hashes_and_duplicate_basenames(tmp_path):
    from scripts.m6_backup import pack, verify

    a = tmp_path / "m.pt"
    a.write_bytes(b"state")
    h = hashlib.sha256(a.read_bytes()).hexdigest()
    out = tmp_path / "one.zip"
    allowed = {"weights/yolo11n.pt": (a, h)}
    with pytest.raises(ValueError):
        pack(out, {"../weights.pt": (a, h)})
    with pytest.raises(ValueError):
        pack(out, {"photo.jpg": (a, h)})
    with pytest.raises(ValueError):
        pack(out, {"weights/yolo11n.pt": (a, "wrong")})
    assert not out.exists()
    pack(out, allowed)
    pack(out, allowed)
    assert verify(out, {"weights/yolo11n.pt": h})["file_count"] == 1
    b = tmp_path / "other.zip"
    with ZipFile(b, "w") as f:
        f.writestr("weights/yolo11n.pt", b"changed")
        f.writestr("checksums.json", json.dumps({"weights/yolo11n.pt": h}))
    with pytest.raises(ValueError):
        verify(b, {"weights/yolo11n.pt": h})
    with ZipFile(b, "w") as f:
        f.writestr("weights/yolo11n.pt", b"state")
        f.writestr("extra.txt", b"unexpected")
        f.writestr("checksums.json", json.dumps({"weights/yolo11n.pt": h}))
    with pytest.raises(ValueError):
        verify(b, {"weights/yolo11n.pt": h})


def test_immutable_source_archive_and_model_card_agree():
    from nutri.experiment.rounds import read
    from scripts.assets import ROOT
    from scripts.m6_backup import validate

    row = read(ROOT / "evidence/m6/seal.json")["body"]["models"][0]
    receipt = read(ROOT / "evidence/m6/reproduction.json")
    assert row["model"] == receipt["original"]
    assert row["config"] == receipt["config"]
    for change in (
        dict(dataset="other"),
        dict(source_sha256="bad"),
        dict(config="bad"),
        dict(model="other"),
        dict(name="M0-s89"),
    ):
        with pytest.raises(ValueError):
            validate(dict(row, **change), receipt)
    validate(row, receipt)
