import hashlib
import io
import tarfile

import pytest


def test_corrupt_checkpoint_is_not_accepted_and_repair_is_explicit(tmp_path):
    from scripts.assets import ensure, validate

    path = tmp_path / "model.pt"
    path.write_bytes(b"test")
    asset = {"path": "model.pt", "sha256": hashlib.sha256(b"good").hexdigest(), "size": 4}
    assert not validate(path, asset)
    with pytest.raises(ValueError, match="校验"):
        ensure(tmp_path, asset)
    assert path.read_bytes() == b"test"
    path.write_bytes(b"good")
    assert ensure(tmp_path, asset) == path


def test_only_official_training_shards():
    from scripts.assets import shards

    paths = [e["path"] for e in shards()]
    assert len(set(paths)) == 4
    assert all("/data/train-" in n and n.endswith(".parquet") for n in paths)


def test_source_extractor_rejects_traversal(tmp_path):
    from scripts.assets import extract_paddle

    src = tmp_path / "invalid.tar.gz"
    with tarfile.open(src, "w:gz") as t:
        item = tarfile.TarInfo("PaddleOCR-3.3.2/ppocr/../../../bad.py")
        item.size = 3
        t.addfile(item, io.BytesIO(b"bad"))
    with pytest.raises(ValueError):
        extract_paddle(src, tmp_path / "vendor")
    assert not (tmp_path / "bad.py").exists()
