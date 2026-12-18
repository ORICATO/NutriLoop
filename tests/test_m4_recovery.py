"""An interruption after the last optimizer update must allow a no-update export."""

import math

import pytest


@pytest.mark.parametrize("steps", [540, 120])
def test_last_checkpoint_can_be_exported_without_an_extra_update(steps):
    from nutri.experiment.train import segment_end

    assert segment_end(steps, steps, math.inf, 50) == steps
    assert segment_end(steps, steps, 1200, 50) == steps
    with pytest.raises(ValueError):
        segment_end(steps + 1, steps, math.inf, 50)
    with pytest.raises(ValueError):
        segment_end(0, 0, math.inf, 50)
    with pytest.raises(TimeoutError):
        segment_end(steps, steps, 800, 50)


def test_first_backup_binds_the_manifest_and_yaml_to_the_original_code_archive(tmp_path):
    import json
    from zipfile import ZipFile

    from nutri.studio.client import digest
    from scripts.assets import sha
    from scripts.m4_archive import verify_sources

    config = b"checkpoint_interval: 50\n"
    archive = tmp_path / "code.zip"
    yaml_file = tmp_path / "training.yaml"
    data = tmp_path / "manifest.json"
    with ZipFile(archive, "w") as z:
        z.writestr("configs/experiment.yaml", config)
    yaml_file.write_bytes(config)
    body = {"ids": ["demo-01"], "scope": "training", "training_eligible": True}
    card = dict(
        dataset=digest(body),
        source={"sha256": sha(archive)},
        recipe={"checkpoint_interval": 50, "seed": 17, "mode": "evolution"},
    )
    meta = dict(body, version=card["dataset"])
    data.write_text(json.dumps(meta))
    verify_sources(data, archive, yaml_file, card)
    data.write_text(json.dumps(dict(meta, ids=["demo-02"])))
    with pytest.raises(ValueError):
        verify_sources(data, archive, yaml_file, card)
    data.write_text(json.dumps(meta))
    yaml_file.write_text("checkpoint_interval: 99\n")
    with pytest.raises(ValueError):
        verify_sources(data, archive, yaml_file, card)
    yaml_file.write_bytes(config)
    fake = dict(card, recipe=dict(card["recipe"], checkpoint_interval=70))
    with pytest.raises(ValueError):
        verify_sources(data, archive, yaml_file, fake)
    with pytest.raises(ValueError):
        verify_sources(data, archive, yaml_file, dict(card, source={"sha256": "different"}))
