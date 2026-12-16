"""Host and acceptance checks. The normal suite never opens a GPU window."""

import os
import socket
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("NUTRI_HOME", Path.home() / "nutri-loop"))


def test_isolated_environments_and_probe_files():
    from scripts.doctor import check_assets, check_envs

    envs = check_envs(HOME)
    assert set(envs) == {"web", "ls", "det", "rec"}
    assert all(v["ok"] for v in envs.values())
    assert all(v["verified"] for v in check_assets(HOME).values())


def test_port_in_use_is_reported_without_disrupting_service():
    from scripts.doctor import available

    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        assert not available(port)
        assert server.getsockname()[1] == port
    assert available(port)


def test_unapproved_probe_stays_off_before_loading_frameworks():
    from scripts.probe import probe

    with pytest.raises(PermissionError):
        probe("torch", device="gpu")


@pytest.mark.parametrize("framework", ["torch", "paddle"])
def test_real_cpu_update(framework):
    from scripts.doctor import run_probe

    r = run_probe(HOME, framework, device="cpu")
    assert r["framework"] == framework and r["device"] == "cpu"
    assert r["parameters_changed"] and r["reload_ok"]
    assert r["steps"] == 2 and r["resumed_step"] == 1 and r["optimizer_restored"]
    assert r["updated_tensors"] > 0 and r["finite"] and r["inference_max_abs_diff"] < 1e-5
    assert r["pretrained_tensors"] > 0 and r["loss"] > 0
    assert r["resumed_updated_tensors"] > 0
    assert r["save_s"] > 0 and r["restore_s"] > 0
    assert len(r["checkpoint_sha256"]) == 64


@pytest.mark.skipif(
    not os.environ.get("NUTRI_GPU_RECEIPT"), reason="先运行 doctor，再指定本轮 GPU 验收凭据"
)
def test_real_gpu_update():
    from scripts.doctor import validate_gpu_receipt

    path = Path(os.environ["NUTRI_GPU_RECEIPT"])
    results = validate_gpu_receipt(path)
    assert set(results) == {"torch", "paddle"}
    for r in results.values():
        assert r["device"] == "gpu" and r["parameters_changed"] and r["reload_ok"]
