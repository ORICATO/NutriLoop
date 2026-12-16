"""An explicit active task may use the GPU. No tests here ever start a GPU process."""

import json
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest


def at(s):
    return datetime.fromisoformat(f"2026-12-16T{s}:00").replace(tzinfo=ZoneInfo("Asia/Shanghai"))


def test_foreground_check_is_short_and_never_crosses_midnight():
    from nutri.train.window import TrainingWindow, cutoff

    with pytest.raises(ValueError):
        cutoff(at("22:45"), 6)
    window = TrainingWindow.check(at("22:45"), 200, "boot")
    assert window.deadline == at("22:50")
    assert TrainingWindow.from_dict(window.as_dict()) == window
    assert window.remaining(at("22:49"), 440, "boot") == 60
    assert window.remaining(at("22:50"), 500, "boot") == 0
    assert window.mode == "check"
    with pytest.raises(ValueError):
        TrainingWindow.from_dict({**window.as_dict(), "deadline": at("23:00").isoformat()})
    with pytest.raises(ValueError):
        TrainingWindow.check(at("23:58"), 100, "boot")


def test_exclusive_controller_creates_receipt_and_closes_on_error(tmp_path, monkeypatch):
    from nutri.train.supervise import session

    class FixedClock:
        @staticmethod
        def now(tz):
            return at("10:00").astimezone(tz)

    monkeypatch.setattr("nutri.train.supervise.datetime", FixedClock)

    with pytest.raises(RuntimeError, match="failed"):
        with session(tmp_path):
            path = tmp_path / "audit/window.json"
            assert json.loads(path.read_text())["state"] == "active"
            with pytest.raises(BlockingIOError):
                with session(tmp_path):
                    pytest.fail("second session acquired the GPU")
            raise RuntimeError("failed")
    assert json.loads(path.read_text())["state"] == "failed"


def test_kills_only_own_unresponsive_process_on_deadline(tmp_path):
    from nutri.train.supervise import run

    start = time.monotonic()
    with pytest.raises(TimeoutError):
        run(
            [sys.executable, "-c", "import time; time.sleep(120)"],
            tmp_path / "timed.log",
            {},
            timeout=0.35,
        )
    assert time.monotonic() - start < 5


def test_cannot_pass_gpu_with_cpu_or_invalid_results(tmp_path):
    from scripts.doctor import validate_gpu_receipt

    path = tmp_path / "host.json"
    path.write_text(
        json.dumps({"device": "gpu", "probes": {"torch": {"device": "cpu"}, "paddle": {}}})
    )
    with pytest.raises(ValueError):
        validate_gpu_receipt(path)
