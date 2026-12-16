"""All clocks here are simulated. These tests do not initialize CUDA."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

CN = ZoneInfo("Asia/Shanghai")


def at(s):
    return datetime.fromisoformat(f"2026-12-17T{s}:00").replace(tzinfo=CN)


def test_cutoff_and_cannot_reuse_expired_window():
    from nutri.train.window import can_start, cutoff

    assert cutoff(at("10:00"), 6) == at("16:00")
    assert cutoff(at("10:00"), 8) == at("18:00")
    assert cutoff(at("18:00"), 8) == at("22:00")
    assert cutoff(at("15:00"), 8, at("17:30")) == at("17:30")
    assert can_start(at("08:00"), at("14:00"), 10)
    assert not can_start(at("21:50"), at("22:00"), 5)
    assert not can_start(at("23:00"), at("23:30"), 5)
    assert not can_start(at("20:00"), at("21:00"), 49)
    assert not can_start(at("20:00"), at("21:00") + timedelta(days=1), 10)
    assert not can_start(at("13:01"), at("13:00"), 1)
    assert not can_start(at("10:00"), at("20:00"), 1)


@pytest.mark.parametrize(
    "start,hours",
    [("06:10", 6), ("22:00", 1), ("23:10", 2), ("10:00", 0), ("08:00", 9), ("09:00", -1)],
)
def test_no_implicit_extension_or_overnight(start, hours):
    from nutri.train.window import cutoff

    with pytest.raises(ValueError):
        cutoff(at(start), hours)


def test_time_zone_uses_shanghai_including_utc_conversion():
    from nutri.train.window import cutoff

    assert cutoff(at("18:00").astimezone(ZoneInfo("UTC")), 6) == at("22:00")
    with pytest.raises(ValueError):
        cutoff(at("10:00").replace(tzinfo=None), 6)


def test_window_fails_closed_on_resume_or_clock_drift():
    from nutri.train.window import TrainingWindow

    w = TrainingWindow.open(at("09:00"), 6, 500.0, "boot-a")
    saved = w.as_dict()
    restored = TrainingWindow.from_dict(saved)
    assert restored.deadline == at("15:00")
    assert restored.remaining(at("10:00"), 4100.0, "boot-a") == 18000.0
    assert restored.remaining(at("10:00"), 510.0, "boot-a") == 0
    assert restored.remaining(at("09:00"), 4100.0, "boot-a") == 0
    assert restored.remaining(at("10:00"), 4100.0, "boot-b") == 0
    assert restored.remaining(at("09:00") + timedelta(days=1), 500.0, "boot-a") == 0
    assert restored.remaining(at("15:01"), 22160.0, "boot-a") == 0
    with pytest.raises(ValueError):
        TrainingWindow.from_dict({**saved, "deadline": at("15:01").isoformat()})
