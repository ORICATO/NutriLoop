from datetime import datetime, timedelta

from nutri.train.window import SHANGHAI, TrainingWindow


def test_supervised_probe_tolerates_small_wsl_sync_without_extra_time():
    start = datetime(2026, 12, 16, 23, 44, 25, tzinfo=SHANGHAI)
    w = TrainingWindow.check(start, 10, "boot")
    assert w.remaining(start - timedelta(milliseconds=57), 12, "boot") == 298
    assert w.remaining(start - timedelta(seconds=6), 12, "boot") == 0
    assert w.remaining(start + timedelta(seconds=299), 310, "boot") == 0
    assert w.remaining(start, 9, "boot") == 0
    assert w.remaining(start, 12, "other") == 0
    midnight = start.replace(hour=0, minute=0, second=0)
    assert (
        TrainingWindow.check(midnight, 10, "boot").remaining(
            midnight - timedelta(milliseconds=50), 10.02, "boot"
        )
        == 0
    )
    training = TrainingWindow.open(start.replace(hour=9), 6, 10, "boot")
    assert training.remaining(training.started - timedelta(milliseconds=1), 10.1, "boot") == 0
