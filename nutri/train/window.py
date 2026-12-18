"""Fail-closed, Shanghai-local GPU windows. Importing this module never loads a DL runtime."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

SHANGHAI = ZoneInfo("Asia/Shanghai")
RESERVE = 15


def local(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("需要有时区的本地时间")
    return dt.astimezone(SHANGHAI)


def cutoff(
    start_local: datetime, hours: float = 6, earlier_stop: datetime | None = None
) -> datetime:
    start = local(start_local)
    if not 8 <= start.hour < 22 or not 0 < hours <= 8 or not math.isfinite(hours):
        raise ValueError("仅允许白天开启窗口，每次最多 8 小时")
    stop = min(start + timedelta(hours=hours), datetime.combine(start.date(), time(22), SHANGHAI))
    if earlier_stop is not None:
        stop = min(stop, local(earlier_stop))
    if stop <= start:
        raise ValueError("窗口已经结束")
    return stop


def can_start(now: datetime, deadline: datetime, segment_minutes: float) -> bool:
    now, end = local(now), local(deadline)
    if not 8 <= now.hour < 22 or now.date() != end.date():
        return False
    if end > datetime.combine(now.date(), time(22), SHANGHAI):
        return False
    remain = (end - now).total_seconds() / 60
    return 0 < segment_minutes <= remain - RESERVE and remain <= 8 * 60


@dataclass(frozen=True)
class TrainingWindow:
    uid: str
    started: datetime
    hours: float
    deadline: datetime
    monotonic_start: float
    boot_id: str
    mode: str = "training"

    @classmethod
    def check(cls, start, mono, boot_id):
        """A supervised device check has a fixed five-minute budget, never overnight."""
        start = local(start)
        deadline = start + timedelta(minutes=5)
        if deadline.date() != start.date():
            raise ValueError("短测不得跨日")
        return cls(uuid.uuid4().hex, start, 5 / 60, deadline, mono, boot_id, "check")

    @classmethod
    def open(cls, start, hours, mono, boot_id, earlier_stop=None):
        return cls(
            uuid.uuid4().hex, local(start), hours, cutoff(start, hours, earlier_stop), mono, boot_id
        )

    def as_dict(self):
        return dict(
            uid=self.uid,
            started=self.started.isoformat(),
            hours=self.hours,
            deadline=self.deadline.isoformat(),
            monotonic_start=self.monotonic_start,
            boot_id=self.boot_id,
            mode=self.mode,
        )

    @classmethod
    def from_dict(cls, data):
        started = local(datetime.fromisoformat(data["started"]))
        deadline = local(datetime.fromisoformat(data["deadline"]))
        mode = data.get("mode", "training")
        if mode == "check":
            if data["hours"] != 5 / 60 or cls.check(started, 0, "").deadline != deadline:
                raise ValueError("短测期限无效")
        elif mode != "training" or not started < deadline <= cutoff(started, data["hours"]):
            raise ValueError("窗口无效或试图延长期限")
        return cls(
            data["uid"],
            started,
            data["hours"],
            deadline,
            data["monotonic_start"],
            data["boot_id"],
            mode,
        )

    def remaining(self, now, mono, boot_id):
        # Reboot, suspend/resume, or a wall-clock jump must never grant extra run time.
        wall = (local(now) - self.started).total_seconds()
        elapsed = mono - self.monotonic_start
        if (
            boot_id != self.boot_id
            or not math.isfinite(elapsed)
            or elapsed < 0
            or local(now).date() != self.started.date()
            # WSL may resync wall time slightly just after the guard opens.
            # Only a foreground check may use monotonic elapsed in that case.
            or (wall < 0 and self.mode != "check")
            or abs(elapsed - wall) > 5
        ):
            return 0.0
        return max(0.0, (self.deadline - self.started).total_seconds() - max(wall, elapsed))


@dataclass(frozen=True)
class ForegroundWindow:
    """A task-bound lease without a wall clock cutoff, checked by require_worker on each step."""

    uid: str
    started: datetime
    monotonic_start: float
    boot_id: str
    mode: str = "foreground"

    @classmethod
    def open(cls, start, mono, boot_id):
        if not math.isfinite(mono) or mono < 0 or not boot_id:
            raise ValueError("无效的前台任务环境")
        return cls(uuid.uuid4().hex, local(start), mono, boot_id)

    def as_dict(self):
        return dict(
            uid=self.uid,
            started=self.started.isoformat(),
            monotonic_start=self.monotonic_start,
            boot_id=self.boot_id,
            mode=self.mode,
        )

    @classmethod
    def from_dict(cls, data):
        value = cls(
            data["uid"],
            local(datetime.fromisoformat(data["started"])),
            data["monotonic_start"],
            data["boot_id"],
        )
        if (
            data != value.as_dict()
            or not value.boot_id
            or not value.uid
            or not math.isfinite(value.monotonic_start)
            or value.monotonic_start < 0
        ):
            raise ValueError("前台任务凭据无效")
        return value

    def remaining(self, now, mono, boot_id):
        if boot_id != self.boot_id or not math.isfinite(mono) or mono < self.monotonic_start:
            return 0.0
        return math.inf
