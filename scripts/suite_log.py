"""Small pytest plugin loaded only by the explicit M1 acceptance command.

Keep item identities for both collection and execution. A passing subset, duplicate
reports or skipped cases must never masquerade as an entire acceptance run.
"""

import os
from pathlib import Path

from nutri.train.supervise import atomic_json

_passed: list[str] = []


def pytest_runtest_logreport(report):
    if report.when == "call" and report.passed and not hasattr(report, "wasxfail"):
        _passed.append(report.nodeid)


def pytest_sessionfinish(session, exitstatus):
    atomic_json(
        Path(os.environ["NUTRI_M1_TEST_LOG"]),
        {
            "selected": sorted(item.nodeid for item in session.items),
            "passed": sorted(_passed),
            "exit": int(exitstatus),
        },
    )
