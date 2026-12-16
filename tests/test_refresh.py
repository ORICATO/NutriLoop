"""Verify dependencies on a first run with no pre-existing local inventory."""

from types import SimpleNamespace

import pytest


def test_fresh_m1_checks_inventory_before_using_images(monkeypatch, tmp_path):
    import scripts.verify_m1 as check

    calls = []

    class EndOfChecks(Exception):
        pass

    def dispatch(cmd, **kwargs):
        calls.append(cmd[2])
        if cmd[2] == "read-cells":
            assert "audit" in calls, "fresh machine has no inventory.json yet"
            raise EndOfChecks
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(check, "HOME", tmp_path)
    monkeypatch.setattr(check.subprocess, "run", dispatch)
    monkeypatch.setattr("sys.argv", ["verify_m1", "--refresh"])
    with pytest.raises(EndOfChecks):
        check.main()
    assert calls.count("doctor") == 1
