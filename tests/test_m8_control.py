import pytest


def test_reused_pid_or_wrong_port_not_considered_a_service():
    from scripts.m8_control import owned

    m = dict(pid=21, start="1111", port=8864, root="/safe")
    p = dict(
        pid=21,
        start="1111",
        args=["python", "-m", "scripts.m8_study", ""],
        root="/safe",
    )
    assert owned(m, p, "study")
    assert not owned(m, p, "desk")
    assert not owned(m, None, "study")
    for change in (
        dict(start="1112"),
        dict(root="/other"),
        dict(args=["scripts.m8_desk"]),
        dict(pid=50),
    ):
        assert not owned(m, dict(p, **change), "study")
    assert not owned(dict(m, port=8841), p, "study")


def test_failed_or_running_work_never_stopped_by_ctl():
    from scripts.m8_control import require_idle

    for phase in ("building", "training", "validating"):
        with pytest.raises(ValueError):
            require_idle({"jobs": [{"state": phase}]})
    require_idle({"jobs": [{"state": "queued"}]})
    with pytest.raises(ValueError):
        require_idle({})
