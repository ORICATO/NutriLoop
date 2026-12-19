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


def test_stop_unwinds_the_service_context_after_uvicorn_reraises_the_signal(
    tmp_path, monkeypatch
):
    """An unhandled SIGTERM kills Python before local_studio's finally runs."""
    import json
    import subprocess
    import sys
    import time
    from pathlib import Path

    from scripts import m8_control as ctrl

    marker = tmp_path / "closed"
    ready = tmp_path / "ready"
    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys,time,signal\nfrom pathlib import Path\n"
            "from uvicorn import Server,Config\n"
            "server=Server(Config(None))\n"
            "try:\n"
            "    with server.capture_signals():\n"
            "        Path(sys.argv[1]).touch()\n"
            "        while not server.should_exit: time.sleep(.01)\n"
            "finally:\n"
            "    Path(sys.argv[2]).touch()\n",
            str(ready),
            str(marker),
        ],
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(300):
            if ready.exists():
                break
            time.sleep(0.02)
        assert ready.exists()
        state = dict(pid=child.pid, root="synthetic", start="1", port=8864)
        (tmp_path / "study.json").write_text(json.dumps(state))
        monkeypatch.setattr(ctrl, "ROOT", Path("synthetic"))
        monkeypatch.setattr(ctrl, "ROOT8", tmp_path)
        monkeypatch.setattr(ctrl, "free", lambda port: True)

        def owned(pid):
            assert pid == child.pid
            return (
                dict(state, args=["scripts.m8_study"]) if child.poll() is None else None
            )

        monkeypatch.setattr(ctrl, "process", owned)
        ctrl.control("study", "stop")
        assert marker.exists() and not (tmp_path / "study.json").exists()
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=5)
