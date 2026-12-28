import pytest


def test_m9_desk_falls_back_to_existing_campus_and_course_builds(tmp_path):
    from scripts.m8_desk import web_assets

    with pytest.raises(ValueError):
        web_assets(tmp_path)
    for name in ("m8", "campus", "m9"):
        path = tmp_path / "outputs" / name / "desk"
        path.mkdir(parents=True)
        (path / "index.html").write_text("test")
        assert web_assets(tmp_path) == path
