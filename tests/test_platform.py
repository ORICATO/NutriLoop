"""Only the local public health endpoint is used. No account or token needed."""


def test_studio_boot_and_shutdown_use_public_health_only():
    from scripts.assets import HOME
    from scripts.doctor import CFG, available
    from scripts.platform_check import studio_check

    port = CFG["ports"]["studio"]
    assert available(port)
    result = studio_check(HOME, port)
    assert result["ok"] and result["http"] == 200 and result["stopped"]
    assert available(port)


def test_framework_assets_are_pinned_down_to_dictionary_and_config():
    from scripts.assets import HOME
    from scripts.doctor import check_assets

    assets = check_assets(HOME)
    for name in ["ppocrv5_dict.txt", "PP-OCRv5_mobile_rec.yml"]:
        assert assets[name]["verified"] and assets[name]["sha256"] == assets[name]["expected"]
