"""Prevent repackaged copies of the published synthetic exercise from becoming live data."""

from __future__ import annotations

import json

from scripts.assets import ROOT, sha

_CONFIG = ROOT / "configs/m5-fixtures.json"
if sha(_CONFIG) != "bcee9337f76c6ddba4ed601f182a05bdd2fbb33e358a5748f960846ae0ce3a2b":
    raise ValueError("自检图排除清单与已归档版本不符")
_ROWS = json.loads(_CONFIG.read_text())
_BLOCKED = frozenset(x[k] for x in _ROWS for k in ("file", "png", "pixels"))
_SIMILAR = frozenset(int(x["phash"], 16) for x in _ROWS)


def reject_fixture(original, pixels, phash):
    """Test both exact identity and a 64-bit perceptual hash, before masking or registration."""
    if (
        original in _BLOCKED
        or pixels in _BLOCKED
        or any((int(phash, 16) ^ p).bit_count() <= 6 for p in _SIMILAR)
    ):
        raise ValueError("这张图片与隔离自检样图相同或高度相似，请使用真实新商品")
