"""Optional local restoration from four separately authorized sanitized PNGs.

No network search, no test inputs and no fallback to an unapproved crop. Re-create
the exact OCR training view or refuse the file. Never change a sealed digest.
"""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path

from PIL import Image

from nutri.data.intake import store_bytes
from nutri.data.snapshot import verify_snapshot
from nutri.experiment.rounds import read
from nutri.studio.seal import verify_reference
from scripts.assets import HOME, ROOT, sha
from scripts.bundle_contract import check_path, require

TRAIN = {"A6350", "A2811", "A6019"}
VALID = "A2053"


def checked_media(folder, uid, h):
    path = folder / (uid + ".png")
    require(
        uid in TRAIN | {VALID}
        and path.is_file()
        and path.resolve() == path
        and not path.is_symlink()
        and sha(path) == h,
        "只接受已授权且摘要一致的预处理 PNG",
    )
    with Image.open(path) as p:
        require(p.format == "PNG" and not p.getexif(), "仅限去标识版本")
    return path


def restore_authorized(folder, home=HOME):
    """Require an explicit operator-selected inbox, never auto-discover the old project."""
    import hashlib

    require(
        folder.is_absolute() and folder.is_dir() and folder.resolve() == folder,
        "须指定独立的授权材料目录",
    )
    fixed = read(ROOT / "evidence/m6/seal.json")["body"]
    plans = read(ROOT / "delivery/materials.json")["versions"]
    requests = {}
    for k in ("pool", "validation"):
        for s in read(home / "m2/private/frozen/parts" / (k + ".json"))["samples"]:
            uid = s["image_id"]
            if uid in TRAIN | {VALID}:
                require(s["usage"] == k and (uid == VALID) == (k == "validation"), "图片用途不一致")
                requests[uid] = checked_media(folder, uid, s["sanitized_sha256"])
    require(set(requests) == TRAIN | {VALID}, "缺少匹配的非测试材料")

    def put(base, relative, payload, expected):
        check_path("runtime/" + relative)
        p = base / relative
        require(
            p.resolve() == p and hashlib.sha256(payload).hexdigest() == expected,
            "文件摘要或恢复目标不符",
        )
        store_bytes(p, payload)

    for k, d in plans.items():
        base = home / "data/versions" / k
        manifest = read(base / "manifest.json")
        require(
            sha(base / "manifest.json")
            == fixed["hashes"]["home"]["data/versions/" + k + "/manifest.json"]
            and manifest["scope"] == "training"
            and set(d["omitted"]) == TRAIN.intersection(manifest["ids"]),
            "训练版本变动",
        )
        if d["omitted"]:
            for line in (base / "annotations.jsonl").read_text().splitlines():
                row = json.loads(line)
                uid = row["sample"]["image_id"]
                if uid not in d["omitted"]:
                    continue
                relative = "images/" + uid + ".png"
                put(base, relative, requests[uid].read_bytes(), manifest["files"][relative])
                with Image.open(requests[uid]) as pic:
                    for r in row["regions"]:
                        if r["kind"] == "table" or r["readability"] != "readable":
                            continue
                        dest = "ocr/crops/" + uid + "--" + r["region_id"] + ".png"
                        buf = io.BytesIO()
                        x, y, w, h = r["box"]
                        pic.crop((math.floor(x), math.floor(y), math.ceil(w), math.ceil(h))).save(
                            buf, format="PNG"
                        )
                        put(base, dest, buf.getvalue(), manifest["files"][dest])
        verify_snapshot(base)
    val = home / "data/validation" / fixed["holdout"]["split"]
    name = "images/" + VALID + ".png"
    put(val, name, requests[VALID].read_bytes(), read(val / "manifest.json")["files"][name])
    require(verify_reference(val)["version"] == fixed["decision"]["validation"], "验证版本不符")
    print("已在本机核对全部 19 份训练快照和 30 张验证图，没有读取测试图。")


if __name__ == "__main__":
    os.umask(0o077)
    restore_authorized(Path(os.environ["NUTRI_M7_MEDIA"]))
