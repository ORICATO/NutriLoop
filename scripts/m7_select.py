"""Declarative exporter: only sealed identifiers and audited non-test media are selected."""

from __future__ import annotations

import csv
import json
import re
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image

from nutri.data.freeze import check_frozen, part, sample_from
from nutri.data.intake import media_path
from nutri.data.snapshot import verify_snapshot
from nutri.experiment.rounds import read
from nutri.service.iteration import Protection
from nutri.train.supervise import atomic_json
from scripts.assets import OCR_DIR, ROOT
from scripts.bundle_contract import INDEX_SHA, PIN, Item, require, sha

# Deliberately omit the *whole file* and all its crops. Altering the pixels would
# change the historical input and cannot silently be called a restoration.
HELD = {
    "A2163": "背景有旁人",
    "A2053": "屏幕顶部有位置提示",
    "A6350": "屏幕内有人像",
    "A2811": "手臂有可辨识图案",
    "A6019": "设备与时间水印",
}
OFF = "https://openfoodfacts-images.s3.eu-west-3.amazonaws.com/"
LICENSE = "CC-BY-SA-3.0"


def media_permission(row):
    return bool(
        row["source_id"] == "off-aws"
        and row["handoff"] == "cc-by-sa-3.0-conditional"
        and row.get("screened_by") in {"01", "02", "03"}
        and row["image_id"] not in HELD
        and row["usage"] in {"cold", "pool", "validation", "demo"}
    )


def training_member(name, allowed):
    if name in {"fields.jsonl", "annotations.jsonl", "rec_train.txt"}:
        return True
    if re.fullmatch("labels/A[0-9]{4,6}\\.txt", name):
        require(Path(name).stem in allowed, "未知标签图")
        return True
    if re.fullmatch(r"images/A\d{4,6}\.png|ocr/crops/A\d{4,6}--[\w-]+\.png", name):
        uid = Path(name).stem.split("--")[0]
        require(uid in allowed, "训练媒体不在已审核范围")
        return allowed[uid]
    raise ValueError("不明训练文件 " + name)


def provenance(name):
    """Type classification is used only after checking the pinned relative path list."""
    if name.startswith(("registry/models/", "registry/m5/variants/")):
        if name.endswith("/dict.txt"):
            return "dictionary", "Apache-2.0"
        if name.endswith("/det.onnx"):
            return "detector", "AGPL-3.0"
        if name.endswith("/rec.onnx"):
            return "reader", "Apache-2.0"
        if name.endswith(("/card.json", "/variant.json")):
            return "metadata", "project"
    if re.fullmatch(r"(?:runs/m3/[a-f0-9]{64}/det|weights)/yolo11n\.pt", name):
        return "detector", "AGPL-3.0"
    if re.fullmatch(
        r"runs/m3/[a-f0-9]{64}/rec/ppocrv5\.pdparams|weights/PP-OCRv5_mobile_rec_pretrained\.pdparams",
        name,
    ):
        return "reader", "Apache-2.0"
    if name.startswith("vendor/PaddleOCR-") and name.endswith((".txt", ".yml")):
        return ("dictionary" if name.endswith(".txt") else "config"), "Apache-2.0"
    if re.fullmatch(r"registry/code/[0-9a-f]{40}/code.zip", name):
        return "source", "AGPL-3.0"
    if re.fullmatch(
        r"(?:audit/m[2-6]/[\w-]+|m2/private/frozen/(?:manifest|parts/[a-z]+)|data/versions/[a-f0-9]{64}/manifest)\.json",
        name,
    ):
        return "metadata", "project"
    raise ValueError("没有本类文件的交付许可 " + name)


def add_project(items, cache):
    """A git archive (not the working directory) excludes credentials, user uploads and caches."""
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    clean = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT
    )
    require(not clean.strip(), "请先将本次交付代码和配置固定到干净的 Git 提交")
    arc = cache / "source.zip"
    subprocess.run(
        ["git", "archive", "--format=zip", "--output=" + str(arc), rev], cwd=ROOT, check=True
    )
    work = cache / "release"
    with zipfile.ZipFile(arc) as z:
        require(
            all(
                ".." not in Path(f.filename).parts
                and not Path(f.filename).is_absolute()
                and (f.external_attr >> 16) & 0o170000 != 0o120000
                for f in z.infolist()
            ),
            "源代码归档越界",
        )
        z.extractall(work)
    for path in sorted(work.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(work).as_posix()
        allowed = rel.split("/")[0] in {
            "nutri",
            "tests",
            "scripts",
            "configs",
            "docs",
            "locks",
            "web",
            "evidence",
            "licenses",
        }
        require(
            allowed
            or (
                "/" not in rel
                and (
                    rel.endswith((".md", ".cmd"))
                    or rel
                    in {
                        ".gitattributes",
                        ".gitignore",
                        "LICENSE",
                        "package.json",
                        "package-lock.json",
                        "pytest.ini",
                        "vite.config.mjs",
                    }
                )
            ),
            "未知源码文件 " + rel,
        )
        if path.suffix.lower() in {".jpg", ".png", ".jpeg", ".webp"}:
            require(
                rel
                in {
                    "docs/m2-examples/label-check.png",
                    "docs/m2-examples/review-check.png",
                    "evidence/m5/fixture.png",
                },
                "未授权的源码插图",
            )
        kind, permit = "source", "AGPL-3.0"
        if rel.startswith("evidence/"):
            kind, permit = "evidence", "project"
        if rel.startswith("licenses/") or rel == "LICENSE":
            kind = "license"
            permit = (
                "AGPL-3.0"
                if rel == "LICENSE"
                else "Apache-2.0"
                if "Paddle" in rel
                else "MIT"
                if "Vue" in rel
                else "ISC-MIT"
            )
        items.append(Item("project/" + rel, path, sha(path), kind, permit, "git/" + rev))
    from scripts.m7_check import desk_ready

    dist = ROOT / "outputs/desk"
    require(desk_ready(dist), "请先运行 npm ci 和 npm run build 生成当前工作台")
    # Ship just the hashed assets referenced by Vite. Do not traverse outputs.
    page = dist / "index.html"
    urls = re.findall(r'(?:src|href)=["\'](/assets/[\w.-]+\.(?:js|css))["\']', page.read_text())
    for p in [page, *[dist / u[1:] for u in urls]]:
        items.append(
            Item(
                "project/" + p.relative_to(ROOT).as_posix(),
                p,
                sha(p),
                "frontend",
                "AGPL-3.0",
                "Vue + Lucide / " + rev,
            )
        )
    return rev


def check_png(path):
    # Pillow needs an untouched file pointer for PNG.verify(). getexif() can
    # consume the stream, so perform both checks on independent handles.
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        require(
            im.format == "PNG"
            and not im.getexif()
            and not {"exif", "xml", "xmp", "comment", "description"} & {k.lower() for k in im.info},
            "图像含未审核元数据",
        )


def origin_csv(path, media, source, missing):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        w = csv.writer(handle, lineterminator="\n")
        w.writerow(
            [
                "uid",
                "role",
                "source",
                "author",
                "url",
                "version",
                "original_sha256",
                "sanitized_sha256",
                "turns_ccw",
                "masks",
                "license",
                "license_url",
                "changes",
                "disposition",
            ]
        )
        for uid, r in sorted(media.items()):
            original = source[uid]
            require(
                original["source_id"] == "off-aws"
                and original["sha256"] == r["sha256"]
                and original["url"].startswith(OFF)
                and original["revision"] == r["revision"],
                "源图身份不符",
            )
            w.writerow(
                [
                    uid,
                    r["usage"],
                    "Open Food Facts Images",
                    "Open Food Facts contributors",
                    original["url"],
                    r["revision"],
                    r["sha256"],
                    r["sanitized_sha256"],
                    r["turns"],
                    json.dumps(r["masks"]),
                    LICENSE,
                    "https://creativecommons.org/licenses/by-sa/3.0/",
                    "转正、去 EXIF、PNG 编码；训练视图按表内文字框裁剪",
                    "保留本机 / " + missing[uid] if uid in missing else "随附处理后副本",
                ]
            )


def collect(home, cache):
    from nutri.release.catalog import confirm_anchor
    from nutri.release.replay import authorize
    from scripts.audit_m6 import audit
    from scripts.audit_m7 import audit as check_rehearsal

    items = []
    rev = add_project(items, cache)
    require(sha(ROOT / "evidence/m6/seal.json") == INDEX_SHA, "封存清单改变")
    # This verifies registered hashes only and does not read the test reference directory.
    body = authorize(home, "M0-s17", PIN)
    confirm_anchor(home, body, PIN)
    audit(ROOT / "evidence/m6")
    check_rehearsal(read(ROOT / "evidence/m7/rehearsal.json"))
    frozen = home / "m2/private/frozen"
    meta = check_frozen(frozen, verify_files=False)
    require(meta["version"] == body["holdout"]["split"], "分区摘要不同")
    files = {}

    def put(rel, kind, license, origin, h=None, src=None):
        src = src or home / rel
        require(
            src.is_file() and not src.is_symlink() and src.resolve() == src,
            "不允许缺件、链接或外部来源 " + rel,
        )
        e = Item("runtime/" + rel, src, h or sha(src), kind, license, origin)
        if rel in files:
            require(files[rel].sha256 == e.sha256, "同一目标重复引用不同文件")
        else:
            files[rel] = e

    for rel, h in body["hashes"]["home"].items():
        kind, license = provenance(rel)
        put(rel, kind, license, "M6/seal", h)
    put("audit/m6/seal.json", "metadata", "project", "M6/seal", INDEX_SHA)
    # Native selection needs the M3 incumbent even on CPU. The public receipt
    # names that exact model without exporting an operator's workspace.
    put(
        "audit/m3/milestone.json",
        "metadata",
        "project",
        "M3/public",
        src=ROOT / "evidence/m3/milestone.json",
    )
    for rel in (
        "audit/m2/milestone.json",
        "audit/m3/baseline-models.json",
        "audit/m3/baseline-validation.json",
        "audit/m4/milestone.json",
        "m4/private/" + meta["version"] + "/runtime.json",
    ):
        put(rel, "metadata", "project", "historical receipt")
    # Until each original source has been reviewed, no files from a previous service are included.
    records = read(ROOT / "evidence/m4/model-cards.json")
    versions = {}
    for card in records:
        pin = "runs/m3/" + card["binding"] + "/"
        if not card["round"]:
            put(pin + "spec.json", "metadata", "project", "R0 specification")
        for filename, key in (("metrics", "metrics_sha256"), ("predictions", "predictions_sha256")):
            put(
                pin + "validation/" + filename + ".json",
                "metadata",
                "project",
                "M4/validation",
                card[key],
            )
        versions[card["dataset"]] = card["training"]
    selected = {
        r["image_id"]: r for k in ("cold", "pool", "validation", "demo") for r in part(frozen, k)
    }
    seen = set()
    audits = {}
    counts = Counter()
    used = {}
    for version, stats in sorted(versions.items()):
        dataset = home / "data/versions" / version
        view = verify_snapshot(dataset)
        require(
            view["scope"] == "training"
            and view["training_eligible"]
            and view["stats"] == stats
            and len(view["ids"]) == len(set(view["ids"])) == stats["images"],
            "训练材料的版本或容量错误",
        )
        allowed = {}
        for u in view["ids"]:
            r = selected[u]
            require(r["usage"] in {"cold", "pool"} and r["source_id"] == "off-aws", "训练来源越界")
            used[u] = r
            allowed[u] = media_permission(r)
            require(
                view["files"]["images/" + u + ".png"] == r["sanitized_sha256"],
                "快照与原图摘要不一致",
            )
        audits[version] = dict(
            images=len(allowed), omitted=sorted(u for u in allowed if not allowed[u])
        )
        for name, h in view["files"].items():
            if not training_member(name, allowed):
                continue
            if name.endswith(".png") and h not in seen:
                check_png(dataset / name)
                seen.add(h)
                counts["images" if name.startswith("images/") else "crops"] += 1
            put(
                "data/versions/" + version + "/" + name,
                "training",
                LICENSE,
                "OFF/approved snapshot",
                h,
            )

    # Validation images are treated like training photos for permission purposes but are not training inputs.
    folder = home / "data/validation" / meta["version"]
    from nutri.studio.seal import verify_reference

    val = verify_reference(folder)
    require(
        val["role"] == "validation" and val["version"] == body["decision"]["validation"],
        "验证引用错误",
    )
    put(str(folder.relative_to(home)) + "/manifest.json", "metadata", "project", "validation index")
    for name, h in val["files"].items():
        if name.startswith("images/"):
            u = Path(name).stem
            r = selected[u]
            require(r["usage"] == "validation" and h == r["sanitized_sha256"], "验证图身份异常")
            used[u] = r
            if not media_permission(r):
                continue
            check_png(folder / name)
            counts["validation"] += 1
        else:
            require(name in ("annotations.jsonl", "fields.jsonl"), "未知验证材料")
        put(
            (folder / name).relative_to(home).as_posix(), "validation", LICENSE, "OFF/validation", h
        )
    for r in part(frozen, "demo"):
        u = r["image_id"]
        used[u] = r
        if not media_permission(r):
            continue
        path = media_path(frozen / "demo", sample_from(r))
        check_png(path)
        put("m7/demo/" + u + ".png", "demo", LICENSE, "OFF/" + u, r["sanitized_sha256"], path)
        counts["demo"] += 1
    require(
        len(used) == 180
        and set(HELD) <= set(used)
        and all(media_permission(r) == (k not in HELD) for k, r in used.items()),
        "未核准新的媒体范围",
    )
    require(
        counts["demo"] == 7 and counts["validation"] == 29 and counts["images"] == 139,
        "图片准入范围与核对记录不同",
    )
    require(
        len(versions) == 19 and audits[body["models"][0]["dataset"]] == dict(images=30, omitted=[]),
        "代表性历史基线不完整",
    )
    # Protect every reserved barcode and perceptual fingerprint without shipping
    # the entire discovery inventory or a browser-accessible test image.
    exclusion = Protection.frozen(home)
    guard = cache / "protection.json"
    atomic_json(
        guard,
        dict(
            products=sorted(exclusion.products),
            digests=sorted(exclusion.digests),
            phashes=sorted(exclusion.phashes),
        ),
    )
    put("m7/protection.json", "metadata", "project", "derived exclusion hashes", src=guard)
    vendor = home / "vendor" / OCR_DIR
    for path in sorted((vendor / "ppocr").rglob("*.py")):
        put(path.relative_to(home).as_posix(), "source", "Apache-2.0", "PaddleOCR 3.3.2")
    put(
        (vendor / "LICENSE").relative_to(home).as_posix(),
        "license",
        "Apache-2.0",
        "PaddleOCR 3.3.2",
    )
    detector_source(items, home)
    materials = cache / "materials.json"
    atomic_json(
        materials,
        dict(
            scope="non_test_distribution",
            locked_media=0,
            test_answers=0,
            raw_uploads=0,
            full_cold_start=30,
            demo=counts["demo"],
            selected=180,
            source="Open Food Facts Images",
            license=LICENSE,
            validation=counts["validation"],
            training_images=counts["images"],
            text_crops=counts["crops"],
            versions=audits,
            excluded=HELD,
            paths={k: files[k].sha256 for k in sorted(files)},
        ),
    )
    csvfile = cache / "media.csv"
    inventory = {r["uid"]: r for r in read(home / "audit/inventory.json")}
    origin_csv(csvfile, used, inventory, HELD)
    for name, path in (("materials.json", materials), ("media.csv", csvfile)):
        items.append(
            Item(
                "project/delivery/" + name,
                path,
                sha(path),
                "metadata",
                LICENSE,
                "OFF / manual review M7",
            )
        )
    items.extend(files.values())
    print(
        "Authorized non-test media",
        dict(counts),
        "training versions",
        len(audits),
        "complete",
        sum(not r["omitted"] for r in audits.values()),
        flush=True,
    )
    return items, rev


def detector_source(items, home):
    """Ship the exact installed Ultralytics source/config files matching the pinned distribution."""
    import base64

    package = home / "env/det/lib/python3.12/site-packages"
    root = package / "ultralytics"
    release = package / "ultralytics-8.4.171.dist-info"
    require(
        (release / "licenses/LICENSE").read_bytes() == (ROOT / "LICENSE").read_bytes(),
        "YOLO 许可文件不符",
    )
    with (release / "RECORD").open(newline="") as f:
        entries = {r[0]: r[1] for r in csv.reader(f)}
    allowed = {".py", ".yaml", ".sh", ".html", ".typed"}
    count = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix not in allowed:
            continue
        name = p.relative_to(package).as_posix()
        h = sha(p)
        require(
            entries.get(name)
            == "sha256=" + base64.urlsafe_b64encode(bytes.fromhex(h)).decode().rstrip("="),
            "官方 YOLO 源码与安装记录不同 " + name,
        )
        # Omit empty package markers only if the archive implementation cannot restore them.
        items.append(
            Item(
                "project/third_party/ultralytics-8.4.171/" + name,
                p,
                h,
                "source",
                "AGPL-3.0",
                "Ultralytics 8.4.171",
            )
        )
        count += 1
    require(count >= 350, "缺少对应的 YOLO 源码")
