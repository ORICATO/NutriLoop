"""Build a portable, checksummed NutriLoop course archive using an explicit allowlist.

Call from the project root. No directory scan of the WSL runtime is permitted.
The development database, working user credentials and locked photos are never copied.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path

from scripts.bundle_contract import (
    check_catalog,
    check_zip,
    digest,
    member,
    require,
    sha,
    validate,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/m7/build"


def write_member(z, name, payload):
    # Fixed ZIP member time, platform and storage mode allow the same inputs to be repacked.
    info = zipfile.ZipInfo("NutriLoop/" + name, (2026, 12, 19, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    z.writestr(info, payload, compresslevel=3)


def build_bundle(allowlist, *, destination=None, commit=None):
    """All checks run before publishing. A failed or partial build cannot replace an older file."""
    selected = list(allowlist)
    checks = validate(selected)
    entries = sorted(checks.pop("entries"), key=lambda r: r["path"])
    fixed = check_catalog(entries)
    # The public one-argument API must bind to the revision already selected
    # when collecting the source. HEAD may change after that selection.
    sources = {
        r["origin"][4:]
        for r in entries
        if r["path"].startswith("project/") and r["origin"].startswith("git/")
    }
    require(
        len(sources) == 1 and re.fullmatch("[0-9a-f]{40}", next(iter(sources))),
        "项目材料必须来自同一个已固定的 Git 提交",
    )
    source = sources.pop()
    require(commit is None or commit == source, "指定的版本与交付源码不一致")
    commit = source
    body = dict(
        schema=1,
        package="NutriLoop",
        commit=commit,
        seal=fixed,
        checks=checks,
        entries=entries,
        source_items=sum(r["path"].startswith("project/") for r in entries),
        runtime_items=sum(r["path"].startswith("runtime/") for r in entries),
    )
    manifest = dict(body=body, version=digest(body))
    version = manifest["version"]
    target = Path(destination) if destination else OUT / ("NutriLoop-M7-" + version[:12] + ".zip")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        objects = {e.path: e for e in selected}
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            draft = Path(tmp) / "complete.zip"
            seen = set()
            with zipfile.ZipFile(draft, "w", allowZip64=True) as z:
                write_member(
                    z,
                    "DELIVERY.json",
                    (
                        json.dumps(
                            manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                        )
                        + "\n"
                    ).encode(),
                )
                for r in entries:
                    key = member(r)
                    if key in seen:
                        continue
                    seen.add(key)
                    write_member(z, key, objects[r["path"]].src.read_bytes())
            require(check_zip(draft) == manifest, "临时归档核对失败")
            require(not target.exists() and not target.is_symlink(), "已有目标，禁止覆盖")
            draft.rename(target)
    require(
        not target.is_symlink() and check_zip(target) == manifest, "归档不等于预期清单，已保留原包"
    )
    count = len({member(r) for r in entries})
    return dict(
        **checks,
        version=version,
        commit=commit,
        seal=fixed,
        archive=target.name,
        sha256=sha(target),
        bytes=target.stat().st_size,
        files=len(entries),
        physical_files=count + 1,
        project=body["source_items"],
        runtime=body["runtime_items"],
        deduplicated=len(entries) - count,
        locked_photos_included=False,
        locked_annotations_included=False,
        uploaded_content_included=False,
    )


def main():
    from nutri.train.supervise import atomic_json
    from scripts.assets import HOME
    from scripts.m7_select import collect

    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true", help="从现有清单复核本地输入，不写压缩包")
    args = p.parse_args()
    os.umask(0o077)
    OUT.mkdir(exist_ok=True, parents=True)
    (HOME / "audit/m7").mkdir(exist_ok=True, parents=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=HOME / "audit/m7") as t:
        items, commit = collect(HOME, Path(t))
        if args.verify:
            result = validate(items)
            records = result.pop("entries")
            result.update(commit=commit, files=len(records), seal=check_catalog(records))
            suffix = "verify"
        else:
            result = build_bundle(items, commit=commit)
            suffix = "bundle"
    atomic_json(OUT / (suffix + ".json"), result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
