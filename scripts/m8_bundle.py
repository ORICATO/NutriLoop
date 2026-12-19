"""Build an additive, source-and-metrics M8 supplement. Never overwrite M7.

No operational workspace, weights, API tokens or participant files are packed.
The offline HTML and static application assets are built separately and checked
against the exact summary files on this revision before packaging.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from scripts.m8_check import ROOT, check, sha

LABEL = "NutriLoop-M8"
PROOFS = {
    "backend",
    "controls",
    "exploration",
    "fallback",
    "fit",
    "groups",
    "independent",
    "intake",
    "realtime",
    "runtime",
    "trace",
    "validation",
    "final-software",
    "final-test-identities",
    "acceptance",
}
CONFIG = {
    "assets.json",
    "dev_cells.json",
    "experiment.yaml",
    "inspection.csv",
    "label.xml",
    "local.yaml",
    "m1-tests.txt",
    "m2-discussed.json",
    "m5-fixtures.json",
    "m8-intake.json",
}
PUBLIC = {
    "LICENSE",
    "THIRD_PARTY.md",
    ".gitattributes",
    "package-lock.json",
    "package.json",
    "vite.config.mjs",
    "pytest.ini",
}
ASSET = re.compile(
    r"(?:index|validation|groups|independent|controls|exploration|fallback|trace|fit)-[\w-]+\.(?:js|css)$"
)


def included(name):
    if any(ch in name for ch in "\\:") or any(
        k in ("", ".", "..", "private", "__pycache__") for k in name.split("/")
    ):
        return False
    path = PurePosixPath(name)
    top = path.parts[0]
    if len(path.parts) == 1:
        return name in PUBLIC or name.startswith("M8-") and name.endswith(".cmd")
    if top == "evidence":
        return (
            len(path.parts) == 3
            and path.parts[1] == "m8"
            and path.stem in PROOFS
            and path.suffix == ".json"
        )
    if top == "configs":
        return len(path.parts) == 2 and path.name in CONFIG
    if top == "docs":
        return (
            len(path.parts) == 2
            and path.name.startswith("M8-")
            and path.suffix == ".md"
        )
    return path.suffix in {
        "scripts": {".py", ".sh", ".mjs"},
        "tests": {".py", ".mjs"},
        "nutri": {".py"},
        "web": {".vue", ".html", ".mjs", ".txt", ".js", ".css"},
        "locks": {".txt"},
        "licenses": {".txt"},
    }.get(top, set())


def check_bytes(name, raw):
    txt = raw.decode("utf8")
    if name.endswith(".cmd"):
        check(
            "\r\n" in txt and "\n" not in txt.replace("\r\n", ""),
            "启动项需要 Windows 换行 " + name,
        )
    if name.startswith("evidence/"):
        check(isinstance(json.loads(txt), dict), "不是汇总内容")
        check(
            not re.search(
                r'"(?:token|password|auth|secret|api_key|regions|raw_text|correction|session_id|data_url)"\s*:|/home/|/mnt/|[A-Za-z]:[\\/]+Users[\\/]|data:image/',
                txt,
                re.I,
            ),
            "检测到未准许的内容 " + name,
        )


def signature(payload):
    return hashlib.sha256(payload).hexdigest()


def manifest(files, revision):
    return (
        json.dumps(
            dict(
                revision=revision,
                kind="course_source_and_anonymous_summaries",
                contains_weights=False,
                contains_personal_media=False,
                contains_locked_references=False,
                files={k: signature(v) for k, v in sorted(files.items())},
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    ).encode()


def make_zip(path, files, revision):
    check(
        len(files) == len({k.casefold() for k in files})
        and re.fullmatch("[0-9a-f]{40}", revision),
        "大小写冲突或提交编号不符",
    )
    with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED, compresslevel=8) as z:
        z.comment = revision.encode()
        for k, v in sorted(
            dict(files, **{"M8-MANIFEST.json": manifest(files, revision)}).items()
        ):
            check(
                "\\" not in k
                and ":" not in k
                and all(x not in ("", ".", "..") for x in k.split("/")),
                "文件名错误",
            )
            entry = zipfile.ZipInfo(LABEL + "/" + k, date_time=(2026, 12, 19, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = (0o100755 if k.endswith(".sh") else 0o100644) << 16
            z.writestr(entry, v)


def verify_zip(path, files):
    with zipfile.ZipFile(path) as archive:
        revision = archive.comment.decode()
        expected = dict(files, **{"M8-MANIFEST.json": manifest(files, revision)})
        check(
            len(archive.namelist()) == len(expected)
            and set(archive.namelist()) == {LABEL + "/" + k for k in expected}
            and archive.testzip() is None,
            "压缩包条目数目、名字或完整性错误",
        )
        for k, v in expected.items():
            check(archive.read(LABEL + "/" + k) == v, "包内文件变动 " + k)
    return revision


def source_tree():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    revision = git("rev-parse", "HEAD").decode().strip()
    check(
        not git("status", "--porcelain", "--untracked-files=no").strip(),
        "打包前需要保存到干净提交",
    )
    names = [
        n
        for n in git("ls-tree", "-r", "--name-only", "-z", revision)
        .decode()
        .split("\0")
        if n
    ]
    chosen = [n for n in names if included(n)]
    check(
        not [
            p
            for p in names
            if p.startswith(("scripts/", "nutri/", "tests/", "web/"))
            and p not in chosen
        ],
        "有未审查的源码路径",
    )
    result = {}
    # Only the Git index of approved first-party files is consulted. No directory walk through uploads.
    for root in ("root", "scripts", "nutri", "tests", "web", "other"):

        def category(path):
            if "/" not in path:
                return "root"
            first = path.split("/")[0]
            return first if first in {"scripts", "nutri", "tests", "web"} else "other"

        chunk = [n for n in chosen if category(n) == root]
        check(chunk, "缺源码分区")
        buf = git(
            "-c",
            "core.autocrlf=false",
            "archive",
            "--format=zip",
            revision,
            "--",
            *chunk,
        )
        with zipfile.ZipFile(io.BytesIO(buf)) as z:
            for n in chunk:
                info = z.getinfo(n)
                check((info.external_attr >> 16) & 0o170000 != 0o120000, "链接不能打包")
                raw = z.read(n)
                if n.endswith(".cmd"):
                    raw = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                check_bytes(n, raw)
                result[n] = raw
    return result, revision


def output_ready(src, full):
    compiled = ROOT / "outputs/m8/trial-frontend"
    entry = (compiled / "index.html").read_text(encoding="utf8")
    src["outputs/m8/desk/index.html"] = entry.encode()
    for f in sorted((compiled / "assets").iterdir()):
        check(
            f.is_file() and not f.is_symlink() and ASSET.fullmatch(f.name),
            "未预期的网页资源",
        )
        if f.name.startswith("index-"):
            check(f.name in entry, "未引用的入口资源")
        src["outputs/m8/desk/assets/" + f.name] = f.read_bytes()
    offline = (
        ROOT / "outputs/m8/offline" / ("NutriLoop-M8.html" if full else "preview.html")
    )
    src["整改验证.html"] = offline.read_bytes()
    if full:
        check(
            all("evidence/m8/" + name + ".json" in src for name in PROOFS),
            "校验或实验材料缺失",
        )
        check("docs/M8-逐项整改与操作说明.md" in src, "缺少操作说明")
        src["先读我.md"] = src["docs/M8-补充包使用说明.md"]


def build(release=False):
    src, rev = source_tree()
    output_ready(src, release)
    stage = ROOT / "outputs/m8/bundles" / rev[:12]
    stage.mkdir(exist_ok=True, parents=True)
    kind = "课程补充" if release else "核验预演"
    name = LABEL + "-" + kind + ".zip"
    with tempfile.TemporaryDirectory(dir=stage) as tmp:
        tmp = Path(tmp)
        dest = tmp / name
        make_zip(dest, src, rev)
        check(verify_zip(dest, src) == rev, "归档提交编号错误")
        with zipfile.ZipFile(dest) as archive:
            archive.extractall(tmp / "checked")
        check_root = tmp / "checked" / LABEL
        if release:
            subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "scripts/m8_check.py"],
                cwd=check_root,
                check=True,
            )
        else:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-X",
                    "utf8",
                    "-c",
                    "from scripts.m8_check import base_checks; base_checks()",
                ],
                cwd=check_root,
                check=True,
            )
        target = ROOT.parent / "提交包" / LABEL if release else stage
        check(
            not target.is_symlink() and target.resolve() == target.absolute(),
            "打包目标不是本机实际目录",
        )
        target.mkdir(exist_ok=True, parents=True)
        payloads = {name: dest.read_bytes()}
        if release:
            for k in ("先读我.md", "整改验证.html"):
                payloads[k] = src[k]
            payloads["SHA256SUMS.txt"] = "".join(
                signature(v) + "  " + k + "\n" for k, v in sorted(payloads.items())
            ).encode()
        for k, v in payloads.items():
            f = target / k
            check(
                not f.is_symlink() and (not f.exists() or sha(f) == signature(v)),
                "目标文件不同，保留旧版 " + k,
            )
        for k, v in payloads.items():
            f = target / k
            if not f.exists():
                with f.open("xb") as fp:
                    fp.write(v)
            check(sha(f) == signature(v), "落盘复核失败")
    verify_zip(target / name, src)
    print(
        "checked",
        rev,
        len(src) + 1,
        name,
        (target / name).stat().st_size,
        sha(target / name),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", action="store_true")
    build(p.parse_args().release)
