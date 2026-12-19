"""Pure standard-library checks shared by the Linux exporter and the extracted Windows ZIP.

Never infer permission from the existence of a file. Each object has one or more
explicit logical destinations and a source/licence entry. Original photos, the
operator's runtime state and the locked evaluation vault are never bundle inputs.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import unicodedata
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

ALLOWED = {
    "source": {"project", "AGPL-3.0", "Apache-2.0", "MIT", "ISC-MIT"},
    "config": {"project", "AGPL-3.0", "Apache-2.0"},
    "evidence": {"project", "CC-BY-SA-3.0"},
    "metadata": {"project", "CC-BY-SA-3.0"},
    "license": {"project", "AGPL-3.0", "Apache-2.0", "MIT", "ISC-MIT"},
    "detector": {"AGPL-3.0"},
    "reader": {"Apache-2.0"},
    "dictionary": {"Apache-2.0"},
    "demo": {"CC-BY-SA-3.0"},
    "training": {"CC-BY-SA-3.0"},
    "validation": {"CC-BY-SA-3.0"},
    "frontend": {"project", "AGPL-3.0"},
}
MANDATORY = {"source", "detector", "reader", "dictionary"}
EXCLUDED = {
    "node_modules",
    "__pycache__",
    ".git",
    ".superpowers",
    "raw",
    "originals",
    "credentials",
    "uploads",
    ".env",
    "sessions",
    "secrets",
    "evaluation",
    "locked",
    "cache",
    "feedback",
    "replays",
    "formal",
    "iterations",
    "venv",
    ".venv",
    "env",
    "local-instance",
    "studio-data",
}
BAD_SUFFIX = {
    ".sqlite",
    ".sqlite3",
    ".db",
    ".env",
    ".pem",
    ".pfx",
    ".key",
    ".exe",
    ".dll",
    ".so",
    ".bat",
    ".ps1",
    ".pkl",
    ".pickle",
    ".pyd",
    ".bin",
    ".pyc",
    ".log",
    ".parquet",
}
# Match actual literal credentials and signed URLs, not token variable names,
# generated request IDs, hashes, or environment variable references in the code.
SECRET = re.compile(
    rb"(?i)(?:-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"
    rb'|(?:authorization\s*[:=]\s*["'
    + b"'"
    + rb"]?\s*(?:token|basic|bearer)\s+)[a-z0-9._~+/=-]{8,}"
    rb'|[?&](?:access_token|token|signature|x-amz-signature|password)=[^\s&"<>]{5,}'
    rb"|https?://[^\s/@:]+:[^/\s@]+@"
    rb'|["'
    + b"'"
    + rb']?(?:access_token|refresh_token|api_key|secret_key|password|token|client_secret|private_key|authorization)["'
    + b"'"
    + rb']?\s*[:=]\s*["'
    + b"'"
    + rb'][a-z0-9._+@/!~=-]{8,}["'
    + b"'"
    + rb"]"
    rb"|(?:sk-[a-zA-Z0-9_-]{32,}|ghp_[\w]{30,}|AKIA[A-Z0-9]{16}))"
)


@dataclass(frozen=True)
class Item:
    path: str
    src: Path
    sha256: str
    kind: str
    permit: str
    origin: str

    def record(self):
        return dict(
            path=self.path,
            sha256=self.sha256,
            kind=self.kind,
            permit=self.permit,
            origin=self.origin,
            bytes=self.src.stat().st_size,
        )


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_path(value, *, nested=False):
    require(isinstance(value, str) and 0 < len(value) < 465, "缺少交付相对路径")
    p = PurePosixPath(value)
    require(
        not p.is_absolute()
        and not PureWindowsPath(value).drive
        and p.parts
        and "\\" not in value
        and ":" not in value
        and p.as_posix() == value
        and not any(
            k in ("", ".", "..")
            or k.rstrip(" .") != k
            or any(ord(c) < 32 or c in '<>"|?*' for c in k)
            or re.fullmatch(r"(?i)(?:com[1-9]|lpt[1-9]|con|aux|prn|nul)(?:\..*)?", k)
            for k in p.parts
        ),
        "非法归档路径 " + value,
    )
    if not nested:
        require(len(p.parts) >= 2 and p.parts[0] in {"runtime", "project"}, "未授权的目标范围")
    low = value.casefold()
    require(
        not {v.casefold() for v in p.parts} & EXCLUDED
        and p.suffix.casefold() not in BAD_SUFFIX
        and not any(
            s in low
            for s in (
                "local-auth",
                ".env.",
                "id_rsa",
                "-wal",
                "-shm",
                "cookies.",
                "private-key",
                "label_studio.sqlite",
                "instance.pid",
                "credentials.",
                "workspace-state",
                "handoff-secret",
            )
        ),
        "禁止转交私有文件 " + value,
    )
    if "private" in {part.casefold() for part in p.parts}:
        # Only these frozen metadata documents may retain their original sealed paths.
        require(
            bool(
                re.fullmatch(
                    r"runtime/m2/private/frozen/(?:parts/(?:cold|pool|demo|validation|timing|test)|manifest)\.json|runtime/m4/private/[0-9a-f]{64}/runtime\.json",
                    value,
                )
            ),
            "不可导出业务、平台或原始评估目录",
        )
    return unicodedata.normalize("NFC", value).casefold()


def scan_bytes(name, content, depth=0):
    require(depth <= 2, "归档嵌套过深")
    if content.startswith(b"PK\x03\x04"):
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            seen = set()
            require(sum(f.file_size for f in z.infolist()) < 130 * 1024**2, "嵌入代码包过大")
            for f in z.infolist():
                key = check_path(f.filename.rstrip("/"), nested=True)
                require(
                    key not in seen and (f.external_attr >> 16) & 0o170000 != 0o120000,
                    "归档含链接或重名",
                )
                seen.add(key)
                if not f.is_dir():
                    scan_bytes(f.filename, z.read(f), depth + 1)
        return
    if name.endswith(".gz"):
        with gzip.GzipFile(fileobj=io.BytesIO(content)) as f:
            plain = f.read(32 * 1024**2 + 1)
        require(len(plain) <= 32 * 1024**2, "压缩表异常")
        return scan_bytes(name[:-3], plain, depth + 1)
    require(not SECRET.search(content), "发现疑似明文凭据，拒绝打包 " + name)


def metadata(entries):
    seen = set()
    for row in entries:
        key = check_path(row["path"])
        require(key not in seen, "跨系统重名 " + row["path"])
        seen.add(key)
        require(
            row["kind"] in ALLOWED
            and row["permit"] in ALLOWED[row["kind"]]
            and isinstance(row["origin"], str)
            and row["origin"].strip()
            and not row["origin"].startswith(("/", ".."))
            and not SECRET.search(row["origin"].encode()),
            "来源或许可未确认 " + row["path"],
        )
        require(
            re.fullmatch("[a-f0-9]{64}", row["sha256"])
            and type(row["bytes"]) is int
            and (
                row["bytes"] > 0
                or row["bytes"] == 0
                and row["kind"] == "source"
                and row["path"].endswith((".py", ".typed"))
            ),
            "缺少有效摘要或文件大小",
        )
    require(MANDATORY <= {r["kind"] for r in entries}, "缺少源码、双模型或字典")


def scan_png(name, data):
    """Check PNG structure and ancillary metadata without searching compressed pixel bytes."""
    require(data.startswith(b"\x89PNG\r\n\x1a\n"), "不是有效 PNG " + name)
    pos = 8
    while pos + 12 <= len(data):
        length = int.from_bytes(data[pos : pos + 4], "big")
        kind = data[pos + 4 : pos + 8]
        end = pos + length + 12
        require(end <= len(data), "PNG 数据截断 " + name)
        if kind != b"IDAT":
            require(
                kind not in (b"tEXt", b"zTXt", b"iTXt", b"eXIf"), "PNG 附加信息未经许可 " + name
            )
            require(not SECRET.search(data[pos + 8 : end - 4]), "图片附加数据含疑似凭据")
        if kind == b"IEND":
            require(length == 0 and end == len(data), "PNG 尾部存在未核准数据")
            return
        pos = end
    raise ValueError("未找到 PNG 结尾 " + name)


def validate(allowlist):
    allowlist = list(allowlist)
    rows = []
    for entry in allowlist:
        src = Path(entry.src)
        require(
            src.is_file() and not src.is_symlink() and src.resolve() == src.absolute(),
            "文件缺失或包含链接 " + entry.path,
        )
        rows.append(entry.record())
    metadata(rows)
    # Only cryptographically pinned model files may skip the text scan. Neither a
    # source filename nor a caller-provided kind is sufficient proof of identity.
    pinned = {}
    for entry in allowlist:
        if entry.path == "project/evidence/m6/seal.json":
            content = entry.src.read_bytes()
            require(hashlib.sha256(content).hexdigest() == INDEX_SHA, "正式封存清单身份错误")
            pinned = json.loads(content)["body"]["hashes"]["home"]
    scanned = set()
    for e in allowlist:
        require(sha(e.src) == e.sha256, "原始内容与预定摘要不符 " + e.path)
        dest = PurePosixPath(e.path)
        if e.kind in {"detector", "reader"} and e.path.startswith("runtime/") and pinned:
            require(pinned.get(e.path[8:]) == e.sha256, "权重不在正式清单内")
            continue
        mode = dest.suffix.casefold()
        if (e.sha256, mode) in scanned:
            continue
        if mode == ".png":
            scan_png(e.path, e.src.read_bytes())
        else:
            scan_bytes(e.path, e.src.read_bytes())
        scanned.add((e.sha256, mode))
    return dict(
        required_files_present=True,
        hashes_verified=True,
        secrets_found=False,
        private_uploads_included=False,
        files_without_distribution_clearance=[],
        entries=rows,
    )


PIN = "ba8a54e3853342aa444a85bbde6677b15b563ec08b5f9c3bb2e71c487a0d0a40"
INDEX_SHA = "135326d73350ac714df6c827db2a06ea7de43e217869e99d06e7794f29a62b44"
REQUIRED = {
    "project/" + k
    for k in (
        "start.cmd",
        "stop.cmd",
        "verify.cmd",
        "replay.cmd",
        "retrain.cmd",
        "README.md",
        "LICENSE",
        "THIRD_PARTY.md",
        "docs/M7-闭环演示地图.html",
        "docs/M7-交付与答辩彩排.md",
        "scripts/lab.sh",
        "scripts/m7_check.py",
        "scripts/m7_launch.py",
        "scripts/m7_desk.py",
        "scripts/m7_replay.py",
        "scripts/m7_retrain.py",
        "scripts/audit_m7.py",
        "scripts/m7_restore.py",
        "scripts/m7_rehearsal.py",
        "scripts/m7_select.py",
        "scripts/audit_m6.py",
        "scripts/m6_ui_check.py",
        "scripts/package.py",
        "scripts/bundle_contract.py",
        "web/Main.vue",
        "outputs/desk/index.html",
        "licenses/PaddleOCR-Apache-2.0.txt",
        "licenses/Vue-MIT.txt",
        "licenses/Lucide-ISC-MIT.txt",
        "evidence/m3/milestone.json",
        "evidence/m3/timing-comparison.json",
        "evidence/m4/milestone.json",
        "evidence/m4/model-cards.json",
        "evidence/m4/files.json",
        "evidence/m5/selection.json",
        "evidence/m5/benchmark.json",
        "evidence/m5/switch.json",
        "evidence/m5/milestone.json",
        "evidence/m6/seal.json",
        "evidence/m6/ledger.json",
        "evidence/m6/index.html",
        "evidence/m7/human-review.json",
        "evidence/m7/rehearsal.json",
        "delivery/media.csv",
        "delivery/materials.json",
        "locks/web.txt",
        "locks/ls.txt",
        "locks/rec.txt",
        "locks/det.txt",
        "locks/handoff.txt",
    )
}
REQUIRED.update(
    {
        "runtime/m7/demo/A1866.png",
        "runtime/m7/demo/A4962.png",
        "runtime/m7/protection.json",
        "runtime/audit/m6/seal.json",
        "runtime/audit/m2/milestone.json",
        "runtime/audit/m3/milestone.json",
        "runtime/audit/m4/milestone.json",
    }
)


def member(item):
    # Map immutable runtime files to a content store; shared media occurs only once in the ZIP.
    if item["path"].startswith("project/"):
        return item["path"][8:]
    h = item["sha256"]
    return "payload/" + h[:2] + "/" + h


def check_catalog(entries):
    by = {r["path"]: r for r in entries}
    require(REQUIRED <= set(by), "缺少交付文件 " + str(sorted(REQUIRED - set(by))[:4]))
    require(
        by["project/evidence/m3/milestone.json"]["sha256"]
        == by["runtime/audit/m3/milestone.json"]["sha256"],
        "起始模型与 M3 验证依据不符",
    )
    require(
        by["project/evidence/m6/seal.json"]["sha256"]
        == by["runtime/audit/m6/seal.json"]["sha256"]
        == INDEX_SHA,
        "未绑定正式 M6 双份清单",
    )
    for k in by:
        if k.startswith("project/"):
            require(
                not k.startswith(("project/payload/", "project/DELIVERY.json")),
                "不允许覆盖物料清单",
            )
    return PIN


def validate_index(manifest):
    body = manifest["body"]
    rows = body["entries"]
    require(
        isinstance(rows, list)
        and body["schema"] == 1
        and body["package"] == "NutriLoop"
        and manifest["version"] == digest(body)
        and body["seal"] == PIN
        and re.fullmatch("[0-9a-f]{40}", body["commit"]),
        "清单版本、来源或摘要异常",
    )
    metadata(rows)
    check_catalog(rows)
    require(
        body["source_items"] == sum(r["path"].startswith("project/") for r in rows)
        and body["runtime_items"] == len(rows) - body["source_items"],
        "物料数量不符",
    )
    require(
        body["checks"]
        == dict(
            required_files_present=True,
            hashes_verified=True,
            secrets_found=False,
            private_uploads_included=False,
            files_without_distribution_clearance=[],
        ),
        "未通过导出审查",
    )
    unique = {}
    for row in rows:
        path = member(row)
        require(
            path not in unique
            or (unique[path]["sha256"], unique[path]["bytes"]) == (row["sha256"], row["bytes"]),
            "同一物件出现不一致记录",
        )
        unique[path] = row
    return unique


def verify_identity(manifest, seal, materials):
    catalog = {r["path"]: r for r in manifest["body"]["entries"]}
    require(seal["seal"] == digest(seal["body"]) == PIN, "测试协议身份错误")
    paths = seal["body"]["hashes"]
    for section, origin in (("home", "runtime"), ("project", "project")):
        for name, h in paths[section].items():
            require(
                catalog.get(origin + "/" + name, {}).get("sha256") == h,
                "封存文件缺失或不匹配 " + name,
            )
    require(len(seal["body"]["models"]) == 25, "历史模型不完整")
    require(
        materials["scope"] == "non_test_distribution"
        and materials["locked_media"] == 0
        and materials["test_answers"] == 0
        and materials["demo"] == 7
        and materials["full_cold_start"] == 30,
        "样本转交范围错误",
    )
    require(
        set(k[8:] for k in catalog if k.startswith("runtime/")) == set(materials["paths"]),
        "运行文件与逐项审核清单不符",
    )
    for path, h in materials["paths"].items():
        require(catalog["runtime/" + path]["sha256"] == h, "运行文件审核摘要不符")
    return True


def check_zip(path):
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read("NutriLoop/DELIVERY.json"))
        rows = validate_index(manifest)
        expected = {"NutriLoop/" + k for k in rows} | {"NutriLoop/DELIVERY.json"}
        require(
            len(z.infolist()) == len(expected)
            and set(z.namelist()) == expected
            and all((i.external_attr >> 16) & 0o170000 != 0o120000 for i in z.infolist()),
            "归档混入未清点的文件或链接",
        )
        for key, r in rows.items():
            name = "NutriLoop/" + key
            require(
                z.getinfo(name).file_size == r["bytes"]
                and hashlib.sha256(z.read(name)).hexdigest() == r["sha256"],
                "交付副本校验失败 " + key,
            )
        verify_identity(
            manifest,
            json.loads(z.read("NutriLoop/evidence/m6/seal.json")),
            json.loads(z.read("NutriLoop/delivery/materials.json")),
        )
    return manifest
