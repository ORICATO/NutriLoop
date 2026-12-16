"""Bounded and replayable discovery in the public OFF AWS image catalogue.

Use only machine hints for locating potential examples. Never expose this OCR as gold.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import random
import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image

from nutri.data.sources import product_hash
from scripts.assets import HOME, ROOT, ensure

BASE = "https://openfoodfacts-images.s3.eu-west-3.amazonaws.com/"
INDEX_SHA = "7b9391b63eba5dabd0d14608065ae79484da225be9206f14785ff25551778247"
ORDER_SHA = "78a5e378ed0ac87faf437c71581a31bc72f76ba49d3c0c26248549660e5816bd"
DATA = HOME / "data/sources/off-aws"
LOCK = ROOT / "evidence/m1/objects.csv.gz"
LIMIT = 7200
PATTERN = re.compile(r"data/69\d/\d{3}/\d{3}/\d{4}/[234]\.(json\.gz|jpg)")
session_store = threading.local()


def product(key):
    return "".join(key.split("/")[1:-1])


def key_path(directory, key):
    if not PATTERN.fullmatch(key):
        raise ValueError("非本批商品原图或 OCR 对象")
    sub = "images" if key.endswith(".jpg") else "ocr"
    return directory / sub / key[5:].replace("/", "_")


def ordered(lines):
    keys = [
        k.strip()
        for k in lines
        if k.startswith("data/69")
        and PATTERN.fullmatch(k.strip())
        and k.strip().endswith(".json.gz")
    ]
    random.Random(17).shuffle(keys)
    # Exactly one view per GTIN. Prefix is only an efficiency heuristic.
    first = {}
    for k in keys:
        first.setdefault(product(k), k)
    return list(first.values())


def index_keys():
    index = ensure(
        HOME,
        dict(
            path="data/sources/off-aws/data_keys.gz",
            url=BASE + "data/data_keys.gz",
            size=68019125,
            sha256=INDEX_SHA,
        ),
    )
    with gzip.open(index, "rt") as f:
        keys = ordered(f)
    payload = ("\n".join(keys) + "\n").encode()
    if hashlib.sha256(payload).hexdigest() != ORDER_SHA:
        raise ValueError("商品顺序变动，不能替换 M1 记录")
    return keys[:LIMIT]


def screen(raw):
    text = re.sub(r"\s", "", unicodedata.normalize("NFKC", raw))
    n = sum(
        bool(re.search(s, text)) for s in ("能量|热量|熱量", "蛋白", "脂肪", "碳水|化合物", "钠|鈉")
    )
    # This is a triage hint for the *next* screening stage, not the feedback policy.
    context = bool(
        re.search(
            "配料|净含量|保质期|储存|生产|食品|贮存|地址|许可证|电话|日期|饮用方法|储藏|食用|标准代号|保存|厂家|制造|二维码|产地|注意事项|执行标准|贮藏|食用方法",
            text,
        )
    )
    multiple = len(re.findall("营养成分表|營養成分表|營養標示", text)) > 1 or (
        len(re.findall("蛋白质|蛋白質", text)) > 1 and text.count("碳水化合物") > 1
    )
    basis = bool(re.search("每100|每一百|每份", text))
    nrv = bool(re.search("NRV|参考值|營養素|參考值", text.upper()))
    candidate = n == 5 and ("每" in text or "100" in text) and "%" in text
    return dict(
        han=bool(re.search(r"[\u3400-\u9fff]", text)),
        signals=n,
        candidate=candidate,
        context_hint=context,
        multiple_hint=multiple,
        priority=candidate and basis and nrv and context and not multiple,
        basis_hint=basis,
        nrv_hint=nrv,
        title_hint=bool(re.search("营养成分|營養成分|營養標示", text)),
    )


def checked_bytes(path, digest):
    b = path.read_bytes()
    if hashlib.sha256(b).hexdigest() != digest:
        raise ValueError(f"文件摘要已变化 {path.name}")
    return b


def ocr_response(payload):
    return json.loads(gzip.decompress(payload)).get("responses", [{}])[0]


def ocr_signals(payload):
    return screen(ocr_response(payload).get("fullTextAnnotation", {}).get("text", ""))


def retrieve(key, expected="", *, online):
    path = key_path(DATA, key)
    if path.is_file():
        return checked_bytes(path, expected) if expected else path.read_bytes()
    if not online:
        raise FileNotFoundError(path)
    if not hasattr(session_store, "session"):
        session_store.session = requests.Session()
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with session_store.session.get(BASE + key, timeout=(10, 50), stream=True) as response:
                response.raise_for_status()
                buffer = io.BytesIO()
                for chunk in response.iter_content(chunk_size=1024 * 256):
                    buffer.write(chunk)
                    if buffer.tell() > 32 * 1024 * 1024:
                        raise ValueError("对象超过 32 MiB，需复核")
                data = buffer.getvalue()
            if expected and hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("远端对象变化，不能替换历史数据")
            if key.endswith(".jpg"):
                with Image.open(io.BytesIO(data)) as img:
                    if img.format != "JPEG":
                        raise ValueError("原图不是 JPEG")
                    img.verify()
            else:
                ocr_response(data)
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(path)
            return data
        except requests.RequestException as e:
            if (e.response is not None and e.response.status_code in (403, 404)) or attempt == 2:
                raise
            time.sleep(2**attempt)
    raise RuntimeError(key)


def read_lock(path=LOCK):
    with gzip.open(path, "rt", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != LIMIT or len({product(r["key"]) for r in rows}) != LIMIT:
        raise ValueError("清单缺行或重复商品")
    return rows


def scan(reserved, *, online=False, replay=True):
    """First scan writes to WSL audit only. Replay always enforces the frozen object hashes."""
    entries = read_lock() if replay else [dict(key=k) for k in index_keys()]

    def get(item):
        key = item["key"]
        row = dict(key=key, ocr="", image="", status="ok")
        if replay and item["status"] != "ok" and not item["ocr"]:
            return item
        try:
            text = retrieve(key, item.get("ocr", ""), online=online)
            row["ocr"] = hashlib.sha256(text).hexdigest()
            hints = ocr_signals(text)
            if product_hash(product(key)) in reserved:
                row["status"] = "official_holdout"
            elif hints["candidate"] and (not replay or item["image"]):
                raw = retrieve(
                    key.replace(".json.gz", ".jpg"), item.get("image", ""), online=online
                )
                row["image"] = hashlib.sha256(raw).hexdigest()
            elif replay and item["status"] != "ok":
                row["status"] = item["status"]
        except requests.HTTPError as e:
            if replay:
                raise
            row["status"] = str(e.response.status_code)
        except requests.RequestException as e:
            if replay:
                raise
            row["status"] = type(e).__name__
        if replay and row != item:
            raise ValueError(f"复查不一致 {key}")
        return row

    rows = []
    with ThreadPoolExecutor(4) as ex:
        for i, row in enumerate(ex.map(get, entries), 1):
            rows.append(row)
            if i % 600 == 0:
                print(f"{i} OCR, {sum(bool(r['image']) for r in rows)} images", flush=True)
    if not replay:
        out = HOME / "audit/objects.csv.gz"
        s = io.StringIO()
        w = csv.DictWriter(s, fieldnames=["key", "ocr", "image", "status"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        out.write_bytes(gzip.compress(s.getvalue().encode(), mtime=0))
    return rows


def main():
    import argparse
    from collections import Counter

    p = argparse.ArgumentParser()
    p.add_argument("--discover", action="store_true", help="从已校验的月度索引筛选，只写运行目录")
    p.add_argument("--online", action="store_true", help="缺失文件从官方图像库获取")
    args = p.parse_args()
    reserved_path = (
        HOME / "audit/official-exclusions.json"
        if args.discover
        else ROOT / "evidence/m1/official-exclusions.json"
    )
    blocked = set(json.loads(reserved_path.read_text())["blocked_sha256"])
    rows = scan(blocked, online=args.online, replay=not args.discover)
    print(Counter(r["status"] for r in rows), "photos", sum(bool(r["image"]) for r in rows))


if __name__ == "__main__":
    main()
