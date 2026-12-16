"""Read only Parquet metadata and GTIN column ranges to build an exclusion list."""

from __future__ import annotations

import hashlib
import io
import struct

import pyarrow.parquet as pq
import requests

from nutri.data.sources import product_hash
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, INDEX

# This file never downloads or decodes an evaluation image or label column.
META = [("val", 64168127, 123), ("test", 41310986, 199)]


def barcode_only(size, fetch):
    n, magic = struct.unpack("<I4s", fetch(size - 8, size - 1))
    if magic != b"PAR1" or not 0 < n < min(size - 12, 1048576):
        raise ValueError("无效索引")
    buf = io.BytesIO(b"PAR1")
    buf.seek(size - n - 8)
    buf.write(fetch(size - n - 8, size - 9))
    buf.write(struct.pack("<I4s", n, magic))
    meta = pq.read_metadata(buf)
    for idx in range(meta.num_row_groups):
        group = meta.row_group(idx)
        cols = [group.column(j) for j in range(group.num_columns)]
        (target,) = [c for c in cols if c.path_in_schema == "meta.barcode"]
        begin = (
            target.dictionary_page_offset if target.has_dictionary_page else target.data_page_offset
        )
        end = begin + target.total_compressed_size - 1
        if begin < 4 or end >= size - n - 8 or end - begin > 1000000:
            raise ValueError("拒绝异常列范围")
        buf.seek(begin)
        buf.write(fetch(begin, end))
    frame = pq.ParquetFile(buf).read(columns=["meta.barcode"])
    return [r["meta"]["barcode"] for r in frame.to_pylist()]


def blacklist():
    records = []
    blocked = set()
    for s, (split, size, n) in zip(INDEX["sources"], META, strict=True):
        path = f"data/{split}-00000-of-00001.parquet"
        url = f"https://huggingface.co/datasets/openfoodfacts/{s['name']}/resolve/{s['revision']}/{path}"
        byte_ranges = []

        def fetch(start, end):
            headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
            with requests.get(url, headers=headers, stream=True, timeout=30) as r:
                if (
                    r.status_code != 206
                    or r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
                ):
                    raise OSError(f"未提供所需列范围，拒绝下载整份文件，HTTP {r.status_code}")
                payload = r.raw.read(end - start + 1)
                if len(payload) != end - start + 1:
                    raise OSError("列读取不完整")
                byte_ranges.append([start, end, hashlib.sha256(payload).hexdigest()])
                return payload

        codes = barcode_only(size, fetch)
        if len(codes) != n:
            raise ValueError("保留商品计数错误")
        blocked.update(product_hash(c) for c in codes)
        records.append(
            dict(
                source=s["name"],
                revision=s["revision"],
                split=split,
                rows=n,
                columns=["meta.barcode"],
                byte_ranges=byte_ranges,
            )
        )
    return dict(sources=records, groups=len(blocked), blocked_sha256=sorted(blocked))


if __name__ == "__main__":
    data = blacklist()
    atomic_json(HOME / "audit/official-exclusions.json", data)
    print("Fetched only metadata and meta.barcode:", data["groups"], "excluded groups")
