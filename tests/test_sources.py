import hashlib
import io
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def test_official_blocklist_fetches_only_metadata_and_barcode_bytes():
    from nutri.data.reserved import barcode_only

    f = io.BytesIO()
    table = pa.Table.from_pylist(
        [{"image": b"x" * 4000, "meta": {"barcode": str(i), "answer": "never"}} for i in range(3)]
    )
    pq.write_table(table, f, compression=None, row_group_size=2, write_statistics=False)
    payload = f.getvalue()
    md = pq.read_metadata(io.BytesIO(payload))
    requests = []

    def fetch(start, end):
        requests.append((start, end))
        return payload[start : end + 1]

    keys = barcode_only(len(payload), fetch)
    assert keys == ["0", "1", "2"]
    for group in range(md.num_row_groups):
        for idx in range(md.row_group(group).num_columns):
            col = md.row_group(group).column(idx)
            if col.path_in_schema == "meta.barcode":
                continue
            a = col.dictionary_page_offset
            b = a + col.total_compressed_size
            assert not any(start < b and end >= a for start, end in requests)


def test_filters_recognize_chinese_but_do_not_use_a_barcode_as_language():
    from nutri.data.off import screen

    msg = screen("营养成分表 每 100 毫升 NRV% 能 量 120千焦 蛋白质 脂肪 碳水化合物 钠 20毫克")
    assert msg["signals"] == 5 and msg["candidate"] and msg["han"]
    assert not screen("6900123456789 made in China protein fat carbs sodium energy per 100 g")[
        "candidate"
    ]
    assert not screen("能量蛋白质脂肪碳水化合物钠")["candidate"]
    assert screen("每100公克 熱量 蛋白質 脂肪 碳水化合物 鈉 ５％")["candidate"]


def test_index_orders_unique_products_and_rejects_other_paths():
    from nutri.data.off import key_path, ordered

    raw = [
        "data/690/100/000/0001/2.json.gz",
        "data/690/100/000/0001/3.json.gz",
        "data/691/200/000/0002/2.json.gz",
        "data/555/100/000/0003/1.json.gz",
        "data/690/100/000/0001/2.400.jpg",
        "../not-an-off-key",
    ]
    assert len(ordered(raw)) == 2 and ordered(raw) == ordered(raw)
    with pytest.raises(ValueError):
        key_path(Path("."), "../tmp")
    assert key_path(Path("."), raw[0]).name == "690_100_000_0001_2.json.gz"


def test_geometric_conventions_and_low_quality_flags():
    from nutri.data.sources import layout_box, table_box

    assert table_box([0.1, 0.2, 0.5, 0.8], 100, 200) == (20, 20, 80, 100)
    assert layout_box([200, 100, 800, 500], 100, 200) == (20, 20, 80, 100)
    for bad in ([0, 0, 1.1, 1], [0.8, 0.2, 0.7, 0.5], [0, 0, 0, 0.1]):
        with pytest.raises(ValueError):
            table_box(bad, 100, 200)


def test_manifest_rejects_changed_objects(tmp_path):
    from nutri.data.off import checked_bytes

    path = tmp_path / "public.jpg"
    digest = hashlib.sha256(b"known").hexdigest()
    path.write_bytes(b"known")
    assert checked_bytes(path, digest) == b"known"
    path.write_bytes(b"altered")
    with pytest.raises(ValueError):
        checked_bytes(path, digest)


def test_context_and_repeated_headings_must_not_be_counted_as_human_acceptance():
    from nutri.data.off import screen

    s = "营养成分表 每100g NRV% 能量 蛋白质 脂肪 碳水化合物 钠"
    assert not screen(s)["priority"]
    assert screen("配料 牛奶 " + s)["priority"]
    assert not screen("配料 牛奶 " + s + s)["priority"]
    assert not screen("配料 牛奶 " + s.replace("NRV", ""))["priority"]
