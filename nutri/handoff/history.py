"""Local read-only audit view. Escape all free text, including reviewer comments."""

from __future__ import annotations

import json
from html import escape

from nutri.handoff.revisions import canonical

TAGS = {
    "table": "整表",
    "basis": "计量基准",
    "name": "名称",
    "amount": "含量",
    "reference_pct": "NRV%",
}


def format_cell(item):
    if not item:
        return "—"
    text = "不可读" if item["readability"] == "unreadable" else item["text"] or "整表"
    coords = ", ".join(f"{n:.6f}".rstrip("0").rstrip(".") or "0" for n in item["box"])
    return f"<b>{escape(text)}</b><small>{escape(coords)}</small>"


def history_page(book):
    """Use the two immutable adjacent revisions and cross-check the registered changes."""
    with book.db() as db:
        records = []
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='review_changes'"
        ).fetchone():
            records = db.execute("""
                SELECT c.*, a.operator, a.message, a.payload AS revised, a.result_sha AS revised_sha,
                       b.payload AS original, b.result_sha AS original_sha
                FROM review_changes c
                JOIN actions a ON a.uid=c.uid AND a.revision=c.rev
                JOIN actions b ON b.uid=c.uid AND b.revision=c.rev-1
                ORDER BY c.stamp DESC,c.uid
            """).fetchall()
    cards, changed, returned = [], 0, 0
    for row in records:
        uid = row["uid"]
        sample = book.jobs[uid][0]
        before = canonical(uid, sample, json.loads(row["original"]))
        after = canonical(uid, sample, json.loads(row["revised"]))
        diff = json.loads(row["diff"])
        if (
            row["original_sha"] != row["before_sha"]
            or row["revised_sha"] != row["after_sha"]
            or diff
            != {
                k: dict(before=before.get(k), after=after.get(k))
                for k in before.keys() | after.keys()
                if before.get(k) != after.get(k)
            }
        ):
            raise ValueError(f"{uid} 变更记录和历史版本不一致")
        changed += bool(diff)
        rejected = row["decision"] == "returned"
        returned += rejected
        title = "退回" if rejected else ("修正后通过" if diff else "原稿通过")
        rows = []
        for key in sorted(before.keys() | after.keys(), key=lambda k: (k not in diff, k)):
            kind = TAGS[(after.get(key) or before[key])["kind"]]
            mark = ' class="changed"' if key in diff else ""
            rows.append(
                f"<tr{mark}><td>{kind} · {escape(key)}</td><td>{format_cell(before.get(key))}</td><td>{format_cell(after.get(key))}</td></tr>"
            )
        original_author = (
            "AI 初标" if row["operator"] == "AI" else "成员 " + escape(row["operator"]) + " 初标"
        )
        cards.append(f"""<details><summary>{escape(uid)}　{title} · {len(diff)} 处改动　{original_author} → 成员 {escape(row["actor"])} 复核</summary>
            <p>合并于 {escape(row["stamp"][:19].replace("T", " "))}（北京时间）　版本 {row["rev"] - 1} → {row["rev"]}</p>
            <p>复核意见　{escape(row["message"] or "无")}</p>
            <table><thead><tr><th>区域</th><th>原稿</th><th>合并后</th></tr></thead><tbody>{"".join(rows)}</tbody></table></details>""")
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
    <meta name="viewport" content="width=device-width, initial-scale=1"><title>NutriLoop · 复核修改记录</title>
    <style>body{{margin:36px auto;padding:0 20px;max-width:980px;background:#f4f7f6;color:#203a3a;font:15px/1.7 "Microsoft YaHei",sans-serif}}h1{{font-size:25px}}h1,summary{{color:#096450}}small{{display:block;color:#567272}}
    table{{width:100%;border-collapse:collapse;table-layout:fixed}}td,th{{text-align:left;padding:8px;border-bottom:1px solid #dfe9e8}}details{{background:white;padding:13px 18px;margin:12px 0;border-radius:11px;overflow-wrap:anywhere}}summary{{cursor:pointer;font-weight:600}}.changed{{background:#fff2db}}</style>
    <h1>NutriLoop · 离线复核修改记录</h1>
    <p>合并 {len(cards)} 张　通过 {len(cards) - returned} 张　其中修正 {changed} 张　退回 {returned} 张</p>
    <p>仅供组长核对，含保留集标注，请勿分享。展开可看原稿和合并稿。浅橙色行表示修改，框坐标依次为左、上、右、下，单位为像素。</p>
    {"".join(cards) or "<p>尚未合并离线复核结果。这里不会显示发包前已通过的图片。</p>"}</html>"""
