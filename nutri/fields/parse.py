"""Conservative association of a single nutrition table, one amount column and one NRV."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from decimal import Decimal

from nutri.fields.types import NUTRIENTS, Basis, Field, Region

NAMES = {
    "能量": "energy",
    "熱量": "energy",
    "热量": "energy",
    "蛋白质": "protein",
    "蛋白質": "protein",
    "脂肪": "fat",
    "碳水化合物": "carbohydrate",
    "钠": "sodium",
    "鈉": "sodium",
}
ALLOWED = {
    "energy": {"kJ", "kcal"},
    "protein": {"g"},
    "fat": {"g"},
    "carbohydrate": {"g"},
    "sodium": {"mg"},
}
UNITS = {
    "千焦": "kJ",
    "千焦耳": "kJ",
    "kj": "kJ",
    "千卡": "kcal",
    "kcal": "kcal",
    "大卡": "kcal",
    "克": "g",
    "g": "g",
    "毫克": "mg",
    "mg": "mg",
    "毫升": "mL",
    "ml": "mL",
    "公克": "g",
    "毫公升": "mL",
}
NUMBER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
AMOUNT = re.compile(rf"([=<>≤≥]?)({NUMBER})([^()0-9.%<>≤≥,]+)(?:\(([^()]+)\))?")
HEADER = re.compile(
    r"每(份)?(?:\(?)([0-9]+(?:\.[0-9]+)?)(克|公克|g|毫升|ml)(?:\((g|ml|克|公克|毫升)\))?\)?", re.I
)


def compact(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def separated_digits(text):
    # Check before removing spaces. Full-width numerals may otherwise merge into a
    # plausible but wrong tenfold amount, serving weight, or reference percentage.
    return bool(re.search(r"[0-9]\s+[0-9]", unicodedata.normalize("NFKC", text)))


def parse_basis(text):
    if separated_digits(text):
        return None
    t = compact(text)
    if t == "每份":
        return Basis("serving", None, None)
    # Some packages place the serving weight next to the title, e.g. 每份：30克.
    if t.startswith("每份:"):
        t = "每份" + t[3:]
    # Normalize only the numeric basis for comparison. The region keeps its printed wording.
    t = re.sub(r"^每(?:一)?百(?=克|毫升|公克|g|ml)", "每100", t, flags=re.I)
    if t.count("(") != t.count(")"):
        return None
    m = HEADER.fullmatch(t)
    if not m:
        return None
    serving, n, u, repeated = m.groups()
    unit = UNITS[u.lower()]
    quantity = Decimal(n)
    if repeated and UNITS[repeated.lower()] != unit:
        return None
    if quantity <= 0 or (not serving and quantity != 100):
        return None
    return Basis("serving" if serving else "per100", quantity, unit)


def parse_amount(text):
    # A missing decimal point or OCR split inside a number must not become a larger value.
    if separated_digits(text):
        return None
    m = AMOUNT.fullmatch(compact(text))
    if not m:
        return None
    op, num, u, repeated = m.groups()
    # A bilingual label may print the same unit twice, e.g. 千焦/kJ.
    # A ratio, a different physical unit or an empty suffix stays unresolved.
    if "/" in u:
        if repeated or u.count("/") != 1:
            return None
        u, repeated = u.split("/")
        if not repeated:
            return None
    unit = UNITS.get(u.lower())
    if not unit or (repeated and UNITS.get(repeated.lower()) != unit):
        return None
    return op or "=", Decimal(num.replace(",", "")), unit


def in_table(box, table):
    x0, y0, x1, y1 = table.box
    return x0 <= box.x <= x1 and y0 <= box.y <= y1


def same_line(name, cell):
    overlap = min(name.box[3], cell.box[3]) - max(name.box[1], cell.box[1])
    return overlap >= 0.45 * min(name.height, cell.height) and abs(name.y - cell.y) <= 0.6 * max(
        name.height, cell.height
    )


def associate(names, regions, kind):
    """Use both row centres and overlap. Never break an ambiguous tie by input order."""
    cells = [r for r in regions if r.kind == kind]
    candidates = {n.region_id: [c for c in cells if same_line(n, c)] for n in names}
    usage = Counter(c.region_id for matches in candidates.values() for c in matches)
    matches = {}
    for key, options in candidates.items():
        if not options:
            matches[key] = (None, "missing")
        elif len(options) > 1 or usage[options[0].region_id] > 1:
            matches[key] = (None, "review")
        else:
            matches[key] = (
                options[0],
                "ok" if options[0].readability == "readable" else "unreadable",
            )
    return matches


def parse(regions: list[Region]) -> list[Field]:
    """Return one decision per core nutrient. Evidence IDs never substitute for geometry."""
    if len({r.image_id for r in regions}) > 1 or len({r.region_id for r in regions}) != len(
        regions
    ):
        raise ValueError("一次只能提交一张图的唯一证据框")
    image = regions[0].image_id if regions else ""
    tables = [r for r in regions if r.kind == "table"]
    if len(tables) != 1:
        return [Field(image, key, status="review", issues=("table_count",)) for key in NUTRIENTS]
    table = tables[0]
    inside = [r for r in regions if r.kind != "table" and in_table(r, table)]
    headers = [r for r in inside if r.kind == "basis"]
    header = headers[0] if len(headers) == 1 else None
    basis = parse_basis(header.text) if header and header.readability == "readable" else None
    names = [r for r in inside if r.kind == "name"]
    amounts = associate(names, inside, "amount")
    refs = associate(names, inside, "reference_pct")
    items = []
    for key in NUTRIENTS:
        hits = [n for n in names if NAMES.get(compact(n.text)) == key]
        if len(hits) != 1:
            items.append(
                Field(
                    image,
                    key,
                    basis,
                    status="review" if hits else "missing",
                    issues=("duplicate_name" if hits else "missing_name",),
                )
            )
            continue
        name = hits[0]
        cell, status = amounts[name.region_id]
        pct, refstatus = refs[name.region_id]
        found = {"table": table, "name": name, "amount": cell, "basis": header, "reference": pct}
        evidence = {k: r.region_id for k, r in found.items() if r is not None}
        raw = {k: r.text for k, r in found.items() if r is not None and k != "table"}
        conf = {
            f"{k}_{typ}": value
            for k, r in found.items()
            if r
            for typ, value in (("detection", r.detection_confidence), ("ocr", r.ocr_confidence))
            if value is not None
        }
        issues = []
        if status != "ok":
            issues.append("amount_" + status)
        if not basis or not header or header.y >= name.y:
            issues.append("invalid_basis")
        if name.readability != "readable" or table.readability != "readable":
            status = "unreadable"
            issues.append("unreadable_region")
        if header and any(
            r and r.basis_id and r.basis_id != header.region_id for r in (name, cell)
        ):
            issues.append("basis_conflict")
        if cell and header:
            if cell.x <= name.x or abs(cell.x - header.x) > 0.6 * max(cell.width, header.width):
                issues.append("amount_column")
        # A missing name-row ID cannot override explicit contradictions elsewhere.
        row_ids = {r.row_id for r in (name, cell, pct) if r and r.row_id}
        if len(row_ids) > 1:
            issues.append("row_conflict")
            refstatus = "review"
        op = value = unit = None
        if status == "ok" and cell:
            parsed = parse_amount(cell.text)
            if parsed is None:
                issues.append("unknown_amount")
            else:
                op, value, unit = parsed
                if unit not in ALLOWED[key]:
                    issues.append("wrong_unit")
        if issues and status == "ok":
            status = "review"

        # Percentages are independent of the primary value. Missing NRV must never
        # fill an amount slot and values over 100 percent are valid printed text.
        nrv = None
        if refstatus == "ok" and pct:
            m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)%", compact(pct.text))
            if (
                not m
                or not header
                or not basis
                or header.y >= name.y
                or table.readability != "readable"
                or name.readability != "readable"
                or (name.basis_id and name.basis_id != header.region_id)
                or separated_digits(pct.text)
                or pct.x <= max(name.x, header.x, cell.x if cell else 0)
                or (pct.basis_id and pct.basis_id != header.region_id)
                or (name.row_id and pct.row_id and pct.row_id != name.row_id)
            ):
                refstatus = "review"
            else:
                nrv = Decimal(m[1])
        if refstatus != "ok":
            issues.append("reference_" + refstatus)
        items.append(
            Field(
                image,
                key,
                basis,
                op,
                value,
                unit,
                nrv,
                status,
                refstatus,
                tuple(issues),
                raw,
                evidence,
                name.row_id or name.region_id,
                conf,
            )
        )
    return items
