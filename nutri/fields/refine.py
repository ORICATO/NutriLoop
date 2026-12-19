"""A separate post-processor for development. The sealed v1 scoring path stays intact.

Every output refers to original region IDs. Rejected readings remain available
for inspection. No sample-specific text substitution, number repair or auto-label.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal

from nutri.fields.layout import geometry, match_ordered
from nutri.fields.parse import (
    ALLOWED,
    NAMES,
    compact,
    in_table,
    parse,
    parse_amount,
    parse_basis,
    same_line,
    separated_digits,
)
from nutri.fields.types import NUTRIENTS, Field, Region


@dataclass
class Resolution:
    fields: list[Field] = field(default_factory=list)
    notes: dict[str, str] = field(default_factory=dict)
    extra: list[dict] = field(default_factory=list)
    candidates: dict[str, list[str]] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Match:
    region: Region | None = None
    status: str = "missing"
    options: tuple = ()


def number_ok(r):
    if r.readability != "readable" or separated_digits(r.text):
        return None
    token = compact(r.text)
    if token.endswith(("以下", "以上")):
        value = parse_amount(token[:-2])
        if value and value[0] == "=" and token[:1].isdecimal():
            return ("≤" if token.endswith("以下") else "≥", value[1], value[2])
        return None
    return parse_amount(r.text)


def percent(r):
    if separated_digits(r.text) or r.readability != "readable":
        return None
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)%", compact(r.text))
    return Decimal(m[1]) if m else None


def confidence(r):
    """Unknown confidence on a legacy hand-authored box carries no numeric evidence."""
    return (
        (r.detection_confidence if r.detection_confidence is not None else 1.0),
        (r.ocr_confidence if r.ocr_confidence is not None else 1.0),
    )


def reliable(r):
    # Conservative lower bounds on the development path, never applied to the
    # historical ledger. The OCR bound concerns emitted text, not table boxes.
    det, ocr = confidence(r)
    det_floor, ocr_floor = {
        "name": (0.28, 0.72),
        "amount": (0.40, 0.90),
        "reference_pct": (0.30, 0.84),
        "basis": (0.25, 0.8),
        "table": (0.12, 0),
    }[r.kind]
    return r.readability == "readable" and det >= det_floor and ocr >= ocr_floor


def intersection(a, b):
    return max(0, min(a.box[2], b.box[2]) - max(a.box[0], b.box[0])) * max(
        0, min(a.box[3], b.box[3]) - max(a.box[1], b.box[1])
    )


def containment(a, b):
    return intersection(a, b) / min(a.width * a.height, b.width * b.height)


def duplicates(a, b):
    # A long box and a tight box may describe one token even at low IoU.
    # Require *both* the same semantics and a common physical line. Do not
    # collapse the same printed name or 0% in two different rows.
    return (
        a.kind == b.kind
        and abs(a.y - b.y) <= 0.24 * min(a.height, b.height)
        and containment(a, b) >= 0.8
        and not (a.row_id and b.row_id and a.row_id != b.row_id)
        and not (a.basis_id and b.basis_id and a.basis_id != b.basis_id)
    )


def canonical(r):
    normalized = compact(r.text)
    if r.kind == "name":
        # Match the entire token. Prefix matching would turn 饱和脂肪 into 脂肪.
        for word, key in [*NAMES.items(), ("碳水化物", "carbohydrate")]:
            if not normalized.startswith(word):
                continue
            suffix = normalized[len(word) :].casefold()
            if not suffix:
                return key
            english = {
                "protein": {"protein"},
                "fat": {"fat"},
                "energy": {"energy"},
                "sodium": {"sodium"},
                "carbohydrate": {"carbohydrate", "carbohydrates"},
            }[key]
            units = {u.lower() for u in ALLOWED[key]}
            if suffix.lstrip("/") in english or suffix in {
                "(" + u + ")" for u in units
            }:
                return key
    return NAMES.get(normalized, normalized.casefold())


def screen(regions, notes):
    """Filter invalid participants before geometry. Never delete source boxes."""

    def order(r):
        d, o = confidence(r)
        return (not reliable(r), -d * o, r.width * r.height, r.region_id)

    kept = []
    for r in sorted(regions, key=order):
        token = compact(r.text)
        reason = None
        if r.kind == "amount" and not number_ok(r):
            reason = "invalid_format"
        elif r.kind == "reference_pct" and percent(r) is None:
            reason = "invalid_format"
        elif r.kind == "name" and token.casefold() in {
            "项目",
            "項目",
            "items",
            "item",
            "营养素",
            "营养成分表",
            "nrv%",
        }:
            reason = "header"
        elif token and any(
            canonical(r) == canonical(k) and duplicates(r, k) for k in kept
        ):
            reason = "duplicate"
        if reason:
            notes[r.region_id] = reason
        else:
            kept.append(r)
    known = [r for r in kept if r.kind == "name" and canonical(r) in NUTRIENTS]
    for r in kept:
        if (
            r.kind == "name"
            and r not in known
            and not reliable(r)
            and any(containment(r, n) >= 0.40 for n in known)
        ):
            notes[r.region_id] = "cross_row"
    return sorted(
        (r for r in kept if r.region_id not in notes),
        key=lambda r: (r.y, r.x, r.region_id),
    )


def compatible(name, cell):
    if cell.kind != "amount":
        return True
    key = canonical(name)
    parsed = number_ok(cell)
    return parsed is not None and (key not in ALLOWED or parsed[2] in ALLOWED[key])


def local_match(names, cells):
    choices = {
        n.region_id: [
            c for c in cells if c.x > n.x and same_line(n, c) and compatible(n, c)
        ]
        for n in names
    }
    usage = Counter(c.region_id for options in choices.values() for c in options)
    return {
        k: Match()
        if not opts
        else Match(opts[0], "ok", tuple(opts))
        if len(opts) == 1 and usage[opts[0].region_id] == 1
        else Match(None, "review", tuple(opts))
        for k, opts in choices.items()
    }


def conflict(n, c, h):
    return (n.row_id and c.row_id and n.row_id != c.row_id) or (
        c.basis_id and c.basis_id != h.region_id
    )


def emit(uid, key, n, am, pc, h, basis, table, regions, out):
    """Field and reference are checked independently. Failed values never leak into accepted columns."""
    qty, pct = am.region, pc.region
    found = {"table": table, "basis": h, "name": n, "amount": qty, "reference": pct}
    evidence = {k: v.region_id for k, v in found.items() if v}
    text = {k: v.text for k, v in found.items() if v and k != "table"}
    conf = {
        f"{t}_{k}": v
        for t, r in found.items()
        if r
        for k, v in (("detection", r.detection_confidence), ("ocr", r.ocr_confidence))
        if v is not None
    }
    issues = []
    main, ref = am.status, pc.status
    value = op = unit = nrv = None
    excluded = [c for c in regions if c.x > n.x and same_line(n, c)]
    out.candidates[key] = sorted(
        {
            c.region_id
            for c in (*am.options, *pc.options, *excluded)
            if c.kind in {"amount", "reference_pct"}
        }
    )
    if not basis or not h or h.y >= n.y or (n.basis_id and n.basis_id != h.region_id):
        issues.append("invalid_basis")
    elif any(not reliable(r) for r in (n, h, table)):
        issues.append("low_confidence")
    if issues:
        main = ref = "review"
    if qty:
        parsed = number_ok(qty)
        if not parsed:
            issues.append("unknown_amount")
        elif parsed[2] not in ALLOWED[key]:
            issues.append("wrong_unit")
        elif not reliable(qty):
            issues.append("low_confidence")
        elif h and conflict(n, qty, h):
            issues.append("row_conflict")
        elif h and (qty.x <= n.x or abs(qty.x - h.x) > 0.60 * max(qty.width, h.width)):
            issues.append("amount_column")
        elif not issues:
            op, value, unit = parsed
        if issues:
            main = "review"
    else:
        invalid = [r for r in excluded if r.kind == "amount" and not compatible(n, r)]
        if invalid and am.status == "missing":
            main = "review"
            issues.append(
                "wrong_unit" if any(number_ok(r) for r in invalid) else "unknown_amount"
            )
        else:
            issues.append("amount_" + am.status)
    if pct:
        num = percent(pct)
        if not reliable(pct):
            ref = "review"
            issues.append("reference_confidence")
        elif (
            not h
            or conflict(n, pct, h)
            or num is None
            or pct.x <= max(n.x, h.x, qty.x if qty else 0)
        ):
            ref = "review"
        elif ref == "ok":
            nrv = num
    elif any(r.kind == "reference_pct" and percent(r) is None for r in excluded):
        ref = "review"
    if ref != "ok":
        issues.append("reference_" + ref)
    return Field(
        uid,
        key,
        basis,
        op,
        value,
        unit,
        nrv,
        main,
        ref,
        tuple(dict.fromkeys(issues)),
        text,
        evidence,
        n.row_id or n.region_id,
        conf,
    )


def layout_problem(table, heads, cells, raw):
    if len(heads) > 1:
        return "ambiguous_layout"
    # V1 keeps one table and one header for display. Also inspect high-confidence
    # alternatives that survived the detector, without treating nested passes as new tables.
    for det in raw:
        if det["kind"] not in (0, 1) or det["confidence"] < 0.5:
            continue
        other = Region(
            table.image_id,
            "alt",
            "table" if det["kind"] == 0 else "basis",
            tuple(det["box"]),
        )
        if det["kind"] == 0 and containment(table, other) < 0.35:
            return "ambiguous_table"
        if (
            det["kind"] == 1
            and heads
            and in_table(other, table)
            and abs(other.x - heads[0].x) > 0.16 * table.width
            and containment(heads[0], other) < 0.2
        ):
            return "ambiguous_layout"
    split_rows = set()
    for c in cells:
        if not reliable(c):
            continue
        for b in cells:
            if (
                b.x - c.x > 0.17 * table.width
                and abs(c.y - b.y) < 0.45 * min(c.height, b.height)
                and reliable(b)
            ):
                split_rows.add(c.region_id)
    if len(split_rows) >= 2:
        return "ambiguous_layout"


def extras(names, am, pc, h, basis):
    """Additional rows are separate evidence. Missing printed NRV is not zero."""
    for n in names:
        if canonical(n) in NUTRIENTS or not reliable(n):
            continue
        label = compact(n.text).lstrip("—–-・·")
        if not label or not re.search(r"[\u4e00-\u9fff]", label):
            continue
        qa, pr = am[n.region_id], pc[n.region_id]
        a, p = qa.region, pr.region
        qty = number_ok(a) if a and reliable(a) and not conflict(n, a, h) else None
        nr = (
            percent(p)
            if p
            and reliable(p)
            and not conflict(n, p, h)
            and p.x > max(h.x, a.x if a else n.x)
            else None
        )
        yield dict(
            label=label,
            raw_text={
                k: r.text
                for k, r in (("name", n), ("amount", a), ("reference", p))
                if r
            },
            evidence={
                k: r.region_id
                for k, r in (("name", n), ("amount", a), ("reference", p))
                if r
            },
            status="ok" if qty else ("review" if a else qa.status),
            reference_status="ok" if nr is not None else ("review" if p else pr.status),
            operator=qty[0] if qty else None,
            value=str(qty[1]) if qty else None,
            unit=qty[2] if qty else None,
            nrv_percent=str(nr) if nr is not None else None,
        )


MODES = ("baseline", "quality", "deskew", "ordered", "full")


def resolve(regions, *, mode="full", raw=()):
    """Return the original five core fields plus traceable alternatives."""
    if mode not in MODES:
        raise ValueError("未知解析模式")
    if len({r.image_id for r in regions}) > 1 or len(
        {r.region_id for r in regions}
    ) != len(regions):
        raise ValueError("跨图或重复证据编号")
    out = Resolution(meta=dict(mode=mode))
    tables = [r for r in regions if r.kind == "table"]
    if mode == "baseline" or len(tables) != 1:
        out.fields = parse(regions)
        return out
    table = tables[0]
    inside = [r for r in regions if r.kind != "table" and in_table(r, table)]
    kept = screen(inside, out.notes)
    heads = [r for r in kept if r.kind == "basis"]
    h = heads[0] if len(heads) == 1 else None
    basis = (
        parse_basis(re.sub(r"^每(?:包|支|袋|瓶|盒|片)", "每份", h.text))
        if h and h.readability == "readable"
        else None
    )
    names = [r for r in kept if r.kind == "name"]
    amounts = [r for r in kept if r.kind == "amount"]
    percentages = [r for r in kept if r.kind == "reference_pct"]
    problem = layout_problem(table, heads, amounts, raw)
    out.meta.update(no_reference_detected=not percentages, layout=problem or "single")
    if problem:
        out.fields = [
            Field(
                table.image_id,
                k,
                status="review",
                reference_status="review",
                issues=(problem,),
            )
            for k in NUTRIENTS
        ]
        return out
    pos, meta = geometry(
        inside,
        names,
        amounts,
        deskew=mode in ("deskew", "full"),
        allowed=compatible,
        is_anchor=lambda a, b: reliable(a) and reliable(b),
    )
    out.meta.update(meta)

    def project(rows):
        return [pos[r.region_id] for r in rows]

    names, amounts, percentages = map(project, (names, amounts, percentages))
    if h:
        h = pos[h.region_id]

    def link(cells):
        if mode not in ("full", "ordered"):
            return local_match(names, cells)
        return {
            key: Match(r, "ok" if r else ("review" if opts else "missing"), opts)
            for key, (r, opts) in match_ordered(names, cells, compatible).items()
        }

    am, pc = link(amounts), link(percentages)
    if h and basis and reliable(h):
        out.extra = list(extras(names, am, pc, h, basis))
    for key in NUTRIENTS:
        hits = [n for n in names if canonical(n) == key]
        if len(hits) != 1:
            out.fields.append(
                Field(
                    table.image_id,
                    key,
                    basis,
                    status="review" if hits else "missing",
                    issues=("duplicate_name" if hits else "missing_name",),
                )
            )
        else:
            n = hits[0]
            out.fields.append(
                emit(
                    table.image_id,
                    key,
                    n,
                    am[n.region_id],
                    pc[n.region_id],
                    h,
                    basis,
                    table,
                    project(inside),
                    out,
                )
            )
    return out


VERSION = "geometry-v2.0"


def render(snap):
    """Transform a NEW observation. Store v1 decisions alongside it for audit.
    We never reparse a previously saved observation inside the request history.
    """
    import time

    start = time.perf_counter()
    regs = [Region(**r) for r in snap["regions"]]
    out = resolve(regs, raw=snap.get("raw", ()))
    fields = []
    for f in out.fields:
        row = f.as_record()
        row["candidate_ids"] = out.candidates.get(f.nutrient, [])
        # Explanations are separate from the region object and its original text.
        row["candidate_notes"] = out.notes.copy()
        fields.append(row)
    extra_ms = (time.perf_counter() - start) * 1000
    return dict(
        snap,
        parser_version=VERSION,
        layout=out.meta,
        ignored_boxes=out.notes,
        baseline_fields=snap["fields"],
        fields=fields,
        additional_rows=out.extra,
        baseline_ms=snap["elapsed_ms"],
        parse_ms=extra_ms,
        elapsed_ms=snap["elapsed_ms"] + extra_ms,
    )
