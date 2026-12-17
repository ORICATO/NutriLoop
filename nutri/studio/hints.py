"""M2 assistance only. Never train/evaluate on these unconfirmed supplier OCR hints."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from statistics import median

from nutri.data.off import checked_bytes, key_path, ocr_response
from nutri.fields.parse import NAMES, compact
from nutri.fields.types import NUTRIENTS, Region

VERSION = "m2-off-word-alignment-v1"


def orient(point, width, height, turns):
    x, y = point
    return ((x, y), (height - y, x), (width - x, height - y), (y, width - x))[turns]


def box_union(boxes, margin, w, h):
    return (
        max(0, math.floor(min(b[0] for b in boxes) - margin)),
        max(0, math.floor(min(b[1] for b in boxes) - margin)),
        min(w, math.ceil(max(b[2] for b in boxes) + margin)),
        min(h, math.ceil(max(b[3] for b in boxes) + margin)),
    )


def words_from(record, row, home):
    if row["source_id"] != "off-aws" or record["sha256"] != row["sha256"]:
        return []
    raw = checked_bytes(key_path(home / "data/sources/off-aws", row["ocr_key"]), row["ocr_sha256"])
    response = ocr_response(raw)
    if not row.get("geometry_same"):
        return []
    width, height = row["width"], row["height"]
    turns = record["turns"]
    words = []
    for token in response.get("textAnnotations", [])[1:]:
        poly = token.get("boundingPoly", {}).get("vertices", [])
        if len(poly) < 3:
            continue
        pts = [(p.get("x", 0), p.get("y", 0)) for p in poly]
        x1, y1 = map(min, zip(*pts))
        x2, y2 = map(max, zip(*pts))
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            continue
        # Do not reintroduce a manually masked word via the provider transcript.
        if any(
            min(a, x2) > max(x1, x) and min(b, y2) > max(y1, y) for x, y, a, b in record["masks"]
        ):
            continue
        points = [orient(p, width, height, turns) for p in pts]
        lo = tuple(map(min, zip(*points)))
        hi = tuple(map(max, zip(*points)))
        t = token["description"].strip()
        if t and not any(k in t for k in "\r\n\t"):
            words.append((t, lo + hi))
    return words


@dataclass(frozen=True)
class Word:
    text: str
    box: tuple

    @property
    def x(self):
        return (self.box[0] + self.box[2]) / 2

    @property
    def y(self):
        return (self.box[1] + self.box[3]) / 2

    @property
    def h(self):
        return self.box[3] - self.box[1]


def propose(image_id, width, height, raw):
    """Anchor a column using printed names. Missing or uncertain cells stay manual."""
    words = sorted([Word(t, tuple(box)) for t, box in raw if t.strip()], key=lambda w: (w.x, w.y))
    if not words:
        return []

    def grouped(group):
        box = box_union([w.box for w in group], 0, width, height)
        return Word("".join(w.text for w in group), box)

    def neighbors(w, n=7):
        group = [w]
        for other in words:
            if other.x <= group[-1].x or abs(w.y - other.y) > 0.6 * max(w.h, other.h):
                continue
            if other.box[0] - group[-1].box[2] > max(1.05 * w.h, w.h / 2 + other.h):
                break
            group.append(other)
            if len(group) >= n:
                break
        return group

    anchors = []
    for w in words:
        if not any(k.startswith(compact(w.text)) for k in NAMES):
            continue
        phrase = []
        for word in neighbors(w):
            phrase.append(word)
            joined = compact("".join(t.text for t in phrase))
            if joined in NAMES:
                anchors.append((NAMES[joined], grouped(phrase)))
                break
            if not any(k.startswith(joined) for k in NAMES):
                break
    if len({a[0] for a in anchors}) < 2:
        return []

    def aligned(ref, other):
        return (
            abs(ref.box[0] - other.box[0]) < max(ref.h, other.h) * 3.2
            and abs(ref.y - other.y) < max(ref.h, other.h) * 30
        )

    centre = max(
        (w for _, w in anchors), key=lambda w: len({k for k, v in anchors if aligned(w, v)})
    )
    names = {}
    for code, w in anchors:
        if aligned(centre, w) and (
            code not in names
            or abs(w.box[0] - centre.box[0]) < abs(names[code].box[0] - centre.box[0])
        ):
            names[code] = w
    if len(names) < 2:
        return []
    line = median([w.h for w in names.values()])
    left = median([w.box[0] for w in names.values()])
    top = min(w.y for w in names.values())
    result = []

    def add(key, kind, w, row=None):
        box = box_union([w.box], max(1, 0.08 * line), width, height)
        result.append(
            Region(image_id, key, kind, box, w.text, row_id=row, basis_id="basis" if row else None)
        )

    # Preserve supplier spellings and punctuation. The operator corrects mistaken units.
    for i, code in enumerate(NUTRIENTS, 1):
        if code not in names:
            continue
        anchor = names[code]
        row = f"r{i}"
        add(f"n{i}", "name", anchor, row)
        side = [
            w
            for w in words
            if w.x > anchor.box[2]
            and w.x < left + 35 * line
            and abs(w.y - anchor.y) <= 0.60 * max(w.h, anchor.h, line)
        ]
        nearby = []
        for t in side:
            if nearby and t.x - nearby[-1].x > 12 * line:
                break
            nearby.append(t)
        percent = next((k for k, w in enumerate(nearby) if "%" in compact(w.text)), None)
        if percent is not None:
            start = percent
            if (
                compact(nearby[percent].text) == "%"
                and percent > 0
                and re.fullmatch(r"[0-9.]+", compact(nearby[percent - 1].text))
            ):
                start -= 1
            if re.search(r"\d", grouped(nearby[start : percent + 1]).text):
                add(f"p{i}", "reference_pct", grouped(nearby[start : percent + 1]), row)
            nearby = nearby[:start]
        value = []
        for w in nearby:
            if not value and not re.search(r"[<≤≥>0-9.]", compact(w.text)):
                continue
            if value and w.box[0] - value[-1].box[2] > 1.35 * line:
                break
            value.append(w)
        if value:
            add(f"a{i}", "amount", grouped(value), row)
    headers = []
    for w in words:
        if not (top - 9 * line < w.y < top and left - line < w.x < left + 30 * line):
            continue
        if not compact(w.text).startswith("每"):
            continue
        phrase = []
        for t in neighbors(w):
            if re.search(r"NRV|参考|參考|营养|營養|%", t.text, re.I):
                break
            phrase.append(t)
            if re.search(r"克|毫升|[gG]|[mM][lL]", t.text):
                break
        if phrase:
            headers.append(grouped(phrase))
    if headers:
        best = max(headers, key=lambda w: (bool(re.search(r"\d", w.text)), w.y))
        add("basis", "basis", best)
    cells = [r.box for r in result]
    if len(cells) >= 4:
        a, b, c, d = box_union(cells, max(3, 0.5 * line), width, height)
        b = max(0, math.floor(min(b, top - 3.1 * line)))
        result.insert(0, Region(image_id, "table", "table", (a, b, c, d)))
    return result
