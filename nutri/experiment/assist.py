"""Post-selection draft tools. This module cannot open a candidate before all draws lock."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, replace
from statistics import median

from PIL import Image, ImageDraw, ImageFont

from nutri.experiment.rounds import (
    SEEDS,
    cohort,
    directory,
    path_for,
    read,
    selection,
    tag,
)
from nutri.experiment.signals import prediction_files
from nutri.fields.parse import ALLOWED, NAMES, compact, parse_amount, parse_basis
from nutri.fields.types import NUTRIENTS, Region
from nutri.handoff.workflow import regions_for
from nutri.studio.hints import propose, words_from
from nutri.studio.reference import truth
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT


def acceptable(r):
    v = compact(r.text)
    if r.kind == "basis":
        return parse_basis(r.text) is not None
    if r.kind == "table":
        return True
    i = int(r.region_id[1:]) - 1
    if r.kind == "name":
        return i < 5 and NAMES.get(v) == NUTRIENTS[i]
    if r.kind == "reference_pct":
        return bool(re.fullmatch(r"[0-9]+(?:\.[0-9]+)?%", v))
    parsed = parse_amount(r.text)
    return bool(i < 5 and parsed and parsed[2] in ALLOWED[NUTRIENTS[i]])


def reconcile(models, supplier):
    """Choose an observed candidate by valid content and consensus; no generated numbers."""
    lookup = {}
    for i, regions in enumerate([*models, supplier]):
        for r in regions:
            if r.kind not in ("basis", "table") and int(r.region_id[1:]) > 5:
                continue
            lookup.setdefault(r.region_id, []).append((i, r))
    out = []
    for key, entries in lookup.items():
        totals = Counter(compact(r.text) for _, r in entries)
        middle = [median(v) for v in zip(*(r.box for _, r in entries))]

        def score(pair):
            i, r = pair
            dist = sum(abs(q - p) for q, p in zip(r.box, middle))
            return (acceptable(r), totals[compact(r.text)], i < len(models), -dist, -i)

        _, item = max(entries, key=score)
        out.append(
            replace(
                item,
                box=tuple(round(k) for k in item.box),
                detection_confidence=None,
                ocr_confidence=None,
            )
        )
    if models:
        # Extra rows must come from one coherent view; mixing them by numeric index
        # would join unrelated nutrients. The operator still checks them on the photo.
        def extras(regs):
            ids = {
                x.row_id
                for x in regs
                if x.kind == "name"
                and x.row_id
                and x.row_id.startswith("extra")
                and NAMES.get(compact(x.text)) is None
                and compact(x.text) not in {"项目", "项目/Items", ""}
            }
            return [r for r in regs if r.row_id in ids]

        chosen = max(
            [extras(m) for m in models], key=lambda rr: sum(x.kind == "amount" for x in rr)
        )
        out.extend(
            replace(
                x,
                box=tuple(round(y) for y in x.box),
                detection_confidence=None,
                ocr_confidence=None,
            )
            for x in chosen
        )
    return out


def chart(image, box, to):
    a, b, c, d = box
    w, h = c - a, d - b
    a, b, c, d = (
        max(0, int(a - w * 0.13)),
        max(0, int(b - h * 0.29)),
        min(image.width, int(c + w * 0.18)),
        min(image.height, int(d + h * 0.22)),
    )
    scale = min(800 / (c - a), 570 / (d - b))
    visual = image.crop((a, b, c, d)).resize(
        (round((c - a) * scale), round((d - b) * scale)), Image.Resampling.LANCZOS
    )
    paper = Image.new("RGB", (visual.width + 76, visual.height + 46), "white")
    paper.paste(visual, (38, 22))
    draw = ImageDraw.Draw(paper, "RGBA")
    font = ImageFont.truetype("/mnt/c/Windows/Fonts/arial.ttf", 13)
    step = next(
        x
        for x in [
            10,
            15,
            20,
            25,
            30,
            40,
            50,
            60,
            80,
            100,
            125,
            150,
            200,
            250,
            300,
            350,
            400,
            500,
            750,
            1000,
            1500,
        ]
        if x * scale >= 50
    )
    for x in range(math.ceil(a / step) * step, c, step):
        u = 38 + (x - a) * scale
        draw.line((u, 18, u, 22 + visual.height), fill=(15, 158, 186, 70))
        for y in [1, visual.height + 22]:
            draw.text((u - 12, y), str(x), fill="black", font=font)
    for y in range(math.ceil(b / step) * step, d, step):
        v = 22 + (y - b) * scale
        draw.line((38, v, 38 + visual.width, v), fill=(15, 158, 186, 70))
        for x in [1, visual.width + 40]:
            draw.text((x, v - 7), str(y), fill="black", font=font)
    paper.save(to, quality=97)


def sheet(image, regions, uid):
    cells = {(r.row_id, r.kind): r for r in regions}
    names = sorted([r for r in regions if r.kind == "name"], key=lambda x: x.y)
    header = [(None, "basis", 1, 0)]
    rows = [
        (r.row_id, k, col, i + 1)
        for i, r in enumerate(names)
        for col, k in enumerate(("name", "amount", "reference_pct"))
    ]
    grid = Image.new("RGB", (480, 39 * (len(names) + 1)), "#e9efef")
    draw = ImageDraw.Draw(grid)
    font = ImageFont.truetype("/mnt/c/Windows/Fonts/arial.ttf", 15)
    draw.text((6, 7), uid, fill="black", font=font)
    for rid, k, col, idx in header + rows:
        r = cells.get((rid, k))
        if not r:
            continue
        crop = image.crop(r.box)
        width = [187, 187, 100][col]
        scale = min((width - 3) / crop.width, 36 / crop.height)
        crop = crop.resize(
            (max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
            Image.Resampling.LANCZOS,
        )
        grid.paste(
            crop,
            ([0, 190, 378][col] + (width - crop.width) // 2, idx * 39 + (39 - crop.height) // 2),
        )
    return grid


def prepare(n, home=HOME, dest=None):
    locked = selection(n, home)
    loc = directory(n, home)
    rows = cohort(n, home)
    dest = dest or ROOT / "outputs/m4" / tag(n) / "annotate"
    dest.mkdir(parents=True, exist_ok=True)
    inventory = {
        r["uid"]: r
        for r in read(home / "audit/inventory.json")
        if r["source_id"] == "off-aws" and r["uid"] in locked["union"]
    }
    initial = {}
    bad = {}
    for uid in locked["union"]:
        entry = rows[uid]
        provider = propose(
            uid, entry["width"], entry["height"], words_from(entry, inventory[uid], home)
        )
        seeds, _ = prediction_files(loc, uid)
        models = [[Region(**r) for r in seeds[str(s)]["snapshot"]["editor"]] for s in SEEDS]
        regions = reconcile(models, provider)
        with Image.open(path_for(entry, home)) as im:
            image = im.convert("RGB")
            table = [r.box for m in models for r in m if r.kind == "table"]
            if not table:
                table = [r.box for r in provider if r.kind == "table"]
            box = [median(p) for p in zip(*table)] if table else [0, 0, image.width, image.height]
            chart(image, box, dest / (uid + ".jpg"))
            sheet(image, regions, uid).save(dest / (uid + "-cells.jpg"), quality=96)
            image.thumbnail((610, 610))
            image.save(dest / (uid + "-full.jpg"), quality=94)
        from nutri.data.freeze import sample_from

        try:
            truth(sample_from(entry), regions)
        except ValueError as e:
            bad[uid] = str(e)
        initial[uid] = dict(
            size=[entry["width"], entry["height"]],
            regions=[asdict(r) for r in regions],
            supplier=[asdict(r) for r in provider],
        )
    atomic_json(dest / "proposals.json", initial)
    print(
        tag(n),
        "prepared",
        len(initial),
        "draft candidates; manual checking needed on all. Structural warnings:",
        bad,
    )
    return len(initial)


def check_editor_rows(regions):
    """The editable desk expects both a name and amount, including rows without an NRV."""
    names = Counter(r.row_id for r in regions if r.kind == "name")
    amounts = Counter(r.row_id for r in regions if r.kind == "amount")
    if names != amounts or None in names or any(x != 1 for x in names.values()):
        raise ValueError("请逐行核对名称和含量框，附加行未印百分比可留空")


def validate_drafts(n, home=HOME, dest=None):
    """Validate explicit visual corrections and generate thumbnails before any platform write."""
    locked = selection(n, home)
    loc = directory(n, home)
    rows = cohort(n, home)
    dest = dest or ROOT / "outputs/m4" / tag(n) / "annotate"
    edits = read(dest / "checked.json")
    if set(edits) != set(locked["union"]):
        raise ValueError("完整的初标必须且仅覆盖本轮并集")
    proposals = read(dest / "proposals.json")
    issues = {}
    totals = Counter()
    for uid, changes in edits.items():
        if not isinstance(changes, dict):
            raise ValueError("缺少原图核对记录")
        mapping = {r["region_id"]: r for r in proposals[uid]["regions"]}
        for key, value in changes.items():
            if value is None:
                mapping.pop(key, None)
                continue
            if key in ("table", "basis"):
                kind = key
                rid = None
            else:
                kind = {"n": "name", "p": "reference_pct", "a": "amount"}[key[0]]
                idx = int(key[1:])
                rid = ("r" if idx <= 5 else "extra") + str(idx)
            old = mapping.get(key, {})
            if isinstance(value, str):
                text = value
                box = old["box"]
            elif len(value) == 4:
                box = value
                text = old.get("text", "")
            elif len(value) == 5:
                text = value[0]
                box = value[1:]
            else:
                raise ValueError("错误的区域修订")
            mapping[key] = dict(
                image_id=uid,
                region_id=key,
                row_id=rid,
                kind=kind,
                box=box,
                text=text,
                readability="readable",
                basis_id="basis" if rid else None,
            )
        from nutri.data.freeze import sample_from

        s = sample_from(rows[uid])
        try:
            regs = regions_for(uid, list(mapping.values()))
            check_editor_rows(regs)
            truth(s, regs)
        except (TypeError, ValueError) as e:
            issues[uid] = str(e)
            continue
        with Image.open(path_for(rows[uid], home)) as im:
            sheet(im.convert("RGB"), regs, uid).save(dest / (uid + "-checked.jpg"), quality=97)
        totals.update(r.kind for r in regs)
        atomic_json(
            loc / "drafts" / (uid + ".json"),
            dict(
                uid=uid,
                image_sha256=s.sanitized_sha256,
                prior_revision=0,
                regions=list(mapping.values()),
            ),
        )
    if issues:
        raise ValueError(issues)
    print(tag(n), "visual drafts", len(edits), "regions", sum(totals.values()), totals)
    return len(edits)
