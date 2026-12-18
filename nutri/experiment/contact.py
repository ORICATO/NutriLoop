"""Generate image grids and compact model outputs before collecting AI coarse reviews.

This module intentionally knows nothing about annotations, strategies or error priorities.
"""

from __future__ import annotations

from statistics import median

from PIL import Image, ImageDraw, ImageFont

from nutri.experiment.rounds import SEEDS, cohort, directory, path_for, tag
from nutri.experiment.signals import prediction_files
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT


def compact_field(f):
    """Present predictions and abstentions without suggesting a vote."""
    issues = f["issues"]
    if "table_count" in issues:
        return "*"
    if "invalid_basis" in issues:
        return "?"
    if f["status"] != "ok":
        if "wrong_unit" in issues:
            return "u" + str(f["raw_text"].get("amount"))
        return "-" if f["status"] == "missing" else "~"
    prefix = f["operator"] if f["operator"] != "=" else ""
    pct = f["nrv_percent"] if f["reference_status"] == "ok" else "-"
    return prefix + f["value"] + f["unit"] + "/" + pct


def centered(image, tables):
    if not tables:
        return image
    a, b, c, d = map(median, zip(*tables))
    mx = (c - a) * 0.07
    my = (d - b) * 0.09
    box = (
        max(0, int(a - mx)),
        max(0, int(b - my)),
        min(image.width, int(c + mx)),
        min(image.height, int(d + my)),
    )
    if box[0] >= box[2] or box[1] >= box[3]:
        return image
    return image.crop(box)


def sheets(n, home=HOME, dest=None):
    loc = directory(n, home)
    batch = cohort(n, home)
    if not (loc / "predicted.json").is_file():
        raise ValueError("请先固化本批三份模型预测")
    dest = dest or ROOT / "outputs/m4" / tag(n) / "coarse"
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    font = ImageFont.truetype("/mnt/c/Windows/Fonts/arial.ttf", 18)
    summary = {}
    for ix, (uid, r) in enumerate(batch.items()):
        found = []
        summary[uid] = {}
        records, _ = prediction_files(loc, uid)
        for seed in SEEDS:
            data = records[str(seed)]["snapshot"]
            table = next((x["box"] for x in data["regions"] if x["kind"] == "table"), None)
            if table:
                found.append(table)
            basis = next((x["text"] for x in data["regions"] if x["kind"] == "basis"), "-")
            summary[uid][str(seed)] = [basis] + [compact_field(f) for f in data["fields"]]
        with Image.open(path_for(r, home)) as raw:
            picture = centered(raw.convert("RGB"), found)
        scale = min(492 / picture.width, 325 / picture.height)
        im = picture.resize(
            (max(1, round(picture.width * scale)), max(1, round(picture.height * scale))),
            Image.Resampling.LANCZOS,
        )
        if ix % 8 == 0:
            page = Image.new("RGB", (1000, 4 * 356), "#edf0ee")
        x = (ix % 2) * 500
        y = (ix % 8) // 2 * 356
        page.paste(im, (x + (500 - im.width) // 2, y + 24))
        ImageDraw.Draw(page).text((x + 4, y + 1), uid, fill="black", font=font)
        if ix % 8 == 7:
            page.save(dest / f"sheet-{ix // 8}.jpg", quality=96)
    atomic_json(dest / "predictions.json", summary)
    return dict(images=len(summary), predictions=len(summary) * len(SEEDS), directory=str(dest))
