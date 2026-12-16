"""Local visual audit of the fixed development sample. No raw files in the repository."""

from __future__ import annotations

import hashlib
import io
import json

from PIL import Image, ImageDraw, ImageFont, ImageOps

from nutri.data.inventory import AWS, DET, OUT, hf_batches
from nutri.data.off import DATA, checked_bytes, key_path
from scripts.assets import ROOT

GALLERY = ROOT / "outputs/m1"
DEVELOPMENT = OUT / "preview"


def _save(raw, row):
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(row["uid"])
    with Image.open(io.BytesIO(raw)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        # Re-encode only a local viewing copy, with no EXIF or embedded profile.
        im.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
        im.save(DEVELOPMENT / (row["preview"] + ".jpg"), quality=94, exif=b"")


def make_gallery(rows):
    selected = {r["uid"]: r for r in rows if r.get("preview")}
    if not selected or any(r.get("quarantined") for r in selected.values()):
        raise ValueError("预览清单缺失或包含保留商品")
    DEVELOPMENT.mkdir(parents=True, exist_ok=True)
    GALLERY.mkdir(parents=True, exist_ok=True)
    for source, _, _, offset, items in hf_batches():
        for i, item in enumerate(items):
            uid = f"{'D' if source == DET else 'L'}{offset + i:04d}"
            if uid in selected:
                _save(item["image"]["bytes"], selected[uid])
    for row in selected.values():
        if row["source_id"] == AWS:
            key = row["ocr_key"].replace(".json.gz", ".jpg")
            _save(checked_bytes(key_path(DATA, key), row["sha256"]), row)
    for group in ("D", "H", "L", "A"):
        chosen = sorted(
            (r for r in selected.values() if r["preview"].startswith(group)),
            key=lambda r: r["preview"],
        )
        for start in range(0, len(chosen), 5):
            chunk = chosen[start : start + 5]
            canvas = Image.new("RGB", (1500, 1050), (225, 229, 233))
            draw = ImageDraw.Draw(canvas)
            for j, r in enumerate(chunk):
                x, y = (j % 3) * 500, (j // 3) * 525
                with Image.open(DEVELOPMENT / (r["preview"] + ".jpg")) as im:
                    im.thumbnail((492, 485), Image.Resampling.LANCZOS)
                    canvas.paste(im, (x + (500 - im.width) // 2, y + 35 + (486 - im.height) // 2))
                detail = f"{r['preview']}   {r['uid']}    {r['width']}x{r['height']}"
                draw.text(
                    (x + 12, y + 5), detail, font=ImageFont.load_default(size=20), fill="black"
                )
            draw.multiline_text(
                (1020, 600),
                "Open Food Facts contributors\nCC BY-SA 3.0\nDevelopment audit only\nNo training or blind evaluation",
                font=ImageFont.load_default(size=21),
                fill="black",
                spacing=10,
            )
            canvas.save(GALLERY / f"{group}{start // 5 + 1}.jpg", quality=93, exif=b"")


if __name__ == "__main__":
    make_gallery(json.loads((OUT / "inventory.json").read_text()))
