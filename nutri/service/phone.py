"""Decode a phone JPEG with an auxiliary MPO frame without retaining metadata."""

import io

from PIL import Image, ImageOps

from nutri.data.intake import clean_picture


def primary_bytes(raw):
    # Preserve the hash of the upload separately. Ignore auxiliary frames even
    # if they appear larger than the primary image. Never extract EXIF previews.
    with Image.open(io.BytesIO(raw)) as picture:
        if picture.format != "MPO":
            return raw
        picture.seek(0)
        if picture.width * picture.height > 42_000_000:
            raise ValueError("主画面像素过多")
        with ImageOps.exif_transpose(picture).convert("RGB") as upright:
            upright.info.clear()
            buf = io.BytesIO()
            upright.save(buf, "PNG", compress_level=2)
            return buf.getvalue()


def clean_upload(raw, masks=()):
    return clean_picture(primary_bytes(raw), masks)
