"""M1 contracts. Both boxes and original OCR readings remain traceable."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from decimal import Decimal

REGION_KINDS = ("table", "basis", "name", "amount", "reference_pct")
NUTRIENTS = ("energy", "protein", "fat", "carbohydrate", "sodium")


@dataclass(frozen=True)
class Sample:
    image_id: str
    product_group: str
    source_id: str
    revision: str
    source_split: str
    language: str
    scope: str
    handoff: str
    sha256: str
    sanitized_sha256: str
    width: int
    height: int
    usage: str = "unassigned"
    batch: str | None = None

    @property
    def is_crop(self):
        return self.scope == "crop"

    def __post_init__(self):
        if not all(
            [
                self.image_id,
                self.product_group,
                self.source_id,
                self.revision,
                self.source_split,
                self.handoff,
            ]
        ):
            raise ValueError("商品或来源记录缺失")
        if (
            self.scope not in ("package", "partial", "crop", "unknown")
            or min(self.width, self.height) <= 0
        ):
            raise ValueError("图像范围或尺寸无效")
        for digest in (self.sha256, self.sanitized_sha256):
            if not re.fullmatch("[a-f0-9]{64}", digest):
                raise ValueError("需要 SHA-256")


@dataclass(frozen=True)
class Region:
    image_id: str
    region_id: str
    kind: str
    box: tuple[float, float, float, float]
    text: str = ""
    readability: str = "readable"
    row_id: str | None = None
    basis_id: str | None = None
    detection_confidence: float | None = None
    ocr_confidence: float | None = None

    def __post_init__(self):
        if not self.image_id or not self.region_id or self.kind not in REGION_KINDS:
            raise ValueError("区域 ID 或类别错误")
        x0, y0, x1, y1 = self.box
        if not all(map(math.isfinite, self.box)) or not (0 <= x0 < x1 and 0 <= y0 < y1):
            raise ValueError("需要非空的原图像素框 xyxy")
        if self.readability not in {"readable", "unreadable"}:
            raise ValueError("缺失项不可伪造区域框")
        for prob in (self.detection_confidence, self.ocr_confidence):
            if prob is not None and not 0 <= prob <= 1:
                raise ValueError("置信度越界")

    @property
    def x(self):
        return (self.box[0] + self.box[2]) / 2

    @property
    def y(self):
        return (self.box[1] + self.box[3]) / 2

    @property
    def height(self):
        return self.box[3] - self.box[1]

    @property
    def width(self):
        return self.box[2] - self.box[0]


@dataclass(frozen=True)
class Basis:
    kind: str
    quantity: Decimal | None
    unit: str | None


@dataclass(frozen=True)
class Field:
    image_id: str
    nutrient: str
    basis: Basis | None = None
    operator: str | None = None
    value: Decimal | None = None
    unit: str | None = None
    nrv_percent: Decimal | None = None
    status: str = "missing"
    reference_status: str = "missing"
    issues: tuple[str, ...] = ()
    raw_text: dict[str, str] = field(default_factory=dict)
    evidence: dict[str, str] = field(default_factory=dict)
    row_id: str | None = None
    confidence: dict[str, float] = field(default_factory=dict)

    @property
    def needs_review(self):
        """Main value decision. reference_status independently governs NRV output."""
        return self.status not in ("ok", "absent")

    def as_record(self):
        result = asdict(self)
        for k in ("value", "nrv_percent"):
            if result[k] is not None:
                result[k] = str(result[k])
        if self.basis and self.basis.quantity is not None:
            result["basis"]["quantity"] = str(self.basis.quantity)
        result["needs_review"] = self.needs_review
        return result
