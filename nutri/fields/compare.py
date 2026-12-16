"""Mass-only comparisons. Never assume that a millilitre weighs one gram."""

import re
import unicodedata
from decimal import Decimal

from nutri.fields.types import Field


def _number(value, allow_grams=False):
    text = unicodedata.normalize("NFKC", str(value)).strip()
    unit = r"(?:\s*(?:克|[gG]))?" if allow_grams else ""
    matched = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)" + unit, text)
    return Decimal(matched[1]) if matched else None


def per_100g(value, serving_g) -> Decimal | None:
    amount, weight = _number(value), _number(serving_g, True)
    if amount is None or weight is None or weight <= 0:
        return None
    return amount * 100 / weight


def normalized_mass(field: Field):
    if field.status != "ok" or not field.basis or field.basis.unit != "g":
        return None
    result = per_100g(field.value, field.basis.quantity)
    if result is None:
        return None
    return field.operator, result, field.unit
