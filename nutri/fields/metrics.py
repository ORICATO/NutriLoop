"""Aggregate exact field matches per image. Do not mix recognition and row assignment."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping

from rapidfuzz.distance import Levenshtein

from nutri.fields.parse import compact
from nutri.fields.types import NUTRIENTS, Field


def _ratio(n, d):
    return n / d if d else None


def _identity(f):
    return f.image_id, f.nutrient


def _key(f):
    if not f.image_id or f.basis is None or f.value is None or not f.unit or not f.operator:
        raise ValueError("已输出的字段缺少图像、基准、数值、单位或比较符")
    return (*_identity(f), f.basis, f.operator, f.value, f.unit)


def score_fields(predicted: list[Field], reference: list[Field]) -> dict:
    """One exact match consumes one reference. Bad values contribute one FP and one FN."""
    references = [f for f in reference if f.nutrient in NUTRIENTS]
    if len(set(map(_identity, references))) != len(references):
        raise ValueError("同图同营养素有多条参考")
    if any(f.status not in {"ok", "unreadable", "absent"} for f in references):
        raise ValueError("参考缺少人工裁决，不能作为缺失或零处理")
    ignored = {_identity(f) for f in references if f.status == "unreadable"}
    truth = [f for f in references if f.status == "ok"]
    output = [
        f
        for f in predicted
        if f.nutrient in NUTRIENTS and f.status == "ok" and _identity(f) not in ignored
    ]
    expected = Counter(map(_key, truth))
    emitted = Counter(map(_key, output))
    tp = sum((emitted & expected).values())
    fp, fn = len(output) - tp, len(truth) - tp
    # Match the diagnostic percentage by nutrient and basis without conditioning on a
    # correct numeric amount. One matching value cannot compensate a missing row.
    refs = Counter(
        (*_identity(f), f.basis, f.nrv_percent)
        for f in truth
        if f.reference_status == "ok" and f.nrv_percent is not None
    )
    got = Counter(
        (*_identity(f), f.basis, f.nrv_percent)
        for f in predicted
        if f.reference_status == "ok" and f.nrv_percent is not None
    )
    covered = len(set(map(_identity, truth)) & set(map(_identity, output)))
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=_ratio(tp, tp + fp),
        recall=_ratio(tp, tp + fn),
        f1=_ratio(2 * tp, 2 * tp + fp + fn),
        coverage=_ratio(covered, len(truth)),
        reference_fields=len(truth),
        emitted=len(output),
        ignored_unreadable=len(ignored),
        nrv_count=sum(refs.values()),
        nrv_accuracy=_ratio(sum((refs & got).values()), sum(refs.values())),
    )


def score_text(predicted, reference) -> dict:
    """Compare crop IDs directly or ordered cell lists. Count extra cells as insertions."""
    if isinstance(predicted, Mapping) != isinstance(reference, Mapping):
        raise ValueError("两侧应同为按框编号映射或同为有序文本列表")

    def as_cells(values):
        if isinstance(values, str):
            return {0: values}
        return dict(values) if isinstance(values, Mapping) else dict(enumerate(values))

    pred, ref = as_cells(predicted), as_cells(reference)
    keys = pred.keys() | ref.keys()
    exact = edits = chars = 0
    for key in keys:
        left = compact(pred.get(key, ""))
        right = compact(ref.get(key, ""))
        exact += int(key in pred and key in ref and left == right)
        edits += Levenshtein.distance(left, right)
        chars += len(right)
    return dict(
        accuracy=_ratio(exact, len(keys)),
        cer=_ratio(edits, chars),
        correct=exact,
        cells=len(keys),
        errors=edits,
        reference_characters=chars,
    )
