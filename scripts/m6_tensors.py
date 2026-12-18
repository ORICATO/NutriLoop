"""Compare typed state arrays, separately from hashes of framework container files."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def compare_arrays(original, repeat):
    if not original or set(original) != set(repeat):
        raise ValueError("张量名称集合不同")
    h1, h2 = hashlib.sha256(), hashlib.sha256()
    different = values = tensors = 0
    maximum = 0.0
    total = 0.0
    for k in sorted(original):
        a, b = (np.asarray(t[k]) for t in (original, repeat))
        if (
            a.dtype != b.dtype
            or a.shape != b.shape
            or not all(np.isfinite(v).all() for v in (a, b))
        ):
            raise ValueError("张量类型、维度或数值异常")
        tag = json.dumps([k, a.dtype.str, a.shape], separators=(",", ":")).encode()
        for handle, value in ((h1, a), (h2, b)):
            handle.update(tag)
            handle.update(value.tobytes("C"))
        change = int(np.count_nonzero(a != b))
        different += change
        tensors += bool(change)
        values += a.size
        if change:
            error = np.abs(a.astype(np.float64) - b.astype(np.float64))
            maximum = max(maximum, float(error.max()))
            total += float(error.sum())
    return dict(
        tensors=len(original),
        values=values,
        changed_tensors=tensors,
        different_values=different,
        max_abs=maximum,
        mean_abs=total / values,
        original=h1.hexdigest(),
        repeat=h2.hexdigest(),
        equal=h1.digest() == h2.digest(),
    )


def load(path, kind):
    if kind == "det":
        import torch

        state = torch.load(path, map_location="cpu", weights_only=True)
        return {k: v.cpu().numpy() for k, v in state.items()}
    if kind == "rec":
        import paddle

        paddle.set_device("cpu")
        return {k: v.numpy() for k, v in paddle.load(str(path)).items()}
    raise ValueError("未知组件")


if __name__ == "__main__":
    kind, first, second, output = sys.argv[1:]
    result = compare_arrays(load(first, kind), load(second, kind))
    Path(output).write_text(json.dumps(result, allow_nan=False))
