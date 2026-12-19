"""Monotone table alignment on copies of the original region coordinates.

Rows can be left empty, a value cannot be spent twice, and a near-tie is
reported rather than decided by detection order. No orientation from metadata,
ground-truth row numbers or image IDs is used to estimate a slope.
"""

from __future__ import annotations

from dataclasses import replace
from math import atan, degrees
from statistics import median


def row_key(r):
    return (r.y, r.x, r.region_id)


def spacings(names):
    height = median(r.height for r in names)
    ys = sorted(r.y for r in names)
    gaps = [y - x for x, y in zip(ys, ys[1:]) if y - x > 0.42 * height]
    # Large gaps usually indicate a missed row. Do not expand the search
    # radius to fill those gaps with a value from another nutrient.
    return max(0.65 * height, min(1.5 * height, median(gaps))) if gaps else height


def _align(scores, m, n, exclude=None):
    """Best non-crossing subsequence, with free skips and bounded match reward."""
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    take = {}
    for i in range(m):
        row = dp[i + 1]
        prior = dp[i]
        for j in range(n):
            pair = (i, j)
            best = max(prior[j + 1], row[j])
            if pair != exclude and pair in scores and prior[j] + scores[pair] > best:
                best = prior[j] + scores[pair]
                take[pair] = True
            row[j + 1] = best
    i, j = m, n
    matched = {}
    while i and j:
        if (i - 1, j - 1) in take:
            matched[i - 1] = j - 1
            i -= 1
            j -= 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return dp[m][n], matched


def match_ordered(names, cells, allowed):
    if not names:
        return {}
    names = sorted(names, key=row_key)
    cells = sorted(cells, key=row_key)
    pitch = spacings(names)
    scores = {}
    m, n = len(names), len(cells)
    for i, a in enumerate(names):
        for j, b in enumerate(cells):
            if a.x >= b.x or not allowed(a, b):
                continue
            scale = min(pitch, max(a.height, b.height) * 1.2)
            distance = abs(a.y - b.y) / scale
            if distance > 0.64:
                continue
            dc = b.detection_confidence if b.detection_confidence is not None else 1.0
            scores[i, j] = 0.78 - distance - 0.075 * (1 - dc)
    total, pairs = _align(scores, m, n)
    result = {}
    for i, a in enumerate(names):
        j = pairs.get(i)
        options = tuple(b for k, b in enumerate(cells) if (i, k) in scores)
        choice = None
        # Removing this pair measures the best global alternative, including
        # assigning the same cell to another row. Never prefer an arbitrary tie.
        if j is not None:
            margin = total - _align(scores, m, n, (i, j))[0]
            # A gap on either side can make a whole column slip by one row.
            # If the winning cell is almost midway between two compatible rows
            # and a complete bijection is absent, retain both for human review.
            partial = len(pairs) < max(m, n)
            dy = abs(a.y - cells[j].y) / pitch
            other = [
                abs(k.y - cells[j].y) / pitch
                for k in names
                if k != a and k.x < cells[j].x and allowed(k, cells[j])
            ]
            uncertain = partial and dy > 0.33 and min(other, default=2) < dy + 0.29
            if margin >= 0.115 and not uncertain:
                choice = cells[j]
        result[a.region_id] = (choice, options)
    return result


def slope_for(names, amounts, allowed, is_anchor):
    """Fit a shared row slope with >= 3 supporting lines, robust to missing rows."""
    names = sorted(names, key=row_key)
    amounts = sorted(amounts, key=row_key)
    if min(len(names), len(amounts)) < 3:
        return 0.0, 0
    pitch = spacings(names)
    possible = []
    for i, a in enumerate(names):
        for j, b in enumerate(amounts):
            dx = b.x - a.x
            if dx < 0.8 * pitch or not allowed(a, b) or not is_anchor(a, b):
                continue
            slope = (b.y - a.y) / dx
            if abs(slope) <= 0.30:
                possible.append((i, j, slope, dx))
    if len(possible) < 3:
        return 0.0, 0
    # Limit probes to avoid quadratic work per pair on very dense outputs.
    guesses = sorted(set([0.0] + [round(t[2], 4) for t in possible]))
    if len(guesses) > 48:
        guesses = [0.0] + [
            guesses[round(i * (len(guesses) - 1) / 46)] for i in range(47)
        ]
    trials = []
    for s in guesses:
        scores = {
            (i, j): 1.0 - 1.5 * abs(s - k) * dx / pitch
            for i, j, k, dx in possible
            if abs(s - k) * dx / pitch <= 0.40
        }
        cost, pairs = _align(scores, len(names), len(amounts))
        votes = [k for i, j, k, _ in possible if pairs.get(i) == j]
        if len(votes) >= 3:
            trials.append((cost, -abs(s), median(votes), len(votes)))
    if not trials:
        return 0.0, 0
    best = max(trials)
    # If a shifted sequence is similarly plausible, keep the original geometry.
    typical = median(x[3] for x in possible)
    if any(
        best[0] - score < 0.22 and abs(s - best[2]) * typical > pitch * 0.65
        for score, _, s, _ in trials
    ):
        return 0.0, 0
    return best[2], best[3]


def geometry(regions, names, amounts, *, deskew, allowed, is_anchor):
    slope, votes = slope_for(names, amounts, allowed, is_anchor) if deskew else (0.0, 0)
    diag = dict(slope=slope, angle_deg=degrees(atan(slope)), support=votes)
    if not slope:
        return {r.region_id: r for r in regions}, diag
    # An additive offset keeps the transformed coordinates positive. It cancels
    # in all vertical distances. Preserve original rectangles for drawing.
    x0 = median(r.x for r in names)
    pad = max([0.0] + [(r.x - x0) * slope - r.box[1] for r in regions]) + 1
    projected = {}
    for r in regions:
        a, b, c, d = r.box
        shift = pad - slope * (r.x - x0)
        projected[r.region_id] = replace(r, box=(a, b + shift, c, d + shift))
    return projected, diag
