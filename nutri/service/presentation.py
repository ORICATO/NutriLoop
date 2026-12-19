"""One interpretation of row status for live results, saved snapshots and CSV.

The sealed parser's 'status' and 'needs_review' concern the quantity only.
The additional row decision includes NRV. Never change the saved input object.
"""

from __future__ import annotations

from collections import defaultdict

from nutri.fields.parse import NAMES, compact, same_line
from nutri.fields.types import Region


def describe_candidates(regions, fields):
    # For an old request, recover the same geometric alternatives that caused a
    # tie. These are explanations only. Do not promote an OCR reading to a value.
    names = [r for r in regions if r.kind == "name"]
    by_id = {r.region_id: r for r in regions}
    owners = defaultdict(list)
    for c in regions:
        if c.kind in ("amount", "reference_pct"):
            owners[c.region_id] = [n.region_id for n in names if same_line(n, c)]
    result = {}
    for f in fields:
        key = f["nutrient"]
        own = {n.region_id for n in names if NAMES.get(compact(n.text)) == key}
        if f.get("evidence", {}).get("name"):
            own.add(f["evidence"]["name"])
        related = set(own)
        for rid, values in owners.items():
            if own.intersection(values):
                related.update([rid, *values])
        related.update(f.get("candidate_ids", []))
        related.update(
            v for k, v in f.get("evidence", {}).items() if k not in ("basis", "table")
        )
        accepted = set(f.get("evidence", {}).values())
        notes = f.get("candidate_notes", {})
        items = []
        for rid in sorted(related):
            r = by_id.get(rid)
            if r is None:
                continue
            reason = notes.get(rid)
            if not reason:
                if rid in accepted:
                    reason = "linked"
                elif r.kind == "name":
                    reason = "same_name" if rid in own else "other_name"
                else:
                    reason = "shared" if len(owners[rid]) > 1 else "candidate"
            items.append(
                dict(
                    id=rid,
                    kind=r.kind,
                    text=r.text,
                    owners=owners.get(rid, []),
                    relation=reason,
                    linked=rid in accepted,
                )
            )
        result[key] = items
    return result


def present(snapshot):
    """Project an immutable request into an additive, machine-readable row view."""
    regions = [Region(**r) for r in snapshot.get("regions", [])]
    headers = [r for r in regions if r.kind == "basis" and r.readability == "readable"]
    items = snapshot.get("fields", [])
    alternatives = describe_candidates(regions, items)
    rows = []
    for field in items:
        amt = field["status"]
        ref = field.get("reference_status", "missing")
        cause = list(field.get("issues", []))
        raw = field.get("raw_text", {})
        basis = raw.get("basis", "")
        if not basis and len(headers) == 1 and field.get("basis"):
            basis = headers[0].text
        if amt == "missing" and "missing_name" in cause:
            state = "missing"
        elif amt == "absent" and ref in ("absent", "missing"):
            state = "absent"
        elif amt == "ok" and ref in ("ok", "absent"):
            state = "ok"
        else:
            state = "review"
        rows.append(
            dict(
                field,
                amount_status=amt,
                reference_status=ref,
                row_status=state,
                row_needs_review=state not in ("ok", "absent"),
                amount_needs_review=amt not in ("ok", "absent"),
                reference_needs_review=ref not in ("ok", "absent")
                and state != "absent",
                basis_text=basis,
                issues=cause,
                candidates=alternatives[field["nutrient"]],
            )
        )
    return dict(
        snapshot,
        fields=rows,
        review_count=sum(r["row_needs_review"] for r in rows),
        row_schema="nutriloop/row-v2",
    )
