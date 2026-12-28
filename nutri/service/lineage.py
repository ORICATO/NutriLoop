"""A public workbench view linking one photo, original model, correction and next eligible job."""

from __future__ import annotations

from nutri.data.intake import safe_id
from nutri.studio.client import digest


def trace(queue, iterations, uid):
    info = queue.details(safe_id(uid))
    ticket, snap = info["ticket"], info["original"]
    last = info["history"][-1] if info["history"] else {}
    reg = (
        next((r for r in iterations.registrations() if r["uid"] == uid), {})
        if iterations
        else {}
    )
    accepted = (
        ticket["state"] == "reviewed"
        and last.get("revision", 0) + 1 == ticket["revision"]
    )
    current = accepted and reg.get("revision") == ticket["revision"]
    job = iterations.get(reg["job"]) if reg.get("job") else {}
    if snap["source"] == "demo":
        disposition = "demo_excluded"
    elif snap["source"] != "live_unverified":
        disposition = "isolated"
    elif ticket["state"] == "excluded":
        disposition = "excluded"
    elif not accepted:
        disposition = "needs_review"
    elif reg.get("consumed"):
        disposition = "consumed" if current else "revised"
    elif not current:
        disposition = "needs_registration"
    elif reg.get("job"):
        disposition = "reserved"
    else:
        disposition = "available"
    return dict(
        input=uid,
        model=snap["model"],
        deployment=snap["deployment_id"],
        source=snap["source"],
        original=snap["request_id"],
        prediction=digest(snap),
        reports=ticket["reports"],
        project=ticket["project_id"],
        task=ticket["task_id"],
        revision=ticket["revision"],
        decision=ticket["state"],
        reviewer=last.get("actor") if accepted else None,
        result_sha=last.get("result_sha") if accepted else None,
        review_id=reg.get("rid") if current else None,
        eligible=disposition == "available",
        disposition=disposition,
        job=job.get("id"),
        job_state=job.get("state"),
        dataset=job.get("dataset"),
        trained_model=job.get("trained"),
    )


def edits(before, approved):
    """Compare editable suggestions to the platform answer, independent of slot numbers.

    A moved box with less than half overlap counts as a removed and a new
    region. Tiny pixel rounding in export/import is not a human correction.
    """
    from dataclasses import asdict

    from nutri.studio.timing import match

    after = [asdict(r) for r in approved]
    matching = match(before, after)
    old = {i for i, j in matching}
    new = {j for i, j in matching}

    def spare(rows, matched):
        return [
            r["text"]
            for i, r in enumerate(rows)
            if r["kind"] == "name" and i not in matched and r.get("text")
        ]

    changed = sum(
        before[i].get("text", "") != after[j].get("text", "") for i, j in matching
    )
    moved = sum(
        max(abs(x - y) for x, y in zip(before[i]["box"], after[j]["box"], strict=True))
        > 1.0
        for i, j in matching
    )
    return dict(
        before=len(before),
        after=len(after),
        matched=len(matching),
        removed=len(before) - len(old),
        added=len(after) - len(new),
        text_changes=changed,
        box_changes=moved,
        removed_names=spare(before, old),
        new_names=spare(after, new),
    )


def diagnostic(iterations, state):
    """Optional downstream check on the same training image. Never a serving revision."""
    from nutri.experiment.rounds import read
    from nutri.fields.types import NUTRIENTS

    if (
        not iterations
        or not state.get("trained_model")
        or not state.get("review_id")
        or state["job_state"] not in ("candidate", "rejected")
        or state["decision"] != "reviewed"
    ):
        return None
    try:
        folder = iterations.root / "runs" / safe_id(state["job"]) / "diagnostics"
        file = folder / (safe_id(state["input"]) + ".json")
        if not file.is_file() or file.is_symlink() or file.resolve() != file.absolute():
            return None
        x = read(file)
        signature = x.pop("signature")
        if (
            digest(x) != signature
            or x["state"] != state
            or x["published"] is not False
            or x["scope"] != "training_image_only"
            or [r["nutrient"] for r in x["fields"]] != list(NUTRIENTS)
        ):
            return None
        return {k: x[k] for k in ("fields", "before", "after", "scope")}
    except (OSError, ValueError, TypeError, KeyError):
        return None


def comparison(queue, iterations, uid):
    """Compare a saved request to the latest independently verified LS answer, never a hint."""
    from nutri.fields.types import Sample
    from nutri.studio.client import annotation_hash
    from nutri.studio.codec import decode
    from nutri.studio.reference import truth

    data = queue.details(safe_id(uid))
    state = trace(queue, iterations, uid)
    shot = data["original"]
    # Event timestamps belong to the workbench. Annotation content is only
    # obtained from the external service through client.task below.
    with queue.db() as db:
        times = dict(
            db.execute(
                "SELECT eid,created FROM events WHERE uid=? AND correct=0", (uid,)
            )
        )
    report = dict(
        first_request=shot["request_id"],
        reviewer=state["reviewer"],
        approved=None,
        edits=None,
        approved_at=None,
        original=shot["fields"],
        baseline=shot.get("baseline_fields"),
        registered=bool(state["review_id"]),
        trained=bool(state["trained_model"]),
        published=state["job_state"] == "published",
        events=[
            dict(
                request_id=x["request_id"],
                at=times[x["event_id"]],
                model=queue.prediction(x["request_id"])["model"],
                error_types=x.get("error_types", [x["error_type"]]),
                nutrients=x.get("nutrients", []),
                region_ids=x.get("region_ids", [])
                or ([x["region_id"]] if x.get("region_id") else []),
            )
            for x in data["events"]
        ],
    )
    if state["decision"] != "reviewed" or not state["result_sha"]:
        return report
    task = queue.client.task(state["task"])
    rows = [a for a in task["annotations"] if not a.get("was_cancelled")]
    if (
        task["project"] != state["project"]
        or task["data"]["image_id"] != uid
        or task["data"]["snapshot_digest"] != digest(shot)
        or len(rows) != 1
        or not rows[0].get("completed_by")
        or rows[0]["task"] != state["task"]
        or annotation_hash(rows[0]) != state["result_sha"]
    ):
        raise ValueError("核准结果已更改或撤销，请重新同步")
    s = Sample(
        uid,
        uid,
        shot["source"],
        "v1",
        "local",
        "zh",
        "package",
        "local",
        uid,
        uid,
        shot["width"],
        shot["height"],
        "feedback",
    )
    regs = decode(uid, rows[0]["result"], s.width, s.height)
    report["approved"] = [r.as_record() for r in truth(s, regs)]
    report["edits"] = edits(shot.get("editor", []), regs)
    if shot["source"] == "live_unverified" and "regions" in shot:
        from nutri.service.recommend import training_signal

        report["training_signal"] = training_signal(s, regs, shot)
    report["approved_at"] = data["history"][-1]["stamp"]
    report["diagnostic"] = diagnostic(iterations, state)
    if state["revision"] != queue.ticket(uid)["revision"]:
        raise ValueError("反馈版本已变动")
    return report
