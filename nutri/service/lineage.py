"""A public workbench view linking one photo, original model, correction and next eligible job."""

from __future__ import annotations

from nutri.data.intake import safe_id
from nutri.studio.client import digest


def trace(queue, iterations, uid):
    info = queue.details(safe_id(uid))
    ticket, snap = info["ticket"], info["original"]
    last = info["history"][-1] if info["history"] else {}
    reg = next((r for r in iterations.registrations() if r["uid"] == uid), {}) if iterations else {}
    accepted = ticket["state"] == "reviewed" and last.get("revision", 0) + 1 == ticket["revision"]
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
