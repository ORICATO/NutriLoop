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


def comparison(queue,iterations,uid):
    """Compare a saved request to the latest independently verified LS answer, never a hint."""
    from nutri.fields.types import Sample
    from nutri.studio.client import annotation_hash
    from nutri.studio.codec import decode
    from nutri.studio.reference import truth

    data=queue.details(safe_id(uid))
    state=trace(queue,iterations,uid)
    shot=data["original"]
    report=dict(first_request=shot["request_id"],reviewer=state["reviewer"],approved=None,
        original=shot["fields"],baseline=shot.get("baseline_fields"),
        registered=bool(state["review_id"]),trained=bool(state["trained_model"]),
        published=state["job_state"]=="published",
        events=[dict(request_id=x["request_id"],error_types=x.get("error_types",[x["error_type"]]),
                     nutrients=x.get("nutrients",[]),region_ids=x.get("region_ids",[]) or
                     ([x["region_id"]] if x.get("region_id") else [])) for x in data["events"]])
    if state["decision"]!="reviewed" or not state["result_sha"]:return report
    task=queue.client.task(state["task"])
    rows=[a for a in task["annotations"]if not a.get("was_cancelled")]
    if (task["project"]!=state["project"] or task["data"]["image_id"]!=uid
        or task["data"]["snapshot_digest"]!=digest(shot) or len(rows)!=1 or not rows[0].get("completed_by")
        or rows[0]["task"]!=state["task"] or annotation_hash(rows[0])!=state["result_sha"]):
        raise ValueError("核准结果已更改或撤销，请重新同步")
    s=Sample(uid,uid,shot["source"],"v1","local","zh","package","local",
             uid,uid,shot["width"],shot["height"],"feedback")
    regs=decode(uid,rows[0]["result"],s.width,s.height)
    report["approved"]=[r.as_record()for r in truth(s,regs)]
    if state["revision"]!=queue.ticket(uid)["revision"]:raise ValueError("反馈版本已变动")
    return report
