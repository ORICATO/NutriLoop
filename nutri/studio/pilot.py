"""Guard the explicitly authorized pair of AI first drafts. Never approve on the user's behalf."""

import json


def verify_pair(book, uid):
    file = book.root.parent / "assisted-pilot-v1.json"
    if not file.is_file() or book.roster:
        raise ValueError("没有试标许可或任务已正式分派")
    spec = json.loads(file.read_text())
    ids = spec.get("ids", [])
    if (
        spec.get("scope") != "two_trial_labels_only"
        or spec.get("review") != "member01"
        or spec.get("split") != book.split
        or len(ids) != 2
        or len(set(ids)) != 2
        or uid not in ids
        or any(k not in book.jobs or book.jobs[k][0].usage != "validation" for k in ids)
    ):
        raise ValueError("试标仅限授权的两张验证样本")


def pilot_submit(book, uid, regions):
    verify_pair(book, uid)
    if book.state(uid)["state"] != "new":
        raise ValueError("已标过的任务不改写")
    return book._queue_label(uid, "AI", 0, regions)
