"""Coarse errors, with one receipt per photo and a binding to each of the three predictions."""

from __future__ import annotations

from nutri.experiment.rounds import (
    SEEDS,
    SIGNAL_POLICY,
    cohort,
    directory,
    freeze_json,
    read,
    tag,
)
from nutri.experiment.select import PRIORITY
from nutri.studio.client import digest
from scripts.assets import HOME, ROOT, sha

ACTORS = {"human_review": {"01", "02", "03"}, "ai_review": {"AI"}}


def validate_vote(vote, proof, source):
    fields = {"uid", "actor", "source", "confirmed", "active_ms", "signals", "prediction_digest"}
    if (
        set(vote) != fields
        or vote["source"] != source
        or vote["actor"] not in ACTORS.get(source, set())
        or vote["prediction_digest"] != proof
        or vote["confirmed"] is not True
        or not isinstance(vote["signals"], dict)
        or set(vote["signals"]) != {str(s) for s in SEEDS}
    ):
        raise ValueError("反馈人、图像、来源或模型版本不匹配")
    ms = vote["active_ms"]
    if (source == "human_review" and (type(ms) is not int or ms <= 0)) or (
        source == "ai_review" and ms is not None
    ):
        raise ValueError("人工和 AI 耗时不得混记")
    for signal in vote["signals"].values():
        if (
            not isinstance(signal, dict)
            or set(signal) != {"error", "affected"}
            or signal["error"] not in PRIORITY
            or type(signal["affected"]) is not int
            or not 0 <= signal["affected"] <= 5
            or ((signal["error"] == "none") != (signal["affected"] == 0))
        ):
            raise ValueError("每个模型仅记录错误类型和受影响的 0–5 项")
    return vote["signals"]


def prediction_files(loc, uid):
    manifest = read(loc / "predicted.json")
    out = {}
    for seed in SEEDS:
        p = loc / "predict" / str(seed) / (uid + ".json")
        if sha(p) != manifest["files"][str(seed) + "/" + uid]:
            raise ValueError("预测内容已变动")
        item = read(p)
        if item["plan"] != manifest["plan"] or item["uid"] != uid:
            raise ValueError("图像或轮次错误")
        out[str(seed)] = item
    proof = digest({s: item["prediction_sha256"] for s, item in out.items()})
    return out, proof


def proposals(n):
    body = read(ROOT / "outputs/m4" / tag(n) / "coarse/suggestions.json")
    if body["round"] != n or body["source"] != "AI":
        raise ValueError("粗审建议版本错误")
    return body["proposals"]


def commit_vote(loc, vote, source, batch):
    if source != SIGNAL_POLICY["source"]:
        raise ValueError("三轮主对照只接收 AI 逐图粗审，人工复核在入选后完成")
    uid = vote["uid"]
    if uid not in batch or (loc / "locked.json").exists():
        raise ValueError("不属于当前批次或名单已冻结")
    _, proof = prediction_files(loc, uid)
    validate_vote(vote, proof, source)
    freeze_json(loc.parent / "signal-source.json", SIGNAL_POLICY)
    freeze_json(loc / "votes" / (uid + ".json"), vote)


def ai_votes(n, home=HOME):
    loc = directory(n, home)
    batch = cohort(n, home)
    rows = proposals(n)
    if set(rows) != set(batch):
        raise ValueError("需逐张完成 AI 粗审")
    for uid, row in rows.items():
        _, proof = prediction_files(loc, uid)
        obj = dict(
            uid=uid,
            source="ai_review",
            actor="AI",
            confirmed=True,
            active_ms=None,
            signals=row,
            prediction_digest=proof,
        )
        commit_vote(loc, obj, "ai_review", batch)
    return {"stage": "ai_review", "images": len(batch), "human_credit": 0}


def checked_votes(n, home=HOME):
    loc = directory(n, home)
    rows = cohort(n, home)
    files = {p.stem: p for p in (loc / "votes").glob("*.json")}
    if set(files) != set(rows):
        raise ValueError(f"已核对 {len(set(files) & set(rows))}/40 张，尚不能封存名单")
    policy = read(loc.parent / "signal-source.json")
    if policy != SIGNAL_POLICY:
        raise ValueError("正式实验的粗审来源或适用范围不符")
    source = policy["source"]
    entries = {}
    for uid, path in files.items():
        obj = read(path)
        if obj["uid"] != uid:
            raise ValueError("粗审图片错误")
        validate_vote(obj, prediction_files(loc, uid)[1], source)
        entries[uid] = obj
    return entries, source
