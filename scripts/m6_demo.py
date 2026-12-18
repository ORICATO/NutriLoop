"""One-click demo for the original M0-s17, with an idle-engine release on a running workbench."""

import os

import requests

from nutri.experiment.rounds import read
from nutri.release.finalized import replay
from scripts.assets import ROOT

SITE = "http://127.0.0.1:8811"


def demo(client, key):
    # Only a refused initial probe may fall back. Never repeat an ambiguous POST.
    try:
        status = client.get(SITE + "/api/status", timeout=(2, 7), allow_redirects=False)
    except requests.ConnectionError:
        return replay("M0-s17", key)
    status.raise_for_status()
    if not status.json().get("ledger_available"):
        raise RuntimeError("请使用当前阶段启动脚本重新启动本机工作台")
    response = client.post(
        SITE + "/api/replay",
        headers={"Origin": SITE},
        json=dict(model_id="M0-s17", seal_hash=key),
        timeout=(4, 600),
        allow_redirects=False,
    )
    if response.status_code != 200:
        raise RuntimeError("无法启动重复任务或封存校验不通过，请在工作台查看状态")
    return response.json()


if __name__ == "__main__":
    os.umask(0o077)
    key = read(ROOT / "evidence/m6/seal.json")["seal"]
    with requests.Session() as cli:
        cli.trust_env = False
        print("正在从历史权重重新识别 40 张测试图片，请保留此窗口。", flush=True)
        out = demo(cli, key)
    print("重放编号", out["request"])
    for k, title in (
        ("field_f1", "字段 F1"),
        ("map50", "mAP@0.5"),
        ("text_accuracy", "文本准确率"),
    ):
        print(f"{title}    {out['original'][k]:.4%} → {out['replayed'][k]:.4%}")
    print("逐图计数", out["checks"]["counts_equal"], "预测", out["checks"]["output_equal"])
    print("本次 P95", round(out["replayed"]["p95_ms"], 1), "ms。设备耗时允许波动。")
    if not out["passed"]:
        raise SystemExit("存在非计时差异，请核查重放记录。")
    print("重放一致，正式记录和部署保持不变。")
