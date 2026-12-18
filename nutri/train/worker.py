"""Framework-isolated child. The parent already bound this process to the exact snapshot."""

import json
import sys
from pathlib import Path

from nutri.train.common import require_worker, stable
from scripts.assets import HOME, sha


def worker(path):
    spec = json.loads(path.read_text())
    cfg = spec["recipe"]
    folder = path.parent
    identity = json.loads((folder.parent / "spec.json").read_text())
    if (
        stable(identity) != cfg["binding"]
        or spec["snapshot"] != identity["dataset"]
        or spec["framework"] != folder.name
        or Path(cfg["folder"]) != folder
        or folder.parent != HOME / "runs/m3" / cfg["binding"]
    ):
        raise ValueError("任务不属于当前版本")
    require_worker(cfg["binding"])
    root = HOME / "data/versions" / spec["snapshot"]
    data = json.loads((root / "manifest.json").read_text())
    if (
        data["version"] != stable({k: v for k, v in data.items() if k != "version"})
        or data["version"] != identity["dataset"]
        or not data["training_eligible"]
        or cfg["ids"] != data["ids"]
    ):
        raise ValueError("训练快照绑定错误")
    for rel, h in data["files"].items():
        p = root / rel
        if not p.resolve().is_relative_to(root.resolve()) or sha(p) != h:
            raise ValueError("训练快照内容有变动")
    if folder.name == "det":
        from nutri.train.det import train
    elif folder.name == "rec":
        from nutri.train.rec import train
    else:
        raise ValueError("未知组件")
    print(json.dumps(train(root, cfg), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    worker(Path(sys.argv[1]))
