"""Small Windows/WSL startup check. A previous-stage Vite index is not the M6 workbench."""

from __future__ import annotations

import re
from pathlib import Path


def ready(root):
    try:
        root = root.resolve()
        index = (root / "index.html").read_text(encoding="utf-8")
        files = re.findall(r'(?:src|href)=["\'](/assets/[\w.-]+\.(?:js|css))["\']', index)
        if not files:
            return False
        text = {"js": "", "css": ""}
        for name in files:
            path = root / name.lstrip("/")
            if not path.resolve().is_relative_to(root) or not path.is_file():
                return False
            text[path.suffix[1:]] += path.read_text(encoding="utf-8")
        return ".m6-lead" in text["css"] and all(
            marker in text["js"]
            for marker in (
                "/api/ledger",
                "/api/replay",
                "m6-pick",
                "m6-launch",
                "data-run-point",
                "m6-ui-v2",
            )
        )
    except (OSError, UnicodeError, RuntimeError):
        return False


if __name__ == "__main__":
    raise SystemExit(0 if ready(Path(__file__).resolve().parents[1] / "outputs/desk") else 1)
