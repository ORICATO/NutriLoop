"""One deterministic five-row developer fixture from the project's worked example."""

from nutri.fields.types import Region


def synthetic():
    def region(key, kind, box, text=""):
        return Region("demo-01", key, kind, box, text)

    result = [
        region("tab", "table", (0, 0, 350, 250)),
        region("b", "basis", (160, 12, 250, 34), "每100克"),
    ]
    rows = [
        ("能量", "1,680 千焦", "20%"),
        ("蛋白质", "8.4 克", "14%"),
        ("脂肪", "12.0 克", "20%"),
        ("碳水化合物", "64.0 克", "21%"),
        ("钠", "320 毫克", "16%"),
    ]
    for i, (name, amount, pct) in enumerate(rows, 1):
        y = 20 + i * 40
        result.extend(
            [
                region(f"n{i}", "name", (14, y - 10, 130, y + 10), name),
                region(f"a{i}", "amount", (170, y - 10, 240, y + 10), amount),
                region(f"p{i}", "reference_pct", (278, y - 10, 322, y + 10), pct),
            ]
        )
    return result
