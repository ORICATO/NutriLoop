"""Static evidence must remain usable offline without exporting any annotation or photo."""

import json

import pytest


def test_no_partial_comparison_is_displayed_as_a_final_effect():
    from scripts.m4_evidence import conclusion

    assert "尚未" in conclusion({"completed": False, "primary": None})
    for verdict, word in [
        ("uncertain", "不能"),
        ("feedback_gain", "反馈"),
        ("random_gain", "随机"),
    ]:
        s = conclusion(
            {
                "completed": True,
                "primary": {"delta": 0.03, "interval": [-0.001, 0.07]},
                "interpretation": verdict,
            }
        )
        assert word in s
        assert "+3.00" in s and "验证" in s


def test_inline_bundle_cannot_end_script_or_send_requests(tmp_path):
    from scripts.m4_evidence import html_for

    doc = html_for({"sample": "</script><script>alert(1)</script>", "name": "营养表"})
    assert "</script><script>alert" not in doc
    assert "fetch(" not in doc and "<script src=" not in doc
    raw = doc.split('<script type="application/json" id="bundle">')[1].split("</script>")[0]
    assert json.loads(raw)["sample"] == "</script><script>alert(1)</script>"


def test_error_decomposition_reconciles_with_ground_truth_counts():
    from scripts.m4_evidence import transitions

    a = {"sku1/energy": "correct", "sku1/sodium": "unit", "sku2/sodium": "value"}
    b = {"sku1/energy": "basis", "sku1/sodium": "correct", "sku2/sodium": "decimal_scale"}
    m = transitions(a, b)
    assert m["resolved"] == {"unit": 1} and m["regressed"] == {"basis": 1}
    assert m["still_wrong"] == 1 and m["kept"] == 0 and m["total"] == 3
    with pytest.raises(ValueError):
        transitions(a, {"sku2/sodium": "correct"})
