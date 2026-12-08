"""Exact-match grader for xLAM dev/test items, and the xLAM metrics."""

import pytest

from toolcall.grade import grade_exact
from toolcall.metrics import summarize
from toolcall.parse import ParsedOutput

TOOLS = {"get_weather", "convert"}
GOLD = [
    {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}},
    {"name": "get_weather", "arguments": {"city": "Rome", "days": 3}},
]


def P(*calls, ok=True):
    return ParsedOutput(list(calls), ok, None if ok else "bad_tool_call: x")


def test_exact_match_ignores_call_order_and_int_float():
    out = grade_exact(
        GOLD,
        TOOLS,
        P(
            {"name": "get_weather", "arguments": {"days": 3.0, "city": "Rome"}},
            {"name": "get_weather", "arguments": {"city": " Paris", "days": 3}},
        ),
    )
    assert out["correct"] and out["error"] is None and out["n_calls"] == 2


@pytest.mark.parametrize(
    "calls",
    [
        [{"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}],  # one missing
        [*GOLD, GOLD[0]],  # one extra
        [GOLD[0], {"name": "get_weather", "arguments": {"city": "Rome", "days": "3"}}],  # "3"
        [GOLD[0], {"name": "get_weather", "arguments": {"city": "Rome"}}],  # arg missing
        [GOLD[0], {"name": "get_weather", "arguments": {"city": "rome", "days": 3}}],  # case
        [GOLD[0], {"name": "convert", "arguments": {"city": "Rome", "days": 3}}],  # name
    ],
)
def test_exact_match_rejects(calls):
    out = grade_exact(GOLD, TOOLS, P(*calls))
    assert not out["correct"] and out["error"] == "mismatch"


def test_bool_is_not_a_number_and_nested_values_compare():
    gold = [{"name": "convert", "arguments": {"flag": True, "x": [1, {"a": 2}]}}]
    ok = P({"name": "convert", "arguments": {"x": [1.0, {"a": 2.0}], "flag": True}})
    assert grade_exact(gold, TOOLS, ok)["correct"]
    bad = P({"name": "convert", "arguments": {"x": [1, {"a": 2}], "flag": 1}})
    assert not grade_exact(gold, TOOLS, bad)["correct"]


def test_no_call_items():
    assert grade_exact([], TOOLS, P())["correct"]
    called = grade_exact([], TOOLS, P(GOLD[0]))
    assert not called["correct"] and called["error"] == "called_a_function"
    broken = grade_exact([], TOOLS, P(ok=False))
    assert not broken["correct"] and not broken["parse_ok"]


def test_no_call_on_call_item_and_hallucination():
    assert grade_exact(GOLD, TOOLS, P())["error"] == "no_call"
    out = grade_exact(GOLD, TOOLS, P({"name": "made_up", "arguments": {}}))
    assert out["hallucinated"] and not out["correct"]


def _row(cat, correct):
    return {
        "category": cat,
        "correct": correct,
        "parse_ok": True,
        "hallucinated": False,
        "latency_s": 0.1,
        "output_tokens": 5,
    }


def test_xlam_metrics():
    rows = [_row("call", c) for c in (1, 1, 1, 0)] + [_row("nocall", c) for c in (1, 0)]
    m = summarize(rows)
    assert m["acc_call"] == 0.75 and m["acc_nocall"] == 0.5
    assert m["n_call"] == 4 and m["n_nocall"] == 2
    assert m["exact_match"] == pytest.approx(4 / 6)
    assert m["balanced_acc"] == pytest.approx(0.625)
    assert "ast_overall" not in m and "irrelevance_acc" not in m
