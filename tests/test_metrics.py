import pytest

from toolcall.metrics import bootstrap_ci, paired_bootstrap, summarize

CATS = ["simple", "multiple", "parallel", "parallel_multiple", "irrelevance"]


def make_rows(correct_by_cat: dict[str, list[int]], prefix="x"):
    rows = []
    for cat, vals in correct_by_cat.items():
        for i, c in enumerate(vals):
            rows.append(
                {
                    "id": f"{cat}_{i}",
                    "category": cat,
                    "correct": bool(c),
                    "parse_ok": True,
                    "hallucinated": False,
                    "latency_s": 1.0 + i,
                    "output_tokens": 10,
                }
            )
    return rows


def test_overall_is_unweighted_mean_of_ast_categories():
    rows = make_rows(
        {
            "simple": [1] * 10,
            "multiple": [0] * 2,
            "parallel": [1, 0],
            "parallel_multiple": [1, 1],
            "irrelevance": [0, 1],
        }
    )
    m = summarize(rows)
    assert m["acc_simple"] == 1.0 and m["acc_multiple"] == 0.0
    assert m["ast_overall"] == pytest.approx((1.0 + 0.0 + 0.5 + 1.0) / 4)
    assert m["irrelevance_acc"] == 0.5 and m["n"] == 18
    assert m["parse_rate"] == 1.0 and m["hallucination_rate"] == 0.0


def test_overall_missing_when_a_category_is_absent():
    assert "ast_overall" not in summarize(make_rows({"simple": [1, 0]}))


def test_bootstrap_ci_brackets_point_estimate():
    rows = make_rows({c: [1, 0, 1, 1, 0, 1, 1, 0] * 5 for c in CATS})
    m = summarize(rows)
    for metric in ("ast_overall", "acc_simple", "irrelevance_acc", "parse_rate"):
        lo, hi = bootstrap_ci(rows, metric, n_boot=500)
        assert lo <= m[metric] <= hi


def test_bootstrap_ci_is_degenerate_for_constant_data():
    rows = make_rows({c: [1] * 20 for c in CATS})
    assert bootstrap_ci(rows, "ast_overall", n_boot=200) == (1.0, 1.0)


def test_paired_bootstrap_difference():
    a = make_rows({c: [1] * 20 for c in CATS})
    b = make_rows({c: [1] * 10 + [0] * 10 for c in CATS})
    res = paired_bootstrap(a, b, "ast_overall", n_boot=500)
    assert res["diff"] == pytest.approx(0.5) and res["n_paired"] == 100
    assert res["ci95"][0] > 0
    same = paired_bootstrap(a, a, "ast_overall", n_boot=200)
    assert same["diff"] == 0 and same["ci95"] == [0.0, 0.0]


def test_paired_bootstrap_uses_only_shared_items():
    a = make_rows({c: [1] * 10 for c in CATS})
    b = make_rows({c: [0] * 5 for c in CATS})
    assert paired_bootstrap(a, b, "acc_simple", n_boot=100)["n_paired"] == 25


def test_exact_match_is_the_micro_mean_with_paired_ci():
    # 30 call items, 10 no-call items: exact match weights items, not categories.
    a = make_rows({"call": [1] * 30, "nocall": [1] * 10})
    b = make_rows({"call": [1] * 15 + [0] * 15, "nocall": [1] * 10})
    res = paired_bootstrap(a, b, "exact_match", n_boot=500)
    assert res["diff"] == pytest.approx(15 / 40) and res["n_paired"] == 40
    assert 0 < res["ci95"][0] <= res["diff"] <= res["ci95"][1]
    lo, hi = bootstrap_ci(b, "exact_match", n_boot=500)
    assert lo <= summarize(b)["exact_match"] <= hi
