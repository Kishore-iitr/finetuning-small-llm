"""xLAM conversion, split building and the training-data lock, on a synthetic xLAM-like set."""

import json
from collections import Counter
from pathlib import Path

import pytest

from toolcall.data import load_train_split, sha256_file, write_jsonl
from toolcall.splits import (
    SPLIT_ORDER,
    build_splits,
    function_name_overlap,
    has_spare_tools,
    normalize_query,
)
from toolcall.xlam import convert_parameters, convert_row, convert_type

CFG = {
    "nocall": {"dropped_answer_share": 0.5, "reply": "No tool fits."},
    "splits": {
        "dev": {"calls": 10, "nocall": 4},
        "xlam_test": {"calls": 10, "nocall": 4},
        "grpo": {"calls": 20, "nocall": 6},
        "sft": {"calls": 40, "nocall": 11},
    },
}
TEST_QUERY = "What is the capital of France?"


def _raw(i: int) -> dict:
    """xLAM-format row. Every third row has a single (called) tool, so no spare tools;
    every fifth calls two functions; `common_k` names are shared between rows."""
    tools = [
        {
            "name": f"fn_{i}",
            "description": f"Function {i}.",
            "parameters": {
                "x": {"description": "A number.", "type": "int"},
                "unit": {"description": "Unit.", "type": "str, optional", "default": "m"},
            },
        }
    ]
    answers = [{"name": f"fn_{i}", "arguments": {"x": i}}]
    if i % 3:
        tools.append(
            {
                "name": f"common_{i % 4}",
                "description": "Shared helper.",
                "parameters": {"q": {"description": "Query.", "type": "List[str]"}},
            }
        )
        if i % 5 == 0:
            answers.append({"name": f"common_{i % 4}", "arguments": {"q": ["a", "b"]}})
    return {
        "id": i,
        "query": f"Please do task number {i}.",
        "tools": json.dumps(tools),
        "answers": json.dumps(answers),
    }


@pytest.fixture(scope="module")
def rows():
    raw = [_raw(i) for i in range(200)]
    raw[7]["query"] = "  what is the CAPITAL of   france? "  # contaminated (case/space variant)
    return [convert_row(r) for r in raw]


@pytest.fixture(scope="module")
def built(rows):
    return build_splits(rows, {normalize_query(TEST_QUERY)}, CFG, seed=13)


# --- xLAM -> tool schema ---


@pytest.mark.parametrize(
    ("type_str", "schema", "optional"),
    [
        ("str", {"type": "string"}, False),
        ("int, optional", {"type": "integer"}, True),
        ("float, default=0.5", {"type": "number"}, True),
        ("bool", {"type": "boolean"}, False),
        ("List[int]", {"type": "array", "items": {"type": "integer"}}, False),
        ("list[str], optional", {"type": "array", "items": {"type": "string"}}, True),
        ("List[Dict[str, Any]]", {"type": "array", "items": {"type": "object"}}, False),
        ("Tuple[int, int]", {"type": "array", "items": {"type": "integer"}}, False),
        ("typing.Dict[str, int]", {"type": "object"}, False),
        ("Optional[float]", {"type": "number"}, True),
        ("Union[int, float]", {"type": "number"}, False),
        ("Union[str, int]", {"type": "string"}, False),
        ("callable", {"type": "string"}, False),
        ("", {"type": "string"}, False),
        (None, {"type": "string"}, False),
    ],
)
def test_convert_type(type_str, schema, optional):
    assert convert_type(type_str) == (schema, optional)


def test_convert_parameters_required_and_extras():
    params = {
        "city": {"description": "City name.", "type": "str"},
        "days": {"description": "Days.", "type": "int", "default": 3},
        "units": {"description": "Units.", "type": "str, optional", "enum": ["C", "F"]},
    }
    out = convert_parameters(params)
    assert out["type"] == "object"
    assert out["required"] == ["city"]
    assert out["properties"]["days"] == {"type": "integer", "description": "Days.", "default": 3}
    assert out["properties"]["units"]["enum"] == ["C", "F"]
    assert convert_parameters({}) == {"type": "object", "properties": {}, "required": []}


def test_convert_row_sanitizes_names_and_parses_json():
    row = {
        "id": 5,
        "query": " Factorial of 5? ",
        "tools": json.dumps([{"name": "math.factorial", "parameters": {"n": {"type": "int"}}}]),
        "answers": json.dumps([{"name": "math.factorial", "arguments": '{"n": 5}'}]),
    }
    out = convert_row(row)
    assert out["source_id"] == 5 and out["query"] == "Factorial of 5?"
    assert out["tools"][0]["function"]["name"] == "math_factorial"
    assert out["tools"][0]["function"]["parameters"]["required"] == ["n"]
    assert out["answer"] == [{"name": "math_factorial", "arguments": {"n": 5}}]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"query": "  "}, "empty query"),
        ({"tools": "[]"}, "no tools"),
        ({"answers": "[]"}, "no answers"),
        ({"answers": json.dumps([{"name": "other", "arguments": {}}])}, "not in the tools"),
        ({"answers": json.dumps([{"name": "f", "arguments": [1]}])}, "not an object"),
        ({"tools": json.dumps([{"name": "f"}, {"name": "f"}])}, "duplicate"),
    ],
)
def test_convert_row_rejects_unusable(change, reason):
    row = {
        "id": 1,
        "query": "q",
        "tools": json.dumps([{"name": "f", "parameters": {}}]),
        "answers": json.dumps([{"name": "f", "arguments": {}}]),
        **change,
    }
    with pytest.raises(ValueError, match=reason):
        convert_row(row)


# --- splits ---


def _names(tools):
    return {t["function"]["name"] for t in tools}


def test_split_sizes_and_kinds(built):
    splits, stats = built
    assert list(splits) == list(SPLIT_ORDER)
    for split, sizes in CFG["splits"].items():
        kinds = stats["per_split"][split]["kinds"]
        n_dropped = round(sizes["nocall"] * CFG["nocall"]["dropped_answer_share"])
        assert kinds == {
            "call": sizes["calls"],
            "nocall_dropped": n_dropped,
            "nocall_random": sizes["nocall"] - n_dropped,
        }
        assert len(splits[split]) == sizes["calls"] + sizes["nocall"]


def test_every_source_row_used_at_most_once(built):
    splits, _ = built
    ids = [r["source_id"] for recs in splits.values() for r in recs]
    assert len(ids) == len(set(ids))
    assert all(r["split"] == split for split, recs in splits.items() for r in recs)


def test_contaminated_query_removed(built):
    splits, stats = built
    assert stats["removed_exact_query_match"] == 1
    assert all(r["source_id"] != 7 for recs in splits.values() for r in recs)


def test_call_records_keep_gold(built, rows):
    by_id = {r["source_id"]: r for r in rows}
    for recs in built[0].values():
        for r in recs:
            if r["kind"] == "call":
                assert r["answer"] == by_id[r["source_id"]]["answer"] and r["answer"]
                assert r["tools"] == by_id[r["source_id"]]["tools"] and r["reply"] is None


def test_dropped_answer_records(built, rows):
    by_id = {r["source_id"]: r for r in rows}
    seen = 0
    for recs in built[0].values():
        for r in (r for r in recs if r["kind"] == "nocall_dropped"):
            src = by_id[r["source_id"]]
            called = {c["name"] for c in src["answer"]}
            assert r["tools"] and not (_names(r["tools"]) & called)
            assert _names(r["tools"]) == _names(src["tools"]) - called
            assert r["answer"] == [] and r["reply"] == CFG["nocall"]["reply"]
            assert r["query"] == src["query"]
            seen += 1
    assert seen


def test_random_tools_records(built, rows):
    by_id = {r["source_id"]: r for r in rows}
    seen = 0
    for recs in built[0].values():
        calls = {r["source_id"]: r for r in recs if r["kind"] == "call"}
        for r in (r for r in recs if r["kind"] == "nocall_random"):
            donor = calls[r["donor_id"]]  # donor is a call example of the same split
            assert r["tools"] == donor["tools"]
            assert not (_names(r["tools"]) & _names(by_id[r["source_id"]]["tools"]))
            assert r["answer"] == [] and r["reply"] == CFG["nocall"]["reply"]
            seen += 1
    assert seen


def test_has_spare_tools(rows):
    by_id = {r["source_id"]: r for r in rows}
    assert not has_spare_tools(by_id[3])  # single tool, called
    assert has_spare_tools(by_id[1])  # fn_1 called, common_1 spare
    assert not has_spare_tools(by_id[10])  # both tools called


def test_deterministic(rows, built):
    again = build_splits(rows, {normalize_query(TEST_QUERY)}, CFG, seed=13)
    assert again == built
    other = build_splits(rows, {normalize_query(TEST_QUERY)}, CFG, seed=14)
    assert other[0] != built[0]


def test_not_enough_rows_raises(rows):
    with pytest.raises(ValueError, match="not enough"):
        build_splits(rows[:50], set(), CFG, seed=13)


def test_function_name_overlap(built):
    test_items = [{"functions": [{"name": "fn.3"}, {"name": "common_2"}, {"name": "unrelated"}]}]
    out = function_name_overlap(built[0], test_items)
    assert out["n_test_function_names"] == 3
    assert "common_2" in out["shared_names"] and "unrelated" not in out["shared_names"]
    assert sum(v["examples_with_shared_name"] for v in out["per_split"].values()) > 0


# --- lock ---


def test_load_train_split_checks_hash(tmp_path: Path, built):
    recs = built[0]["dev"]
    write_jsonl(tmp_path / "data/xlam_dev.jsonl", recs)
    lock = tmp_path / "lock.json"
    sha = sha256_file(tmp_path / "data/xlam_dev.jsonl")
    lock.write_text(json.dumps({"files": {"dev": {"file": "data/xlam_dev.jsonl", "sha256": sha}}}))
    assert load_train_split("dev", lock, tmp_path) == recs
    write_jsonl(tmp_path / "data/xlam_dev.jsonl", recs[:-1])
    with pytest.raises(RuntimeError, match="differs"):
        load_train_split("dev", lock, tmp_path)


def test_redact_tokens_keeps_equality_for_regrading():
    from toolcall.data import redact_tokens

    tok_a, tok_b = "ghp_" + "a1" * 18, "ghp_" + "b2" * 18
    line = f'{{"gold": "{tok_a}", "pred": "{tok_a}", "other": "{tok_b}", "short": "ghp_abc"}}'
    out = json.loads(redact_tokens(line))
    assert "ghp_a1" not in redact_tokens(line) and out["gold"].startswith("<redacted-token-")
    assert out["gold"] == out["pred"] != out["other"]
    assert out["short"] == "ghp_abc"  # not token-shaped: left alone


def test_hard_nocall_leaves_frozen_splits_identical(rows, built):
    cfg = {**CFG, "hard_nocall": {"dev_single": 5, "grpo_single": 2}}
    splits, _ = build_splits(rows, {normalize_query(TEST_QUERY)}, cfg, seed=13)
    for name in ("dev", "xlam_test", "grpo", "sft"):
        assert splits[name] == built[0][name]

    by_src = {r["source_id"]: r for r in rows}
    single = splits["dev_single"]
    assert len(single) == 5 and {r["kind"] for r in single} == {"nocall_single"}
    for r in single:
        called = {c["name"] for c in by_src[r["source_id"]]["answer"]}
        assert len(r["tools"]) == 1 and r["tools"][0]["function"]["name"] not in called
        assert r["answer"] == [] and r["reply"] == CFG["nocall"]["reply"]

    mix = splits["grpo_mix"]
    kinds = Counter(r["kind"] for r in mix)
    assert kinds == {"call": 20, "nocall_dropped": 2, "nocall_random": 2, "nocall_single": 2}
    grpo_ids = {r["id"] for r in built[0]["grpo"]}
    assert {r["id"] for r in mix if r["kind"] != "nocall_single"} <= grpo_ids
    assert {r["id"] for r in built[0]["grpo"] if r["kind"] == "call"} <= {r["id"] for r in mix}

    used = [r["source_id"] for name in ("dev", "xlam_test", "grpo", "sft") for r in splits[name]]
    new = [r["source_id"] for r in single] + [
        r["source_id"] for r in mix if r["kind"] == "nocall_single"
    ]
    assert len(set(new)) == len(new) and not set(new) & set(used)
