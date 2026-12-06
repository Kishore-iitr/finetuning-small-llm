import copy

import pytest

from toolcall.data import load_bfcl
from toolcall.grade import grade
from toolcall.parse import ParsedOutput
from toolcall.schema import build_tools, sanitize_name

_OMIT = object()


def _pick(options, required=False):
    """A gold value from a BFCL possible-answer list.

    "" means the arg may be omitted: omit it, unless the function doc marks it required
    (BFCL's checker enforces `required`), in which case take the first real value.
    """
    if "" in options and not required:
        return _OMIT
    return _materialize(next(o for o in options if o != ""))


def _materialize(value):
    if isinstance(value, dict):  # nested dicts list the acceptable values per key
        out = {}
        for k, opts in value.items():
            v = _pick(opts)
            if v is not _OMIT:
                out[k] = v
        return out
    if isinstance(value, list):
        return [_materialize(v) for v in value]
    return value


def gold_calls(item, sanitize=True):
    calls = []
    docs = {fn["name"]: fn for fn in item["functions"]}
    for entry in item["ground_truth"]:
        ((name, params),) = entry.items()
        required = set(docs[name].get("parameters", {}).get("required", []))
        args = {}
        for p, opts in params.items():
            v = _pick(opts, required=p in required)
            if v is not _OMIT:
                args[p] = v
        calls.append({"name": sanitize_name(name) if sanitize else name, "arguments": args})
    return calls


@pytest.fixture(scope="session")
def items():
    return load_bfcl()[0]


def test_gold_answers_pass_the_checker(items):
    """Integration check: BFCL's own gold answers, sent through our name mapping, all pass."""
    failures = []
    for item in items:
        if item["category"] == "irrelevance":
            continue
        _, name_map = build_tools(item["functions"])
        r = grade(item, ParsedOutput(gold_calls(item), True), name_map)
        if not r["correct"]:
            failures.append((item["id"], r["error"]))
    assert not failures, failures[:5]


def test_dotted_original_names_are_accepted(items):
    item = next(i for i in items if i["category"] == "simple" and "." in i["functions"][0]["name"])
    _, name_map = build_tools(item["functions"])
    assert grade(item, ParsedOutput(gold_calls(item, sanitize=False), True), name_map)["correct"]


def test_wrong_value_is_incorrect(items):
    item = next(i for i in items if i["id"] == "simple_python_0")
    _, name_map = build_tools(item["functions"])
    calls = gold_calls(item)
    calls[0]["arguments"]["height"] = 6
    r = grade(item, ParsedOutput(calls, True), name_map)
    assert not r["correct"] and "value_error" in r["error"]


def test_parallel_order_does_not_matter_but_count_does(items):
    item = next(i for i in items if i["category"] == "parallel" and len(i["ground_truth"]) >= 2)
    _, name_map = build_tools(item["functions"])
    calls = gold_calls(item)
    assert grade(item, ParsedOutput(list(reversed(calls)), True), name_map)["correct"]
    assert not grade(item, ParsedOutput(calls[:-1], True), name_map)["correct"]


def test_no_call_on_ast_item_is_incorrect(items):
    item = next(i for i in items if i["category"] == "multiple")
    _, name_map = build_tools(item["functions"])
    r = grade(item, ParsedOutput([], True), name_map)
    assert not r["correct"] and r["error"] == "no_call"


def test_irrelevance(items):
    item = next(i for i in items if i["category"] == "irrelevance")
    tools, name_map = build_tools(item["functions"])
    assert grade(item, ParsedOutput([], True), name_map)["correct"]
    call = {"name": tools[0]["function"]["name"], "arguments": {}}
    assert not grade(item, ParsedOutput([call], True), name_map)["correct"]
    # stricter than BFCL: an unparseable output is not counted as a correct "no call"
    assert not grade(item, ParsedOutput([], False, "bad_tool_call: x"), name_map)["correct"]


def test_hallucinated_function_is_flagged(items):
    item = next(i for i in items if i["category"] == "simple")
    _, name_map = build_tools(item["functions"])
    r = grade(item, ParsedOutput([{"name": "made_up_fn", "arguments": {}}], True), name_map)
    assert r["hallucinated"] and not r["correct"]


def test_grading_does_not_mutate_the_item(items):
    item = next(i for i in items if i["category"] == "parallel_multiple")
    before = copy.deepcopy(item)
    _, name_map = build_tools(item["functions"])
    grade(item, ParsedOutput(gold_calls(item), True), name_map)
    assert item == before
