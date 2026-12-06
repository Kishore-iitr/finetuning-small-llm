from pathlib import Path

import pytest

from toolcall.data import CATEGORIES, load_bfcl, select_subset
from toolcall.prompt import build_messages, load_prompt_config, render_fewshot, system_text
from toolcall.schema import build_tools, convert_schema, sanitize_name

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def bfcl_items():
    items, _ = load_bfcl()
    return items


def test_bfcl_counts(bfcl_items):
    counts = {c: sum(i["category"] == c for i in bfcl_items) for c in CATEGORIES}
    assert counts == {
        "simple": 400,
        "multiple": 200,
        "parallel": 200,
        "parallel_multiple": 200,
        "irrelevance": 240,
    }
    assert all(i["ground_truth"] for i in bfcl_items if i["category"] != "irrelevance")


def test_convert_schema_maps_types_recursively():
    bfcl = {
        "type": "dict",
        "properties": {
            "x": {"type": "float"},
            "t": {"type": "tuple", "items": {"type": "integer"}},
            "type": {"type": "string"},  # a parameter literally named "type"
            "d": {"type": "dict", "properties": {"y": {"type": "any"}}},
        },
        "required": ["x"],
    }
    out = convert_schema(bfcl)
    assert out["type"] == "object"
    assert out["properties"]["x"]["type"] == "number"
    assert out["properties"]["t"] == {"type": "array", "items": {"type": "integer"}}
    assert out["properties"]["type"] == {"type": "string"}
    assert out["properties"]["d"]["properties"]["y"]["type"] == "string"
    assert out["required"] == ["x"]


def test_sanitize_and_name_map():
    assert sanitize_name("math.factorial") == "math_factorial"
    tools, name_map = build_tools(
        [{"name": "a.b", "description": "d", "parameters": {"type": "dict", "properties": {}}}]
    )
    assert tools[0]["function"]["name"] == "a_b" and name_map == {"a_b": "a.b"}


def test_every_test_item_converts_without_name_collisions(bfcl_items):
    for item in bfcl_items:
        tools, name_map = build_tools(item["functions"])
        assert len(tools) == len(item["functions"]) == len(name_map)


def test_select_subset_is_stratified_and_deterministic(bfcl_items):
    sub = select_subset(bfcl_items, 20)
    assert len(sub) == 20 and sub == select_subset(bfcl_items, 20)
    assert {i["category"] for i in sub} == set(CATEGORIES)
    assert select_subset(bfcl_items, None) == bfcl_items


def test_messages_and_fewshot():
    cfg = load_prompt_config(ROOT / "configs" / "prompt.yaml")
    item = {"messages": [{"role": "user", "content": "hi"}]}
    zero = build_messages(item, cfg, fewshot=False)
    few = build_messages(item, cfg, fewshot=True)
    assert [m["role"] for m in zero] == ["system", "user"]
    assert zero[0]["content"] == system_text(cfg, False)
    assert few[0]["content"].startswith(zero[0]["content"]) and "Example 3" in few[0]["content"]
    assert render_fewshot(cfg).count("<tool_call>") == 3


def test_fewshot_functions_do_not_appear_in_test_set(bfcl_items):
    cfg = load_prompt_config(ROOT / "configs" / "prompt.yaml")
    fewshot_names = {f.split("(")[0] for ex in cfg["fewshot"] for f in ex["functions"]}
    test_names = {fn["name"].split(".")[-1] for i in bfcl_items for fn in i["functions"]}
    assert not fewshot_names & test_names
    queries = {m["content"] for i in bfcl_items for m in i["messages"]}
    assert not {ex["user"] for ex in cfg["fewshot"]} & queries
