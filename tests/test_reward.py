import json

import pytest

from toolcall.reward import COMPONENTS, SPEC_WEIGHTS, components, total

TOOLS = {"get_weather", "convert"}
GOLD = [
    {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}},
    {"name": "convert", "arguments": {"amount": 10, "to": "EUR"}},
]


def out(*calls):
    return "".join(f"<tool_call>\n{json.dumps(c)}\n</tool_call>\n" for c in calls) + "<|im_end|>"


def reward(text, gold=GOLD):
    return total(components(text, gold, TOOLS), SPEC_WEIGHTS)


def test_perfect_call_scores_one_in_any_order():
    assert reward(out(*GOLD)) == pytest.approx(1.0)
    assert reward(out(GOLD[1], GOLD[0])) == pytest.approx(1.0)


def test_values_are_type_normalized():
    c = {"name": "get_weather", "arguments": {"city": " Paris ", "days": 3.0}}
    assert reward(out(c), [GOLD[0]]) == pytest.approx(1.0)
    c_bool = {"name": "get_weather", "arguments": {"city": "Paris", "days": True}}
    # True != 1: half of the arguments match -> 0.2 + 0.3 + 0.5 * 0.5
    assert reward(
        out(c_bool), [{"name": "get_weather", "arguments": {"city": "Paris", "days": 1}}]
    ) == (pytest.approx(0.75))


def test_partial_arguments_and_missing_call():
    half = {"name": "get_weather", "arguments": {"city": "Paris", "days": 5}}
    # one of two calls: names differ (0), 1 of 4 gold triples matched
    assert reward(out(half)) == pytest.approx(0.2 + 0.5 * 0.25)
    # both calls, one wrong value: names right, 3 of 4 triples
    assert reward(out(half, GOLD[1])) == pytest.approx(0.2 + 0.3 + 0.5 * 0.75)


def test_extra_arguments_cost_reward():
    extra = {"name": "convert", "arguments": {"amount": 10, "to": "EUR", "round": True}}
    # 2 gold triples matched / (2 gold + 1 extra)
    assert components(out(extra), [GOLD[1]], TOOLS)["args"] == pytest.approx(2 / 3)
    assert reward(out(extra), [GOLD[1]]) == pytest.approx(0.2 + 0.3 + 0.5 * 2 / 3)
    # a wrong value is not an extra argument: same score as before the penalty
    wrong = {"name": "convert", "arguments": {"amount": 10, "to": "GBP"}}
    assert components(out(wrong), [GOLD[1]], TOOLS)["args"] == pytest.approx(0.5)
    # an argument added to a call whose gold has none: args 0, name still right
    gold0 = [{"name": "convert", "arguments": {}}]
    comp = components(out({"name": "convert", "arguments": {"page": 1}}), gold0, TOOLS)
    assert (comp["args"], comp["name"]) == (0.0, 1.0)


def test_first_run_rule_left_extra_arguments_free():
    extra = {"name": "convert", "arguments": {"amount": 10, "to": "EUR", "round": True}}
    comp = components(out(extra), [GOLD[1]], TOOLS, extra_arg_penalty=False)
    assert comp["args"] == pytest.approx(1.0)


def test_duplicate_calls_dont_double_count():
    # gold calls get_weather once; calling it twice can't match its triples twice,
    # and the second call's arguments are extra
    w = GOLD[0]
    assert components(out(w, w), [w], TOOLS)["args"] == pytest.approx(2 / 4)
    assert components(out(w, w), [w], TOOLS, extra_arg_penalty=False)["args"] == 1.0
    assert components(out(w, w), [w], TOOLS)["name"] == 0.0


def test_hallucinated_function_is_penalized():
    c = {"name": "get_wether", "arguments": {"city": "Paris"}}
    comp = components(out(c), [GOLD[0]], TOOLS)
    assert comp["hallucination"] == 1.0 and comp["name"] == 0.0
    assert total(comp, SPEC_WEIGHTS) == pytest.approx(0.2 - 0.2)


def test_refusing_a_call_item_and_unparsable_output_score_zero():
    assert reward("None of the tools can do that.<|im_end|>") == 0.0
    assert reward("<tool_call>\n{not json}\n</tool_call>") == 0.0
    assert reward("") == 0.0


def test_gold_without_arguments_uses_the_name_score():
    gold = [{"name": "convert", "arguments": {}}]
    assert reward(out({"name": "convert", "arguments": {}}), gold) == pytest.approx(1.0)
    assert reward(out({"name": "get_weather", "arguments": {}}), gold) == pytest.approx(0.2)


def test_nocall_items():
    assert reward("I can't help with that using these tools.<|im_end|>", []) == 1.0
    assert reward(out(GOLD[0]), []) == 0.0
    assert reward("<tool_call>\n{broken\n</tool_call>", []) == 0.0  # must parse
    comp = components("No tool fits.", [], TOOLS)
    assert [k for k in COMPONENTS if comp[k] is not None] == ["nocall"]


def test_thinking_block_is_ignored_like_in_the_eval():
    assert reward("<think>\nhmm\n</think>\n\n" + out(*GOLD)) == pytest.approx(1.0)


def test_trl_reward_functions_follow_trls_calling_convention():
    from toolcall.reward import trl_reward_functions

    fns = trl_reward_functions()
    assert [f.__name__ for f in fns] == list(COMPONENTS)
    completions = [out(GOLD[0]), "No tool fits.<|im_end|>"]
    kw = {
        "prompts": ["p1", "p2"],
        "completions": completions,
        "gold": [json.dumps([GOLD[0]]), json.dumps([])],
        "tool_names": [json.dumps(sorted(TOOLS))] * 2,
        "kind": ["call", "nocall_single"],  # extra columns arrive too and are ignored
    }
    scores = {f.__name__: f(**kw) for f in fns}
    assert scores["format"] == [1.0, None] and scores["args"] == [1.0, None]
    assert scores["nocall"] == [None, 1.0]
    extra = {"name": "get_weather", "arguments": {**GOLD[0]["arguments"], "unit": "C"}}
    kw["completions"] = [out(extra), "No tool fits.<|im_end|>"]
    assert trl_reward_functions()[2](**kw)[0] == pytest.approx(2 / 3)
    assert trl_reward_functions(extra_arg_penalty=False)[2](**kw)[0] == 1.0
    weighted = [
        sum(SPEC_WEIGHTS[k] * scores[k][i] for k in COMPONENTS if scores[k][i] is not None)
        for i in range(2)
    ]
    assert weighted == [pytest.approx(1.0), pytest.approx(1.0)]
