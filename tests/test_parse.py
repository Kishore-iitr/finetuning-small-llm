from toolcall.parse import parse_structured, parse_text


def test_single_call():
    p = parse_text('<tool_call>\n{"name": "f", "arguments": {"a": 1}}\n</tool_call>')
    assert p.parse_ok and p.calls == [{"name": "f", "arguments": {"a": 1}}]


def test_parallel_calls_and_surrounding_text():
    text = (
        'Sure.\n<tool_call>\n{"name": "f", "arguments": {"a": 1}}\n</tool_call>\n'
        '<tool_call>\n{"name": "g", "arguments": {}}\n</tool_call>'
    )
    p = parse_text(text)
    assert p.parse_ok and [c["name"] for c in p.calls] == ["f", "g"]


def test_plain_text_is_a_valid_no_call():
    p = parse_text("None of these functions can do that.")
    assert p.parse_ok and p.calls == []


def test_empty_output_is_a_valid_no_call():
    assert parse_text("").parse_ok and parse_text(None).calls == []


def test_invalid_json_is_a_parse_failure():
    p = parse_text('<tool_call>{"name": "f", "arguments": {a: 1}}</tool_call>')
    assert not p.parse_ok and p.calls == [] and p.error.startswith("bad_tool_call")


def test_unclosed_tag_with_valid_json_still_parses():
    p = parse_text('<tool_call>\n{"name": "f", "arguments": {"a": 1}}')
    assert p.parse_ok and p.calls[0]["name"] == "f"


def test_truncated_call_is_a_parse_failure():
    assert not parse_text('<tool_call>\n{"name": "f", "argum').parse_ok


def test_missing_name_is_a_parse_failure():
    assert not parse_text('<tool_call>{"arguments": {}}</tool_call>').parse_ok


def test_arguments_as_json_string_and_missing_arguments():
    p = parse_text('<tool_call>{"name": "f", "arguments": "{\\"a\\": 2}"}</tool_call>')
    assert p.calls == [{"name": "f", "arguments": {"a": 2}}]
    assert parse_text('<tool_call>{"name": "f"}</tool_call>').calls == [
        {"name": "f", "arguments": {}}
    ]


def test_non_object_arguments_is_a_parse_failure():
    assert not parse_text('<tool_call>{"name": "f", "arguments": [1]}</tool_call>').parse_ok


def test_list_of_calls_in_one_block():
    p = parse_text(
        '<tool_call>[{"name": "f", "arguments": {}}, {"name": "g", "arguments": {}}]</tool_call>'
    )
    assert [c["name"] for c in p.calls] == ["f", "g"]


def test_thinking_is_ignored():
    p = parse_text('<think>maybe <tool_call>{"name": "x"}</tool_call></think>\nNo function fits.')
    assert p.parse_ok and p.calls == []
    assert parse_text("<think>\n\n</think>\n\nhello").calls == []


def test_structured_tool_calls():
    p = parse_structured([{"name": "f", "arguments": '{"a": 1}'}], "")
    assert p.parse_ok and p.calls == [{"name": "f", "arguments": {"a": 1}}]


def test_structured_bad_arguments_is_a_parse_failure():
    assert not parse_structured([{"name": "f", "arguments": "{oops"}], None).parse_ok


def test_structured_falls_back_to_text():
    p = parse_structured(None, '<tool_call>{"name": "f", "arguments": {}}</tool_call>')
    assert p.calls == [{"name": "f", "arguments": {}}]
