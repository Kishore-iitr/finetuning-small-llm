"""One output parser for every system.

A model answer becomes a list of calls `[{"name": str, "arguments": dict}]`:
- `[]` with parse_ok=True is a valid "no call" (plain-text answer, no tool-call markup);
- parse_ok=False means the model tried to call a function but the call can't be read.

Raw text uses the Hermes/Qwen format the base model's chat template asks for:
`<tool_call>{"name": ..., "arguments": {...}}</tool_call>`. Servers that parse tool calls
themselves (Ollama, llama.cpp) return structured `tool_calls`, handled by `parse_structured`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

THINK_RE = re.compile(r"<think>.*?</think>", re.S)
TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|\Z)", re.S)


@dataclass
class ParsedOutput:
    calls: list[dict] = field(default_factory=list)
    parse_ok: bool = True
    error: str | None = None


def _normalize_call(obj) -> dict:
    if not isinstance(obj, dict):
        raise ValueError("call is not a JSON object")
    name = obj.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("call has no function name")
    args = obj.get("arguments", {})
    if isinstance(args, str):  # OpenAI-style: arguments as a JSON string
        args = json.loads(args) if args.strip() else {}
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise ValueError("arguments is not a JSON object")
    return {"name": name.strip(), "arguments": args}


def strip_thinking(text: str) -> str:
    text = THINK_RE.sub("", text)
    if "<think>" in text:  # unclosed thinking block (e.g. truncated): drop it
        text = text.split("<think>", 1)[0]
    return text


def parse_text(text: str | None) -> ParsedOutput:
    if not text:
        return ParsedOutput([], True)
    text = strip_thinking(text)
    blocks = TOOL_CALL_RE.findall(text)
    if not blocks:
        return ParsedOutput([], True)
    calls: list[dict] = []
    for block in blocks:
        try:
            obj = json.loads(block.strip())
            for one in obj if isinstance(obj, list) else [obj]:
                calls.append(_normalize_call(one))
        except ValueError as e:  # includes json.JSONDecodeError
            return ParsedOutput([], False, f"bad_tool_call: {e}")
    if not calls:
        return ParsedOutput([], False, "bad_tool_call: empty")
    return ParsedOutput(calls, True)


def parse_structured(tool_calls: list[dict] | None, text: str | None) -> ParsedOutput:
    """Server-parsed calls ([{"name", "arguments"}]); falls back to the text if there are none."""
    if not tool_calls:
        return parse_text(text)
    try:
        return ParsedOutput([_normalize_call(tc) for tc in tool_calls], True)
    except ValueError as e:
        return ParsedOutput([], False, f"bad_tool_call: {e}")
