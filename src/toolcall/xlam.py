"""Convert xLAM-60k rows into the tool format every backend receives.

An xLAM row has `query` (str), `tools` and `answers` (JSON strings). Tools describe
parameters as a flat dict with Python-style types ("str", "int, optional", "List[int]")
and an optional "default"; they become JSON-schema tools exactly like the BFCL ones.
"""

from __future__ import annotations

import json
import re

from .schema import convert_schema, sanitize_name

_TYPE_MAP = {
    "str": "string",
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "tuple": "array",
    "set": "array",
    "dict": "object",
    "object": "object",
    "any": "string",
}
_NUMERIC = {"integer", "number"}


def _split_top_level(s: str) -> list[str]:
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
            continue
        depth += ch == "["
        depth -= ch == "]"
        cur += ch
    return [p for p in [*parts, cur.strip()] if p]


def convert_type(type_str) -> tuple[dict, bool]:
    """xLAM type string -> (JSON schema, optional?).

    "int", "List[int]", "str, optional", "int, default=5", "Optional[float]",
    "Union[int, float]", "typing.Dict[str, Any]". Unknown types become strings.
    """
    if not isinstance(type_str, str) or not type_str.strip():
        return {"type": "string"}, False
    base, *flags = _split_top_level(type_str)
    optional = any(f.lower().startswith(("optional", "default")) for f in flags)
    m = re.match(r"^([A-Za-z_.]+)\s*(?:\[(.*)\])?$", base)
    if not m:
        return {"type": "string"}, optional
    head, inner = m.group(1).lower().rsplit(".", 1)[-1], m.group(2)
    if head == "optional" and inner:
        schema, _ = convert_type(inner)
        return schema, True
    if head == "union" and inner:
        types = {convert_type(p)[0]["type"] for p in _split_top_level(inner)}
        return {"type": "number" if types <= _NUMERIC else "string"}, optional
    schema = {"type": _TYPE_MAP.get(head, "string")}
    if schema["type"] == "array" and inner:
        schema["items"] = convert_type(_split_top_level(inner)[0])[0]
    return schema, optional


def convert_parameters(params) -> dict:
    if not params:
        return {"type": "object", "properties": {}, "required": []}
    if (
        isinstance(params, dict)
        and params.get("type") in ("object", "dict")
        and "properties" in params
    ):
        return convert_schema(params)  # already a JSON schema
    properties, required = {}, []
    for name, spec in params.items():
        spec = spec if isinstance(spec, dict) else {"type": str(spec)}
        schema, optional = convert_type(spec.get("type"))
        for key in ("description", "enum", "default"):
            if key in spec:
                schema[key] = spec[key]
        properties[name] = schema
        if not optional and "default" not in spec:
            required.append(name)
    return {"type": "object", "properties": properties, "required": required}


def convert_tool(tool: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": sanitize_name(tool["name"]),
            "description": tool.get("description", ""),
            "parameters": convert_parameters(tool.get("parameters")),
        },
    }


def _parse(value):
    return json.loads(value) if isinstance(value, str) else value


def convert_row(row: dict) -> dict:
    """xLAM row -> {source_id, query, tools, answer}. Raises ValueError if unusable."""
    query = row.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("empty query")
    tools_raw, answers_raw = _parse(row["tools"]), _parse(row["answers"])
    if not isinstance(tools_raw, list) or not tools_raw:
        raise ValueError("no tools")
    if not isinstance(answers_raw, list) or not answers_raw:
        raise ValueError("no answers")
    tools = [convert_tool(t) for t in tools_raw]
    names = [t["function"]["name"] for t in tools]
    if len(set(names)) != len(names):
        raise ValueError("duplicate tool names")
    answer = []
    for a in answers_raw:
        args = _parse(a.get("arguments")) or {}
        if not isinstance(args, dict):
            raise ValueError("arguments not an object")
        answer.append({"name": sanitize_name(a["name"]), "arguments": args})
    if any(a["name"] not in names for a in answer):
        raise ValueError("answer calls a function that is not in the tools")
    return {"source_id": row["id"], "query": query.strip(), "tools": tools, "answer": answer}
