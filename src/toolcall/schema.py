"""Convert BFCL function docs into the JSON-schema tool format every backend receives."""

from __future__ import annotations

import re

# BFCL's Python type names -> JSON Schema (same mapping BFCL uses for function-calling models).
GORILLA_TO_JSONSCHEMA: dict[str, str] = {
    "integer": "integer",
    "number": "number",
    "float": "number",
    "string": "string",
    "boolean": "boolean",
    "bool": "boolean",
    "array": "array",
    "list": "array",
    "tuple": "array",
    "dict": "object",
    "object": "object",
    "any": "string",
}

_NESTED_KEYS = ("items", "additionalProperties", "anyOf", "oneOf", "allOf")


def convert_schema(node):
    """Recursively map BFCL `type` names to JSON Schema; everything else is copied unchanged."""
    if isinstance(node, list):
        return [convert_schema(x) for x in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for key, value in node.items():
        if key == "type" and isinstance(value, str):
            out[key] = GORILLA_TO_JSONSCHEMA.get(value, value)
        elif key == "properties" and isinstance(value, dict):
            out[key] = {name: convert_schema(prop) for name, prop in value.items()}
        elif key in _NESTED_KEYS:
            out[key] = convert_schema(value)
        else:
            out[key] = value
    return out


def sanitize_name(name: str) -> str:
    """Tool names shown to every system: only [A-Za-z0-9_-] (BFCL names contain dots)."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)[:64]


def build_tools(functions: list[dict]) -> tuple[list[dict], dict[str, str]]:
    """Return (OpenAI-style tool list, {shown name: original BFCL name})."""
    tools: list[dict] = []
    name_map: dict[str, str] = {}
    for fn in functions:
        shown = sanitize_name(fn["name"])
        if name_map.get(shown, fn["name"]) != fn["name"]:
            raise ValueError(f"tool name collision after sanitizing: {fn['name']} -> {shown}")
        name_map[shown] = fn["name"]
        params = convert_schema(fn.get("parameters") or {"type": "dict", "properties": {}})
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": shown,
                    "description": fn.get("description", ""),
                    "parameters": params,
                },
            }
        )
    return tools, name_map
