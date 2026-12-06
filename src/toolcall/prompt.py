"""The one prompt template shared by every system."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml


def load_prompt_config(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def render_call(call: dict) -> str:
    body = json.dumps({"name": call["name"], "arguments": call["arguments"]}, ensure_ascii=False)
    return f"<tool_call>\n{body}\n</tool_call>"


def render_fewshot(cfg: dict) -> str:
    parts = [cfg["fewshot_header"].strip()]
    for i, ex in enumerate(cfg["fewshot"], 1):
        answer = "\n".join(render_call(c) for c in ex["calls"]) if ex["calls"] else ex["reply"]
        parts.append(
            f"Example {i}\nFunctions: {'; '.join(ex['functions'])}\n"
            f"User: {ex['user']}\nAssistant:\n{answer}"
        )
    return "\n\n".join(parts)


def system_text(cfg: dict, fewshot: bool) -> str:
    text = cfg["system"].strip()
    if fewshot:
        text += "\n\n" + render_fewshot(cfg)
    return text


def build_messages(item: dict, cfg: dict, fewshot: bool) -> list[dict]:
    """System prompt (+ few-shot examples for B1) followed by the BFCL user turn.

    Tools are NOT written here: each backend passes them through the model's native
    mechanism (the chat template's `tools=` for HF, the `tools` field for an endpoint).
    """
    messages = [{"role": "system", "content": system_text(cfg, fewshot)}]
    for m in item["messages"]:
        if m["role"] == "system":
            messages[0]["content"] += "\n\n" + m["content"]
        else:
            messages.append({"role": m["role"], "content": m["content"]})
    return messages


def prompt_sha256(cfg: dict, fewshot: bool) -> str:
    return hashlib.sha256(system_text(cfg, fewshot).encode("utf-8")).hexdigest()
