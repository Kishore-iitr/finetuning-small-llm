from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Request:
    id: str
    messages: list[dict]
    tools: list[dict]  # OpenAI-style: [{"type": "function", "function": {...}}]


@dataclass
class Generation:
    text: str | None  # raw assistant text
    tool_calls: list[dict] | None  # server-parsed calls [{"name", "arguments"}], if any
    latency_s: float
    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str | None = None
    error: str | None = None  # backend/transport failure (scored as a parse failure)
