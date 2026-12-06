"""OpenAI-compatible chat endpoint (Ollama or llama.cpp server), used for GGUF models.

The server applies the model's chat template (with `tools`) and usually parses tool calls
itself; `toolcall.parse.parse_structured` handles both parsed calls and raw text.
One request at a time, so latency is per request.
"""

from __future__ import annotations

import os
import time

from .base import Generation, Request


class OpenAICompatBackend:
    name = "openai_compat"

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        base_url_env: str = "OPENAI_COMPAT_BASE_URL",
        api_key_env: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        extra_body: dict | None = None,
        timeout_s: float = 300.0,
    ):
        import openai

        self.openai = openai
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.extra_body = extra_body or None
        url = base_url or os.environ.get(base_url_env) or "http://localhost:11434/v1"
        key = (os.environ.get(api_key_env) if api_key_env else None) or "not-needed"
        self.client = openai.OpenAI(base_url=url, api_key=key, timeout=timeout_s, max_retries=1)

    def generate(self, requests: list[Request]) -> list[Generation]:
        out: list[Generation] = []
        for r in requests:
            t0 = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=r.messages,
                    tools=r.tools,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    extra_body=self.extra_body,
                )
            except (self.openai.APIConnectionError, self.openai.APIStatusError) as e:
                err = f"{type(e).__name__}: {e}"[:300]
                out.append(Generation(None, None, time.perf_counter() - t0, error=err))
                continue
            elapsed = time.perf_counter() - t0
            choice = resp.choices[0]
            calls = [
                {"name": tc.function.name, "arguments": tc.function.arguments}
                for tc in (choice.message.tool_calls or [])
            ]
            usage = resp.usage
            out.append(
                Generation(
                    text=choice.message.content,
                    tool_calls=calls or None,
                    latency_s=elapsed,
                    input_tokens=usage.prompt_tokens if usage else 0,
                    output_tokens=usage.completion_tokens if usage else 0,
                    finish_reason=choice.finish_reason,
                )
            )
        return out
