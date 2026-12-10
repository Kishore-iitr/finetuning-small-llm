"""Ollama in raw mode, for the GGUF models on the laptop (S2-q4).

The prompt is rendered with the Hugging Face tokenizer's own chat template, exactly as the
HF backend (and training) render it, and sent with `raw: true`, so Ollama applies no
template of its own. This removes the chat-template mismatch PROJECT.md warns about: the
GGUF model sees byte-identical prompts. The raw completion goes through the same parser.

One request at a time, so `latency_s` is the real per-request wall time. A warm-up request
(not recorded) loads the model first. `info()` records the Ollama version and the model's
digest, size and quantization for the run config.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from .base import Generation, Request

STOP = ["<|im_end|>", "<|endoftext|>"]


class OllamaRawBackend:
    name = "ollama_raw"

    def __init__(
        self,
        model_name: str,
        hf_id: str,
        revision: str | None = None,
        enable_thinking: bool = False,
        base_url: str | None = None,
        base_url_env: str = "OLLAMA_URL",
        num_predict: int = 512,
        num_ctx: int = 8192,
        temperature: float = 0.0,
        seed: int = 0,
        keep_alive: str = "30m",
        timeout_s: float = 600.0,
        warmup: bool = True,
    ):
        from transformers import AutoTokenizer  # tokenizer only; no torch needed

        self.model_name = model_name
        self.enable_thinking = enable_thinking
        self.url = (base_url or os.environ.get(base_url_env) or "http://localhost:11434").rstrip(
            "/"
        )
        self.num_predict, self.num_ctx = num_predict, num_ctx
        self.options = {
            "temperature": temperature,
            "seed": seed,
            "num_predict": num_predict,
            "num_ctx": num_ctx,
            "stop": STOP,
        }
        self.keep_alive, self.timeout_s = keep_alive, timeout_s
        self.tok = AutoTokenizer.from_pretrained(hf_id, revision=revision)
        if warmup:
            self._post("/api/generate", self._body("Hello"))

    # --- HTTP ---
    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(
            self.url + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(self.url + path, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _body(self, prompt: str) -> dict:
        return {
            "model": self.model_name,
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": self.options,
        }

    # --- interface ---
    def render(self, messages: list[dict], tools: list[dict]) -> str:
        return self.tok.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=self.enable_thinking,
        )

    def info(self) -> dict:
        """Ollama version and the model's digest/size/quantization (recorded in the run)."""
        out: dict = {"backend": self.name, "url": self.url, "options": self.options}
        try:
            out["ollama_version"] = self._get("/api/version").get("version")
            for m in self._get("/api/tags").get("models", []):
                if m.get("name") == self.model_name or m.get("model") == self.model_name:
                    out["model_digest"] = m.get("digest")
                    out["model_size_bytes"] = m.get("size")
                    details = m.get("details") or {}
                    out["quantization_level"] = details.get("quantization_level")
                    out["format"] = details.get("format")
                    out["parameter_size"] = details.get("parameter_size")
            ps = self._get("/api/ps").get("models", [])
            out["size_vram_bytes"] = next(
                (m.get("size_vram") for m in ps if m.get("name") == self.model_name), None
            )
        except (urllib.error.URLError, OSError, ValueError) as e:
            out["info_error"] = f"{type(e).__name__}: {e}"[:200]
        return out

    def generate(self, requests: list[Request]) -> list[Generation]:
        out: list[Generation] = []
        for r in requests:
            prompt = self.render(r.messages, r.tools)
            n_prompt = len(self.tok(prompt, add_special_tokens=False)["input_ids"])
            if n_prompt + self.num_predict > self.num_ctx:  # Ollama would truncate silently
                out.append(
                    Generation(
                        None, None, 0.0, n_prompt, 0, error=f"prompt too long: {n_prompt} tokens"
                    )
                )
                continue
            t0 = time.perf_counter()
            try:
                resp = self._post("/api/generate", self._body(prompt))
            except (urllib.error.URLError, OSError, ValueError) as e:
                err = f"{type(e).__name__}: {e}"[:300]
                out.append(Generation(None, None, time.perf_counter() - t0, error=err))
                continue
            elapsed = time.perf_counter() - t0
            out.append(
                Generation(
                    text=resp.get("response", ""),
                    tool_calls=None,
                    latency_s=elapsed,
                    input_tokens=int(resp.get("prompt_eval_count") or n_prompt),
                    output_tokens=int(resp.get("eval_count") or 0),
                    finish_reason="length" if resp.get("done_reason") == "length" else "stop",
                )
            )
        return out
