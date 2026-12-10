"""Backends turn (messages, tools) into a raw model answer. Imports are lazy so the
local machine doesn't need torch, and Kaggle doesn't need an endpoint."""

from __future__ import annotations

from .base import Generation, Request


def make_backend(system_cfg: dict, model_cfg: dict):
    b = dict(system_cfg["backend"])
    kind = b.pop("type")
    if kind == "hf":
        from .hf import HFBackend

        return HFBackend(
            hf_id=model_cfg["hf_id"],
            revision=model_cfg.get("hf_revision"),
            enable_thinking=model_cfg.get("enable_thinking", False),
            **b,
        )
    if kind == "openai_compat":
        from .openai_compat import OpenAICompatBackend

        return OpenAICompatBackend(**b)
    if kind == "ollama_raw":
        from .ollama_raw import OllamaRawBackend

        return OllamaRawBackend(
            hf_id=model_cfg["hf_id"],
            revision=model_cfg.get("hf_revision"),
            enable_thinking=model_cfg.get("enable_thinking", False),
            **b,
        )
    raise ValueError(f"unknown backend type: {kind}")


__all__ = ["Generation", "Request", "make_backend"]
