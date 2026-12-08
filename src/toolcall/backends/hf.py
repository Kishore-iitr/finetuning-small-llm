"""Hugging Face transformers backend (Kaggle GPUs): batched greedy decoding.

Tools go through the model's own chat template (`apply_chat_template(tools=...)`), and the
raw completion is parsed by `toolcall.parse.parse_text`. For a LoRA checkpoint pass
`adapter` (a PEFT adapter directory or Hub id).
"""

from __future__ import annotations

import time

from .base import Generation, Request

STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")


class HFBackend:
    name = "hf"

    def __init__(
        self,
        hf_id: str,
        revision: str | None = None,
        adapter: str | None = None,
        dtype: str = "float16",
        device_map: str = "auto",
        batch_size: int = 8,
        max_new_tokens: int = 512,
        enable_thinking: bool = False,
        merge_adapter: bool = True,
    ):
        import torch
        import transformers
        from packaging.version import Version
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.enable_thinking = enable_thinking
        self.tok = AutoTokenizer.from_pretrained(hf_id, revision=revision)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype_kw = (
            "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            hf_id, revision=revision, device_map=device_map, **{dtype_kw: getattr(torch, dtype)}
        )
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
            if merge_adapter:  # same outputs up to fp16 rounding, faster generation
                self.model = self.model.merge_and_unload()
        self.model.eval()
        self.stop_ids = {
            i for i in self.tok.convert_tokens_to_ids(list(STOP_TOKENS)) if i is not None and i >= 0
        }
        eos = self.model.generation_config.eos_token_id
        self.stop_ids |= set(eos if isinstance(eos, list) else [eos] if eos is not None else [])

    def render(self, messages: list[dict], tools: list[dict]) -> str:
        return self.tok.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=self.enable_thinking,
        )

    def generate(self, requests: list[Request]) -> list[Generation]:
        torch = self.torch
        prompts = [self.render(r.messages, r.tools) for r in requests]
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))  # less padding
        results: list[Generation | None] = [None] * len(prompts)
        for start in range(0, len(order), self.batch_size):
            idx = order[start : start + self.batch_size]
            enc = self.tok(
                [prompts[i] for i in idx],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(self.model.device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = self.model.generate(
                    **enc,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=self.tok.pad_token_id,
                )
            elapsed = time.perf_counter() - t0
            new_tokens = out[:, enc["input_ids"].shape[1] :]
            for row, (k, i) in zip(new_tokens.tolist(), enumerate(idx), strict=True):
                cut = next((j for j, t in enumerate(row) if t in self.stop_ids), None)
                ids = row if cut is None else row[:cut]
                results[i] = Generation(
                    text=self.tok.decode(ids, skip_special_tokens=False),
                    tool_calls=None,
                    latency_s=elapsed / len(idx),  # batch time shared equally
                    input_tokens=int(enc["attention_mask"][k].sum()),
                    output_tokens=len(ids) + (0 if cut is None else 1),
                    finish_reason="length" if cut is None else "stop",
                )
        return results  # type: ignore[return-value]
