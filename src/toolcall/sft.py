"""LoRA SFT examples: the eval prompt, tokenized exactly as the eval backend does, plus the
target completion. The loss is on the completion tokens only (prompt labels = -100)."""

from __future__ import annotations

from .chat_format import prompt_and_completion, to_chat

IGNORE_INDEX = -100


def encode_example(
    tokenizer, record: dict, prompt_cfg: dict, max_len: int, enable_thinking: bool = False
) -> dict | None:
    """{"input_ids", "labels"} for one training record, or None if longer than max_len.

    Prompt and completion are tokenized separately, as at eval time: the backend tokenizes
    the rendered prompt (add_special_tokens=False) and the model continues from there.
    The completion ends at <|im_end|> (the template's trailing newline is dropped).
    """
    prompt, completion = prompt_and_completion(
        tokenizer, to_chat(record, prompt_cfg), enable_thinking=enable_thinking
    )
    completion = completion.rstrip("\n")
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(c_ids) > max_len:
        return None
    return {"input_ids": p_ids + c_ids, "labels": [IGNORE_INDEX] * len(p_ids) + c_ids}


class PadCollator:
    """Right-pad a batch to a multiple of 8: pad id for inputs, -100 for labels."""

    def __init__(self, pad_id: int, multiple_of: int = 8):
        self.pad_id = pad_id
        self.multiple_of = multiple_of

    def __call__(self, batch: list[dict]) -> dict:
        import torch

        n = max(len(b["input_ids"]) for b in batch)
        n = -(-n // self.multiple_of) * self.multiple_of
        ids, labels, mask = [], [], []
        for b in batch:
            pad = n - len(b["input_ids"])
            ids.append(b["input_ids"] + [self.pad_id] * pad)
            labels.append(b["labels"] + [IGNORE_INDEX] * pad)
            mask.append([1] * len(b["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }
