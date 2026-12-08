"""Turn a training record into the same chat the eval harness sends, plus the target answer.

Training and eval share `build_messages` (same system prompt) and the model's own chat
template, so the prompt a fine-tuned model sees at eval time is byte-identical to the
prompt it was trained on.
"""

from __future__ import annotations

from .prompt import build_messages


def to_chat(record: dict, prompt_cfg: dict) -> dict:
    """{"messages": [system, user, assistant], "tools": [...]} for one training record."""
    messages = build_messages(
        {"messages": [{"role": "user", "content": record["query"]}]}, prompt_cfg, fewshot=False
    )
    if record["answer"]:
        assistant = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in record["answer"]
            ],
        }
    else:
        assistant = {"role": "assistant", "content": record["reply"]}
    return {"messages": [*messages, assistant], "tools": record["tools"]}


def prompt_and_completion(tokenizer, chat: dict, enable_thinking: bool = False) -> tuple[str, str]:
    """Render with the chat template: prompt = what the eval backend sends; completion = target."""
    prompt = tokenizer.apply_chat_template(
        chat["messages"][:-1],
        tools=chat["tools"],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=enable_thinking,
    )
    full = tokenizer.apply_chat_template(
        chat["messages"], tools=chat["tools"], tokenize=False, enable_thinking=enable_thinking
    )
    if not full.startswith(prompt):
        raise ValueError("chat template: the full conversation does not start with the prompt")
    return prompt, full[len(prompt) :]


def render_prompt(tokenizer, record: dict, prompt_cfg: dict, enable_thinking: bool = False) -> str:
    """The prompt text the eval backend sends for this record (GRPO samples from it)."""
    chat = to_chat(record, prompt_cfg)
    return tokenizer.apply_chat_template(
        chat["messages"][:-1],
        tools=chat["tools"],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=enable_thinking,
    )
