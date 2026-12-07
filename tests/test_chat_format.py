"""Training examples must use exactly the prompt the eval harness sends."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from toolcall.chat_format import prompt_and_completion, to_chat
from toolcall.parse import parse_text
from toolcall.prompt import build_messages, load_prompt_config

ROOT = Path(__file__).resolve().parents[1]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City."}},
                "required": ["city"],
            },
        },
    }
]
CALL = {
    "query": "Weather in Paris and in Rome?",
    "tools": TOOLS,
    "answer": [
        {"name": "get_weather", "arguments": {"city": "Paris"}},
        {"name": "get_weather", "arguments": {"city": "Rome"}},
    ],
    "reply": None,
}
NOCALL = {"query": "Book me a taxi.", "tools": TOOLS, "answer": [], "reply": "No tool fits."}


@pytest.fixture(scope="module")
def cfg():
    return load_prompt_config(ROOT / "configs/prompt.yaml")


def test_to_chat_matches_eval_messages(cfg):
    chat = to_chat(CALL, cfg)
    eval_messages = build_messages(
        {"messages": [{"role": "user", "content": CALL["query"]}]}, cfg, fewshot=False
    )
    assert chat["messages"][:-1] == eval_messages
    assert chat["tools"] == TOOLS
    assistant = chat["messages"][-1]
    assert assistant["role"] == "assistant" and assistant["content"] == ""
    assert [tc["function"] for tc in assistant["tool_calls"]] == CALL["answer"]


def test_to_chat_nocall(cfg):
    assistant = to_chat(NOCALL, cfg)["messages"][-1]
    assert assistant == {"role": "assistant", "content": "No tool fits."}


@pytest.fixture(scope="module")
def qwen_tokenizer():
    transformers = pytest.importorskip("transformers")
    base = yaml.safe_load((ROOT / "configs/models.yaml").read_text(encoding="utf-8"))["base"]
    try:
        return transformers.AutoTokenizer.from_pretrained(
            base["hf_id"], revision=base["hf_revision"], local_files_only=True
        )
    except OSError:
        pytest.skip("Qwen3 tokenizer not in the local Hugging Face cache")


@pytest.mark.parametrize("record", [CALL, NOCALL], ids=["call", "nocall"])
def test_template_prompt_is_eval_prompt_and_completion_round_trips(cfg, qwen_tokenizer, record):
    from toolcall.backends.hf import HFBackend

    chat = to_chat(record, cfg)
    prompt, completion = prompt_and_completion(qwen_tokenizer, chat)
    backend = SimpleNamespace(tok=qwen_tokenizer, enable_thinking=False)
    assert prompt == HFBackend.render(backend, chat["messages"][:-1], chat["tools"])
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert completion.rstrip("\n").endswith("<|im_end|>")
    parsed = parse_text(completion)
    assert parsed.parse_ok and parsed.calls == record["answer"]
    if not record["answer"]:
        assert completion.startswith(record["reply"])
