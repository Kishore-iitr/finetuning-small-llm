"""SFT examples: loss only on the completion, prompt tokens identical to the eval prompt."""

from pathlib import Path

import pytest
import yaml

from toolcall.prompt import load_prompt_config
from toolcall.sft import IGNORE_INDEX, PadCollator, encode_example

ROOT = Path(__file__).resolve().parents[1]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
CALL = {
    "query": "Weather in Paris?",
    "tools": TOOLS,
    "answer": [{"name": "get_weather", "arguments": {"city": "Paris"}}],
    "reply": None,
}
NOCALL = {"query": "Book a taxi.", "tools": TOOLS, "answer": [], "reply": "No tool fits."}


class FakeTokenizer:
    """One token per character; a minimal chat template with the same prefix property."""

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, **_):
        text = "".join(
            f"<{m['role']}>{m.get('content') or ''}{m.get('tool_calls', '')}\n" for m in messages
        )
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [ord(c) for c in text]}


@pytest.fixture(scope="module")
def cfg():
    return load_prompt_config(ROOT / "configs/prompt.yaml")


def test_loss_only_on_completion(cfg):
    tok = FakeTokenizer()
    ex = encode_example(tok, NOCALL, cfg, max_len=10_000)
    labels, ids = ex["labels"], ex["input_ids"]
    n_prompt = sum(t == IGNORE_INDEX for t in labels)
    assert labels[:n_prompt] == [IGNORE_INDEX] * n_prompt
    assert IGNORE_INDEX not in labels[n_prompt:]
    assert labels[n_prompt:] == ids[n_prompt:]
    target = "".join(chr(t) for t in labels[n_prompt:])
    assert target == "No tool fits."  # the template's trailing newline is dropped


def test_too_long_is_dropped(cfg):
    tok = FakeTokenizer()
    n = len(encode_example(tok, CALL, cfg, max_len=10_000)["input_ids"])
    assert encode_example(tok, CALL, cfg, max_len=n) is not None
    assert encode_example(tok, CALL, cfg, max_len=n - 1) is None


def test_pad_collator():
    torch = pytest.importorskip("torch")
    batch = [{"input_ids": [5, 6, 7], "labels": [-100, 6, 7]}, {"input_ids": [1], "labels": [1]}]
    out = PadCollator(pad_id=0)(batch)
    assert out["input_ids"].shape == (2, 8) and out["input_ids"].dtype == torch.long
    assert out["input_ids"][1].tolist() == [1] + [0] * 7
    assert out["labels"][0].tolist() == [-100, 6, 7] + [-100] * 5
    assert out["attention_mask"].sum(dim=1).tolist() == [3, 1]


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
def test_qwen_prompt_tokens_match_eval(cfg, qwen_tokenizer, record):
    from types import SimpleNamespace

    from toolcall.backends.hf import HFBackend
    from toolcall.chat_format import to_chat

    tok = qwen_tokenizer
    ex = encode_example(tok, record, cfg, max_len=4096)
    n_prompt = sum(t == IGNORE_INDEX for t in ex["labels"])
    chat = to_chat(record, cfg)
    eval_prompt = HFBackend.render(
        SimpleNamespace(tok=tok, enable_thinking=False), chat["messages"][:-1], chat["tools"]
    )
    # the eval backend tokenizes the rendered prompt with add_special_tokens=False
    assert ex["input_ids"][:n_prompt] == tok(eval_prompt, add_special_tokens=False)["input_ids"]
    target = tok.decode(ex["labels"][n_prompt:])
    assert target.endswith("<|im_end|>")
    assert ex["labels"][-1] == tok.convert_tokens_to_ids("<|im_end|>")
    if record["answer"]:
        assert target.startswith("<tool_call>")
    else:
        assert target == record["reply"] + "<|im_end|>"
