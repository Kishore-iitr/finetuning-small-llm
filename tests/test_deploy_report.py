"""M5/M6 logic that decides a reported number or what the GGUF model sees."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


compare_runs = load_script("compare_runs")
sample_failures = load_script("sample_failures")
make_report = load_script("make_report")
demo = load_script("demo")


def row(id_, correct, calls=None, text="", parse_ok=True, error=None, cat="simple"):
    return {
        "id": id_,
        "category": cat,
        "correct": correct,
        "parse_ok": parse_ok,
        "hallucinated": False,
        "error": error,
        "parsed_calls": calls or [],
        "prediction": {"text": text},
    }


# --- compare_runs: HF vs GGUF agreement ---
def test_agreement_counts_same_calls_text_and_verdict():
    a = [
        row("1", True, [{"name": "f", "arguments": {"x": 1}}], "t1"),
        row("2", True, [{"name": "f", "arguments": {"x": 1}}], "t2"),
        row("3", False, [], "t3"),
        row("4", True, [], "only in a"),
    ]
    b = {
        "1": row("1", True, [{"name": "f", "arguments": {"x": 1.0}}], "t1 "),  # 1 == 1.0
        "2": row("2", False, [{"name": "f", "arguments": {"x": 2}}], "t2b"),
        "3": row("3", False, [], "t3"),
    }
    out = compare_runs.agreement(a, b)
    assert out["n"] == 3
    assert out["same_text"] == round(2 / 3, 4)  # whitespace stripped
    assert out["same_calls"] == round(2 / 3, 4)
    assert out["same_verdict"] == round(2 / 3, 4)
    assert (out["a_correct_b_wrong"], out["a_wrong_b_correct"]) == (1, 0)


def test_agreement_with_nothing_shared():
    assert compare_runs.agreement([row("1", True)], {}) == {"n": 0}


# --- sample_failures ---
def test_sample_takes_only_failures_round_robin_over_kinds():
    rows = [row(f"p{i}", False, parse_ok=False) for i in range(5)]
    rows += [row(f"w{i}", False, error="wrong_value") for i in range(5)]
    rows += [row(f"c{i}", True) for i in range(5)]
    picked = sample_failures.sample(rows, 4, seed=0)
    assert len(picked) == 4 and not any(r["correct"] for r in picked)
    kinds = [sample_failures.error_kind(r) for r in picked]
    assert kinds.count("parse_failure") == 2 and kinds.count("wrong_value") == 2
    assert sample_failures.sample(rows, 4, seed=0) == picked  # seeded
    assert len(sample_failures.sample(rows, 50, seed=0)) == 10  # never more than exist


# --- make_report: README block ---
def test_update_readme_replaces_only_the_marked_block(tmp_path, monkeypatch):
    monkeypatch.setattr(make_report, "ROOT", tmp_path)
    (tmp_path / "README.md").write_text(
        "intro\n<!-- results:start -->\nold\n<!-- results:end -->\noutro\n", encoding="utf-8"
    )
    assert make_report.update_readme("new table\n")
    text = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert text == "intro\n<!-- results:start -->\nnew table\n<!-- results:end -->\noutro\n"
    assert make_report.update_readme("again\n")  # idempotent markers
    assert "new table" not in (tmp_path / "README.md").read_text(encoding="utf-8")


def test_update_readme_without_markers_leaves_file(tmp_path, monkeypatch):
    monkeypatch.setattr(make_report, "ROOT", tmp_path)
    (tmp_path / "README.md").write_text("no markers\n", encoding="utf-8")
    assert not make_report.update_readme("x\n")
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == "no markers\n"


def test_headline_without_runs_keeps_placeholder():
    assert "No full test-set runs yet" in make_report.headline({}, {}, n_boot=10)


# --- demo: tools input ---
def test_demo_accepts_functions_or_openai_tools():
    f = {"name": "f", "parameters": {"type": "object", "properties": {}}}
    import json

    assert demo.as_tools(json.dumps([f])) == [{"type": "function", "function": f}]
    assert demo.as_tools(json.dumps(f)) == [{"type": "function", "function": f}]
    wrapped = [{"type": "function", "function": f}]
    assert demo.as_tools(json.dumps(wrapped)) == wrapped


# --- Ollama raw backend: same prompt as the HF backend ---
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


def raw_backend(tok, num_ctx=8192, num_predict=512):
    from toolcall.backends.ollama_raw import OllamaRawBackend

    b = OllamaRawBackend.__new__(OllamaRawBackend)
    b.tok, b.enable_thinking, b.model_name = tok, False, "m"
    b.num_ctx, b.num_predict, b.keep_alive, b.options = num_ctx, num_predict, "1m", {}
    return b


MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "weather in Pune?"}]
TOOLS = [{"type": "function", "function": demo.WEATHER}]


def test_ollama_raw_prompt_is_the_hf_prompt(qwen_tokenizer):
    from toolcall.backends.hf import HFBackend

    hf = SimpleNamespace(tok=qwen_tokenizer, enable_thinking=False)
    prompt = raw_backend(qwen_tokenizer).render(MSGS, TOOLS)
    assert prompt == HFBackend.render(hf, MSGS, TOOLS)
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_ollama_raw_sends_raw_and_reports_counts(qwen_tokenizer, monkeypatch):
    from toolcall.backends import Request

    b = raw_backend(qwen_tokenizer)
    sent = {}

    def fake_post(path, body):
        sent.update(path=path, body=body)
        return {
            "response": "<tool_call>{}</tool_call>",
            "prompt_eval_count": 99,
            "eval_count": 7,
            "done_reason": "stop",
        }

    monkeypatch.setattr(b, "_post", fake_post)
    g = b.generate([Request("1", MSGS, TOOLS)])[0]
    assert sent["path"] == "/api/generate" and sent["body"]["raw"] is True
    assert sent["body"]["prompt"] == b.render(MSGS, TOOLS)
    assert (g.text, g.input_tokens, g.output_tokens, g.finish_reason, g.error) == (
        "<tool_call>{}</tool_call>",
        99,
        7,
        "stop",
        None,
    )


def test_ollama_raw_refuses_prompts_that_would_be_truncated(qwen_tokenizer, monkeypatch):
    from toolcall.backends import Request

    b = raw_backend(qwen_tokenizer, num_ctx=64, num_predict=32)
    monkeypatch.setattr(b, "_post", lambda *a: pytest.fail("must not be sent"))
    g = b.generate([Request("1", MSGS, TOOLS)])[0]
    assert g.text is None and g.error.startswith("prompt too long")
