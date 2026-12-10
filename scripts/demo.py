"""Gradio demo: the fine-tuned model (S2-q4, Ollama on the laptop) next to the base model.

Type a request and edit the tools (JSON); both models get the eval's exact prompt (same
system prompt, HF chat template, sent raw to Ollama) and the output goes through the eval's
parser. The base model is Ollama's qwen3:1.7b (also Q4_K_M), so the two columns differ only
by the fine-tuning. Nothing leaves the machine.

Needs Ollama running with toolcall-s2:q4_k_m (scripts/export_gguf.py) and, for the
comparison, `ollama pull qwen3:1.7b`. Then:
  uv sync --extra hf --extra demo
  uv run scripts/demo.py            # http://127.0.0.1:7860
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolcall.backends import Request  # noqa: E402
from toolcall.backends.ollama_raw import OllamaRawBackend  # noqa: E402
from toolcall.parse import parse_structured  # noqa: E402
from toolcall.prompt import load_prompt_config, system_text  # noqa: E402

WEATHER = {
    "name": "get_weather",
    "description": "Current weather for a city.",
    "parameters": {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "City name"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        },
        "required": ["city"],
    },
}
FLIGHTS = {
    "name": "search_flights",
    "description": "Search one-way flights.",
    "parameters": {
        "type": "object",
        "properties": {
            "origin": {"type": "string", "description": "IATA code"},
            "destination": {"type": "string", "description": "IATA code"},
            "date": {"type": "string", "description": "YYYY-MM-DD"},
            "passengers": {"type": "integer"},
        },
        "required": ["origin", "destination", "date"],
    },
}
CONVERT = {
    "name": "convert_currency",
    "description": "Convert an amount between currencies.",
    "parameters": {
        "type": "object",
        "properties": {
            "amount": {"type": "number"},
            "from_currency": {"type": "string"},
            "to_currency": {"type": "string"},
        },
        "required": ["amount", "from_currency", "to_currency"],
    },
}
# Hand-written examples (not from BFCL or xLAM): one call, a choice among tools, parallel
# calls, and a request no tool can serve (the right answer is no call).
EXAMPLES = [
    ["What's the weather in Chennai right now, in celsius?", [WEATHER, FLIGHTS]],
    ["Find me a flight from BLR to DEL on 2027-01-15 for 2 people.", [WEATHER, FLIGHTS]],
    ["Convert 120 USD to INR and 50 EUR to GBP.", [CONVERT, WEATHER]],
    ["Write a haiku about the monsoon.", [WEATHER, FLIGHTS, CONVERT]],
]


def as_tools(text: str) -> list[dict]:
    """A JSON list of functions ({name, description, parameters}) or of OpenAI tools."""
    data = json.loads(text)
    if isinstance(data, dict):
        data = [data]
    return [t if t.get("type") == "function" else {"type": "function", "function": t} for t in data]


def show(backend: OllamaRawBackend | None, messages: list[dict], tools: list[dict]):
    if backend is None:
        return "(not loaded)", None
    g = backend.generate([Request(id="demo", messages=messages, tools=tools)])[0]
    if g.error:
        return f"error: {g.error}", None
    parsed = parse_structured(g.tool_calls, g.text)  # the eval's parser
    calls = parsed.calls if parsed.parse_ok else None
    info = f"{g.latency_s:.2f} s, {g.output_tokens} tokens"
    verdict = (
        "no call (plain-text reply)"
        if parsed.parse_ok and not parsed.calls
        else f"{len(parsed.calls)} call(s)"
        if parsed.parse_ok
        else "unparseable output"
    )
    return f"{g.text}\n\n[{verdict}; {info}]", calls


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="toolcall-s2:q4_k_m")
    ap.add_argument("--base-model", default=None, help="default: models.yaml base.ollama_tag")
    ap.add_argument("--no-base", action="store_true", help="only the fine-tuned model")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="public gradio.live link")
    args = ap.parse_args()

    import gradio as gr

    models = yaml.safe_load((ROOT / "configs/models.yaml").read_text(encoding="utf-8"))["base"]
    common = dict(hf_id=models["hf_id"], revision=models["hf_revision"], enable_thinking=False)
    tuned = OllamaRawBackend(model_name=args.model, **common)
    base = (
        None
        if args.no_base
        else OllamaRawBackend(model_name=args.base_model or models["ollama_tag"], **common)
    )
    system = system_text(load_prompt_config(ROOT / "configs/prompt.yaml"), fewshot=False)

    def run(query: str, tools_json: str):
        try:
            tools = as_tools(tools_json)
        except (json.JSONDecodeError, AttributeError) as e:
            msg = f"Tools must be a JSON list of functions: {e}"
            return msg, None, msg, None
        messages = [{"role": "system", "content": system}, {"role": "user", "content": query}]
        return (*show(tuned, messages, tools), *show(base, messages, tools))

    with gr.Blocks(title="Qwen3-1.7B function calling") as app:
        gr.Markdown(
            "## Qwen3-1.7B fine-tuned for function calling (SFT + GRPO, 4-bit GGUF)\n"
            "Both models run locally in Ollama with the evaluation's exact prompt. "
            "The right answer to a request no tool can serve is **no call**."
        )
        with gr.Row():
            query = gr.Textbox(label="Request", lines=2, scale=2)
            tools = gr.Code(label="Tools (JSON)", language="json", lines=14)
        go = gr.Button("Run", variant="primary")
        with gr.Row():
            with gr.Column():
                gr.Markdown(f"**Fine-tuned** (`{args.model}`)")
                t_raw = gr.Textbox(label="Raw output", lines=6)
                t_calls = gr.JSON(label="Parsed calls")
            with gr.Column(visible=base is not None):
                gr.Markdown(f"**Base** (`{args.base_model or models['ollama_tag']}`)")
                b_raw = gr.Textbox(label="Raw output", lines=6)
                b_calls = gr.JSON(label="Parsed calls")
        gr.Examples([[q, json.dumps(t, indent=1)] for q, t in EXAMPLES], inputs=[query, tools])
        go.click(run, [query, tools], [t_raw, t_calls, b_raw, b_calls])
        query.submit(run, [query, tools], [t_raw, t_calls, b_raw, b_calls])
    app.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
