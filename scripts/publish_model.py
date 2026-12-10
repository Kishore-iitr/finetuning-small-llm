"""M6: build the Hugging Face model repo (LoRA adapter + Q4_K_M GGUF + model card).

By default this only builds exports/hub_model/ for you to read: the model card (README.md)
with the results from results/headline.md (written by scripts/make_report.py, so every
number comes from the run files), the S2 adapter and the GGUF that Ollama quantized.
Nothing is uploaded until you pass --push. The repo is public unless you pass --private.

Run after scripts/export_gguf.py, the S2-q4 eval and scripts/make_report.py:
  uv run scripts/publish_model.py                                     # build and read
  uv run scripts/publish_model.py --push --repo-id <user>/<name>     # upload
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

GITHUB = "https://github.com/Kishore-iitr/finetuning-small-llm"
GGUF_NAME = "qwen3-1.7b-toolcall-Q4_K_M.gguf"


def card(repo_id: str, base: dict, data: dict, export: dict, headline: str) -> str:
    sel = export.get("adapter", {})
    q4 = next((m for m in export.get("ollama", {}).get("models", []) if "q4" in m["tag"]), {})
    return f"""---
license: apache-2.0
base_model: {base["hf_id"]}
library_name: peft
pipeline_tag: text-generation
tags: [function-calling, tool-use, lora, grpo, gguf, qwen3]
datasets: [{data["repo_id"]}]
---

# {repo_id.split("/")[-1]}

[{base["hf_id"]}](https://huggingface.co/{base["hf_id"]}) fine-tuned with LoRA for
function calling: supervised fine-tuning on xLAM, then GRPO with a deterministic reward
(the call parses, names and arguments match the gold call, no invented functions, no call
when no tool fits). Evaluated on the BFCL v4 non-live test set with the unmodified BFCL
AST checker. Code, data splits and every run record: [{GITHUB}]({GITHUB}).

## Results

{headline}
## Files

- `adapter_model.safetensors`, `adapter_config.json`: the LoRA adapter (S2; checkpoint
  `{sel.get("candidate", "?")}`, chosen on the xLAM dev split, never on the test set).
  Base revision `{base["hf_revision"]}`.
- `{GGUF_NAME}`: the adapter merged into the base, converted with llama.cpp and quantized
  to Q4_K_M by Ollama {export.get("ollama", {}).get("version", "?")}
  (digest `{q4.get("digest", "?")}`). This is the S2-q4 system above.

## Use

The model expects Qwen3's own chat template with `tools=` and thinking off
(`enable_thinking=False`), plus the system prompt in the repo's `configs/prompt.yaml`.
It answers with `<tool_call>{{"name": ..., "arguments": {{...}}}}</tool_call>` blocks, or
plain text when no tool fits.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

tok = AutoTokenizer.from_pretrained("{base["hf_id"]}", revision="{base["hf_revision"]}")
model = AutoModelForCausalLM.from_pretrained("{base["hf_id"]}", revision="{base["hf_revision"]}",
                                             dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(model, "{repo_id}")
prompt = tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                 tokenize=False, enable_thinking=False)
```

For the GGUF, render the prompt the same way and send it to llama.cpp or Ollama in raw
mode (no server-side template), as the repo's `scripts/demo.py` does.

## Training data and limits

- Data: [{data["repo_id"]}](https://huggingface.co/datasets/{data["repo_id"]}) (CC-BY-4.0,
  gated), revision `{data["revision"]}`, plus no-call examples built from it (tools
  removed or swapped); see the repo's `results/data_report.md`.
- English, single-turn, synthetic queries. BFCL non-live measures the call's syntax and
  values (AST match), not whether executing it would succeed. Multi-turn, live and
  agentic BFCL categories were not evaluated.
"""


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo-id", help="default: <your user>/qwen3-1.7b-toolcall")
    ap.add_argument("--out-dir", default="exports/hub_model")
    ap.add_argument("--push", action="store_true", help="upload (otherwise only build)")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--no-gguf", action="store_true", help="adapter and card only")
    args = ap.parse_args()
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    from toolcall import hub

    repo_id = args.repo_id or f"{hub.api().whoami()['name']}/qwen3-1.7b-toolcall"
    base = yaml.safe_load((ROOT / "configs/models.yaml").read_text(encoding="utf-8"))["base"]
    data = yaml.safe_load((ROOT / "configs/data.yaml").read_text(encoding="utf-8"))["xlam"]
    export_path = ROOT / "results/export/S2_export.json"
    if not export_path.exists():
        raise SystemExit(f"{export_path} not found: run scripts/export_gguf.py first")
    export = json.loads(export_path.read_text(encoding="utf-8"))
    head_path = ROOT / "results/headline.md"
    if not head_path.exists():
        raise SystemExit(f"{head_path} not found: run scripts/make_report.py first")
    headline = head_path.read_text(encoding="utf-8").replace(
        "](results/", f"]({GITHUB}/blob/main/results/"
    )

    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    src = export.get("adapter", {})
    adapter = Path(src["path"]) if src.get("source") == "local" else ROOT / "exports/S2-adapter"
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copy2(adapter / name, out / name)
    if not args.no_gguf:
        blob = export.get("ollama", {}).get("q4_blob")
        if not blob or not Path(blob).exists():
            raise SystemExit("Q4 GGUF blob not found (see results/export/S2_export.json)")
        if not (out / GGUF_NAME).exists():
            shutil.copy2(blob, out / GGUF_NAME)
    (out / "README.md").write_text(card(repo_id, base, data, export, headline), encoding="utf-8")
    print(f"built {out.relative_to(ROOT).as_posix()}:")
    for f in sorted(out.iterdir()):
        print(f"  {f.name}  {f.stat().st_size / 1e6:.1f} MB")
    if not args.push:
        print(f"read {args.out_dir}/README.md, then re-run with --push to upload to {repo_id}")
        return
    api = hub.api()
    api.create_repo(repo_id, private=args.private, exist_ok=True)
    api.upload_folder(folder_path=str(out), repo_id=repo_id, commit_message="S2 adapter, GGUF")
    print(f"uploaded: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
