"""Measure each system's model memory (weights, GB) for the accuracy-vs-memory chart.

Every number is a measured file size, never an estimate:
  B0, REF  the safetensors files of the pinned Hugging Face revisions (bf16 = 2 bytes per
           parameter, the same size as the fp16 the Kaggle evals used)
  S2       the merged fp16 safetensors written by scripts/export_gguf.py
  S2-q4    the Q4_K_M model in Ollama (export record, else the S2-q4 run's backend info)
Writes results/model_sizes.json; scripts/make_report.py reads it.

Example:
  uv run scripts/model_sizes.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolcall.runlog import utc_now, write_json  # noqa: E402


def hub_weights_bytes(hf_id: str, revision: str) -> int:
    from huggingface_hub import HfApi

    info = HfApi().model_info(hf_id, revision=revision, files_metadata=True)
    return sum(s.size or 0 for s in info.siblings if s.rfilename.endswith(".safetensors"))


def latest_run(system_id: str) -> dict | None:
    runs = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in (ROOT / "results/runs").glob("*.json")
        if not p.name.endswith(".items.jsonl")
    ]
    runs = [r for r in runs if r.get("system_id") == system_id]
    return max(runs, key=lambda r: r["run_id"]) if runs else None


def entry(n_bytes: int | None, source: str) -> dict | None:
    if not n_bytes:
        return None
    return {"bytes": n_bytes, "gb": round(n_bytes / 1e9, 3), "source": source}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    models = yaml.safe_load((ROOT / "configs/models.yaml").read_text(encoding="utf-8"))
    sizes: dict[str, dict | None] = {}
    for sid, key in (("B0", "base"), ("REF", "ref")):
        m = models[key]
        sizes[sid] = entry(
            hub_weights_bytes(m["hf_id"], m["hf_revision"]),
            f"{m['hf_id']}@{m['hf_revision'][:12]} safetensors (Hugging Face file sizes)",
        )
    export = ROOT / "results/export/S2_export.json"
    exp = json.loads(export.read_text(encoding="utf-8")) if export.exists() else {}
    sizes["S2"] = entry(
        exp.get("merged", {}).get("total_bytes"),
        "merged fp16 safetensors (results/export/S2_export.json)",
    )
    q4 = next((m for m in exp.get("ollama", {}).get("models", []) if "q4" in m["tag"]), {})
    q4_bytes, q4_src = q4.get("size_bytes"), "Ollama model size (results/export/S2_export.json)"
    if not q4_bytes and (run := latest_run("S2-q4")):
        q4_bytes = (run["config"].get("backend_info") or {}).get("model_size_bytes")
        q4_src = f"Ollama model size (run {run['run_id']} backend_info)"
    sizes["S2-q4"] = entry(q4_bytes, q4_src)
    out = {"generated_at": utc_now(), "unit": "GB = 1e9 bytes of weights", "systems": sizes}
    write_json(ROOT / "results/model_sizes.json", out)
    for sid, v in sizes.items():
        print(f"{sid:6} {v['gb'] if v else '-':>8} GB  {v['source'] if v else 'not available yet'}")


if __name__ == "__main__":
    main()
