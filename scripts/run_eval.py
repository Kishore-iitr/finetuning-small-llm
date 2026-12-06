"""Run one system on the frozen BFCL test set; write the run JSON and per-item JSONL.

Every system goes through the same code: same items, prompt template, parser and grader.
Only the backend (and, for B1, the few-shot flag) comes from the system config.

Examples:
  uv run scripts/run_eval.py --system configs/systems/smoke_ollama.yaml --limit 20
  python scripts/run_eval.py --system configs/systems/B0.yaml          # on Kaggle
  python scripts/run_eval.py --system configs/systems/B0.yaml --resume 20261207-101500_B0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolcall.backends import Request, make_backend  # noqa: E402
from toolcall.data import (  # noqa: E402
    BFCL_VERSION,
    load_test_set,
    read_jsonl,
    select_subset,
    write_jsonl,
)
from toolcall.grade import grade  # noqa: E402
from toolcall.metrics import summarize  # noqa: E402
from toolcall.parse import ParsedOutput, parse_structured  # noqa: E402
from toolcall.prompt import build_messages, load_prompt_config, prompt_sha256  # noqa: E402
from toolcall.runlog import (  # noqa: E402
    detect_gpu,
    git_sha,
    make_run_id,
    package_versions,
    python_version,
    utc_now,
    write_json,
)
from toolcall.schema import build_tools  # noqa: E402


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[4:]),
    )
    ap.add_argument("--system", required=True, help="system config, e.g. configs/systems/B0.yaml")
    ap.add_argument("--limit", type=int, help="stratified subset of N items (smoke tests only)")
    ap.add_argument("--out-dir", help="default: the system's out_dir, else results/runs")
    ap.add_argument("--data", default="data/splits/bfcl_test.jsonl")
    ap.add_argument("--lock", default="configs/test_set.lock.json")
    ap.add_argument("--resume", metavar="RUN_ID", help="continue a run whose items file exists")
    ap.add_argument("--chunk-size", type=int, default=64, help="items per checkpoint")
    ap.add_argument("--adapter", help="PEFT adapter path/id (overrides the system config)")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass

    system_cfg = load_yaml(
        ROOT / args.system if not Path(args.system).is_absolute() else args.system
    )
    if args.adapter:
        system_cfg["backend"]["adapter"] = args.adapter
    model_cfg = load_yaml(ROOT / "configs" / "models.yaml")[system_cfg["model"]]
    prompt_cfg = load_prompt_config(ROOT / "configs" / "prompt.yaml")
    fewshot = bool(system_cfg.get("fewshot", False))

    items, lock = load_test_set(ROOT / args.data, ROOT / args.lock)
    selected = select_subset(items, args.limit)
    out_dir = ROOT / (args.out_dir or system_cfg.get("out_dir", "results/runs"))
    run_id = args.resume or make_run_id(system_cfg["system_id"])
    items_path = out_dir / f"{run_id}.items.jsonl"
    done = (
        {r["id"] for r in read_jsonl(items_path)} if args.resume and items_path.exists() else set()
    )
    todo = [i for i in selected if i["id"] not in done]
    print(f"{run_id}: {len(selected)} items ({len(done)} already done), system {args.system}")

    backend = make_backend(system_cfg, model_cfg)
    started_at, t0 = utc_now(), time.perf_counter()
    for start in range(0, len(todo), args.chunk_size):
        chunk = todo[start : start + args.chunk_size]
        built = [build_tools(item["functions"]) for item in chunk]
        requests = [
            Request(item["id"], build_messages(item, prompt_cfg, fewshot), tools)
            for item, (tools, _) in zip(chunk, built, strict=True)
        ]
        rows = []
        for item, gen, (_, name_map) in zip(chunk, backend.generate(requests), built, strict=True):
            if gen.error:
                parsed = ParsedOutput([], False, f"backend_error: {gen.error}")
            else:
                parsed = parse_structured(gen.tool_calls, gen.text)
            rows.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "prediction": {
                        "text": gen.text,
                        "tool_calls": gen.tool_calls,
                        "finish_reason": gen.finish_reason,
                    },
                    "parsed_calls": parsed.calls,
                    **grade(item, parsed, name_map),
                    "gold": item["ground_truth"],
                    "latency_s": round(gen.latency_s, 4),
                    "input_tokens": gen.input_tokens,
                    "output_tokens": gen.output_tokens,
                }
            )
        write_jsonl(items_path, rows, mode="a")  # checkpoint
        n_done = len(done) + start + len(chunk)
        acc = sum(r["correct"] for r in rows) / len(rows)
        print(f"  {n_done}/{len(selected)} done, chunk accuracy {acc:.2f}", flush=True)

    wanted = {i["id"] for i in selected}
    all_rows = list({r["id"]: r for r in read_jsonl(items_path) if r["id"] in wanted}.values())
    metrics = summarize(all_rows)
    backend_type = system_cfg["backend"]["type"]
    notes = [args.notes] if args.notes else []
    if backend_type == "hf":
        notes.append("hf backend: latency_s is batch time / batch size (throughput, not latency).")
    if args.resume:
        notes.append("resumed run: duration_s covers the last session only.")
    run = {
        "run_id": run_id,
        "system_id": system_cfg["system_id"],
        "description": system_cfg.get("description", ""),
        "config": {
            "system": system_cfg,
            "model": model_cfg,
            "prompt": {
                "file": "configs/prompt.yaml",
                "fewshot": fewshot,
                "system_sha256": prompt_sha256(prompt_cfg, fewshot),
            },
            "bfcl_eval_version": BFCL_VERSION,
            "grader": "bfcl_eval ast_checker (unmodified, model_config stub); irrelevance = "
            "parses and makes no call",
            "decoding": "greedy (temperature 0)",
            "limit": args.limit,
            "python": python_version(),
            "packages": package_versions(["bfcl-eval", "transformers", "torch", "peft", "openai"]),
        },
        "git_sha": git_sha(ROOT),
        "dataset": {
            "name": lock["name"],
            "source": lock["source"],
            "split": "test",
            "n": len(all_rows),
            "n_full": lock["n"],
            "sha256": lock["sha256"],
            "subset": f"stratified first {args.limit} (round-robin over categories)"
            if args.limit
            else None,
        },
        "metrics": metrics,
        "per_item_file": items_path.relative_to(ROOT).as_posix(),
        "usage": {
            "input_tokens": sum(r["input_tokens"] for r in all_rows),
            "output_tokens": sum(r["output_tokens"] for r in all_rows),
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
        },
        "cost_usd": 0.0,
        "hardware": " / ".join(x for x in [system_cfg.get("hardware"), detect_gpu()] if x),
        "started_at": started_at,
        "duration_s": round(time.perf_counter() - t0, 1),
        "notes": " ".join(notes),
    }
    write_json(out_dir / f"{run_id}.json", run)
    shown = {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}
    print(f"wrote {(out_dir / f'{run_id}.json').relative_to(ROOT).as_posix()}\n{shown}")


if __name__ == "__main__":
    main()
