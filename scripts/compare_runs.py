"""Compare two runs item by item (M5 check: S2 on Hugging Face vs S2-q4 GGUF in Ollama).

PROJECT.md: "Run the same 50 prompts through the HF checkpoint and the GGUF and compare
outputs before trusting S2-q4 numbers." S2's per-item outputs from Kaggle already hold the HF
answers, so this compares them with S2-q4's on the items both runs share (the first --n
in run A's order, then all shared items): identical raw text, identical parsed calls
(type-normalized, order-free) and the same correct/incorrect verdict. A template mismatch
would show up as low agreement on the very first items.

Examples:
  uv run scripts/compare_runs.py                       # latest S2 vs latest S2-q4 (BFCL)
  uv run scripts/compare_runs.py --a <run_id> --b <run_id> --n 50
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolcall.data import read_jsonl  # noqa: E402
from toolcall.grade import _canon_call  # noqa: E402
from toolcall.runlog import write_json  # noqa: E402


def load(run_id: str) -> dict:
    for d in ("results/runs", "results/dev_runs"):
        p = ROOT / d / f"{run_id}.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise SystemExit(f"run {run_id} not found")


def latest(system_id: str, split: str = "test") -> str:
    runs = [
        json.loads(p.read_text(encoding="utf-8")) for p in (ROOT / "results/runs").glob("*.json")
    ]
    runs = [
        r
        for r in runs
        if r.get("system_id") == system_id and r.get("dataset", {}).get("split") == split
    ]
    if not runs:
        raise SystemExit(f"no {split} run of {system_id} in results/runs")
    return max(runs, key=lambda r: r["run_id"])["run_id"]


def agreement(rows_a: list[dict], rows_b: dict[str, dict]) -> dict:
    pairs = [(a, rows_b[a["id"]]) for a in rows_a if a["id"] in rows_b]
    if not pairs:
        return {"n": 0}

    def calls(r):
        return Counter(map(_canon_call, r.get("parsed_calls") or []))

    def text(r):
        return (r["prediction"].get("text") or "").strip()

    n = len(pairs)
    return {
        "n": n,
        "same_text": round(sum(text(a) == text(b) for a, b in pairs) / n, 4),
        "same_calls": round(sum(calls(a) == calls(b) for a, b in pairs) / n, 4),
        "same_verdict": round(sum(a["correct"] == b["correct"] for a, b in pairs) / n, 4),
        "a_correct_b_wrong": sum(a["correct"] and not b["correct"] for a, b in pairs),
        "a_wrong_b_correct": sum(b["correct"] and not a["correct"] for a, b in pairs),
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", help="run id (default: latest S2 on BFCL)")
    ap.add_argument("--b", help="run id (default: latest S2-q4 on BFCL)")
    ap.add_argument("--n", type=int, default=50)
    args = ap.parse_args()

    a_id, b_id = args.a or latest("S2"), args.b or latest("S2-q4")
    run_a, run_b = load(a_id), load(b_id)
    rows_a = read_jsonl(ROOT / run_a["per_item_file"])
    rows_b = {r["id"]: r for r in read_jsonl(ROOT / run_b["per_item_file"])}
    shared = [r for r in rows_a if r["id"] in rows_b]
    out = {
        "a": a_id,
        "b": b_id,
        f"first_{args.n}": agreement(shared[: args.n], rows_b),
        "all_shared": agreement(shared, rows_b),
        "note": "same prompts by construction (HF chat template, sent raw to Ollama); "
        "differences come from precision (fp16 vs Q4_K_M) and runtime (transformers vs llama.cpp)",
    }
    path = ROOT / "results/checks" / f"{a_id}_vs_{b_id}.json"
    write_json(path, out)
    for k in (f"first_{args.n}", "all_shared"):
        print(f"{k}: {out[k]}")
    print(f"wrote {path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
