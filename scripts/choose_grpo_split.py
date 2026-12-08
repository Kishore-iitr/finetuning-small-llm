"""Choose the GRPO training split from B0 and S1 on the one-tool no-call dev set.

User decision (2026-12-08): if S1 declines fewer one-tool near misses (dev_single) than B0,
GRPO trains on grpo_mix (no-call share split three ways: random, dropped, one-tool);
otherwise on grpo, as the spec has it. The rule compares the two accuracies (point
estimates); the paired 95% CI is recorded beside them. Only dev data is used.

Reads the latest full dev_single run of each system in --runs-dir and writes
results/train/S2_data_choice.json. Prints the chosen split on the last line.

Example:
  python scripts/choose_grpo_split.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolcall.data import read_jsonl  # noqa: E402
from toolcall.metrics import paired_bootstrap  # noqa: E402
from toolcall.runlog import write_json  # noqa: E402

SPLIT = "dev_single"


def latest_run(runs_dir: Path, system_id: str) -> dict:
    runs = [
        r
        for r in (json.loads(p.read_text(encoding="utf-8")) for p in runs_dir.glob("*.json"))
        if r.get("system_id") == system_id
        and r.get("dataset", {}).get("split") == SPLIT
        and not r["dataset"].get("subset")
        and r["dataset"]["n"] == r["dataset"]["n_full"]
    ]
    if not runs:
        raise SystemExit(f"no full {SPLIT} run of {system_id} in {runs_dir}")
    return max(runs, key=lambda r: r["run_id"])


def choose(acc_b0: float, acc_s1: float) -> str:
    return "grpo_mix" if acc_s1 < acc_b0 else "grpo"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-dir", default="results/dev_runs")
    ap.add_argument("--out", default="results/train/S2_data_choice.json")
    args = ap.parse_args()

    runs_dir = ROOT / args.runs_dir
    b0, s1 = latest_run(runs_dir, "B0"), latest_run(runs_dir, "S1")
    rows = {sid: read_jsonl(ROOT / r["per_item_file"]) for sid, r in (("B0", b0), ("S1", s1))}
    diff = paired_bootstrap(rows["S1"], rows["B0"], "acc_nocall")
    acc_b0, acc_s1 = b0["metrics"]["acc_nocall"], s1["metrics"]["acc_nocall"]
    split = choose(acc_b0, acc_s1)
    out = {
        "rule": "grpo_mix if S1 acc_nocall < B0 acc_nocall on dev_single, else grpo "
        "(user decision 2026-12-08)",
        "dataset": {"split": SPLIT, "n": b0["dataset"]["n"], "sha256": b0["dataset"]["sha256"]},
        "B0": {"run_id": b0["run_id"], "acc_nocall": acc_b0},
        "S1": {
            "run_id": s1["run_id"],
            "adapter": s1["config"]["system"]["backend"].get("adapter"),
            "acc_nocall": acc_s1,
        },
        "S1_minus_B0": diff,
        "split": split,
        "note": "decided on dev only; the idea of a one-tool kind came from S1's drop on "
        "BFCL irrelevance (test set), disclosed in the Progress log",
    }
    write_json(ROOT / args.out, out)
    print(
        f"dev_single declines: B0 {100 * acc_b0:.1f}%, S1 {100 * acc_s1:.1f}% "
        f"(S1 - B0 {100 * diff['diff']:+.1f} pts [{100 * diff['ci95'][0]:+.1f}, "
        f"{100 * diff['ci95'][1]:+.1f}], n = {diff['n_paired']}) -> wrote {args.out}"
    )
    print(split)


if __name__ == "__main__":
    main()
