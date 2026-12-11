"""Pick the S1 checkpoint on the dev split (never on the BFCL test set).

Candidates: the saved checkpoints nearest to the configured fractions of training, plus the
final adapter. Each is evaluated on dev with scripts/run_eval.py (runs in results/dev_runs,
skipped if that adapter already has a full dev run); the best by the configured metric
is written to <ckpt-dir>/selected.json and results/train/<ckpt-dir name>_selection.json
(S1, S2 = the first GRPO run, S2r2 = the re-run with the fixed reward).

Example:
  python scripts/select_checkpoint.py --ckpt-dir /kaggle/working/ckpt/S1
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolcall.runlog import write_json  # noqa: E402


def checkpoint_steps(ckpt_dir: Path) -> dict[int, Path]:
    out = {}
    for p in ckpt_dir.glob("checkpoint-*"):
        if p.is_dir() and p.name.split("-")[-1].isdigit():
            out[int(p.name.split("-")[-1])] = p
    return out


def candidates(ckpt_dir: Path, fractions: list[float]) -> list[tuple[str, Path]]:
    """[(label, adapter dir)]: nearest saved checkpoint to each fraction, then final/."""
    steps = checkpoint_steps(ckpt_dir)
    final = ckpt_dir / "final"
    if not final.is_dir():
        raise SystemExit(f"{final} not found: training hasn't finished")
    total = max(steps) if steps else 0
    out: list[tuple[str, Path]] = []
    for f in fractions:
        if not steps:
            break
        s = min(steps, key=lambda k: (abs(k - f * total), k))
        if s != total and all(p != steps[s] for _, p in out):
            out.append((f"step {s}", steps[s]))
    out.append((f"final (step {total})" if total else "final", final))
    return out


def dev_runs_for(adapter: Path, runs_dir: Path) -> list[dict]:
    runs = []
    for path in sorted(runs_dir.glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        ds = run.get("dataset", {})
        if ds.get("split") != "dev" or ds.get("subset"):
            continue
        if run["config"]["system"]["backend"].get("adapter") == str(adapter):
            runs.append(run)
    return runs


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--train-config", default="configs/train/sft.yaml")
    ap.add_argument("--system", default="configs/systems/S1.yaml")
    ap.add_argument("--runs-dir", default="results/dev_runs")
    ap.add_argument("--limit", type=int, help="dev subset (smoke tests only; not a selection)")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / args.train_config).read_text(encoding="utf-8"))
    metric = cfg["select"]["metric"]
    ckpt_dir = Path(args.ckpt_dir)
    runs_dir = ROOT / args.runs_dir
    table = []
    for label, adapter in candidates(ckpt_dir, cfg["select"]["fractions"]):
        existing = [] if args.limit else dev_runs_for(adapter, runs_dir)
        if not existing:
            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "run_eval.py"),
                "--system",
                args.system,
                "--dataset",
                "dev",
                "--adapter",
                str(adapter),
                "--out-dir",
                args.runs_dir,
                "--notes",
                f"checkpoint selection candidate: {label}",
            ] + (["--limit", str(args.limit)] if args.limit else [])
            print(f"== dev eval: {label} ({adapter})", flush=True)
            subprocess.run(cmd, check=True, cwd=ROOT)
            existing = [
                r
                for r in (
                    json.loads(p.read_text(encoding="utf-8")) for p in runs_dir.glob("*.json")
                )
                if r["config"]["system"]["backend"].get("adapter") == str(adapter)
                and r["dataset"]["split"] == "dev"
            ]
        run = max(existing, key=lambda r: r["run_id"])
        m = run["metrics"]
        table.append(
            {
                "candidate": label,
                "adapter": str(adapter),
                "dev_run_id": run["run_id"],
                "n": m["n"],
                metric: m.get(metric),
                "acc_call": m.get("acc_call"),
                "acc_nocall": m.get("acc_nocall"),
                "parse_rate": m.get("parse_rate"),
            }
        )
    # Highest score wins; on a tie, the later checkpoint (it saw the whole schedule).
    best = max(enumerate(table), key=lambda kv: (kv[1][metric] or -1, kv[0]))[1]
    out = {
        "system_id": cfg["system_id"],
        "ckpt_remote": f"ckpt/{ckpt_dir.name}",  # where hub-sync put these checkpoints
        "metric": metric,
        "selected": best,
        "candidates": table,
        "dev_limit": args.limit,
        "note": "selected on the xLAM dev split only; the BFCL test set is not used",
    }
    write_json(ckpt_dir / "selected.json", out)
    if not args.limit:
        write_json(ROOT / "results" / "train" / f"{ckpt_dir.name}_selection.json", out)

    def f(v):
        return "-" if v is None else f"{v:.4f}"

    for row in table:
        mark = "  <- selected" if row is best else ""
        print(
            f"{row['candidate']:>18}: {metric} {f(row[metric])}  call {f(row['acc_call'])}  "
            f"no-call {f(row['acc_nocall'])}  (n={row['n']}){mark}"
        )
    print(f"selected adapter: {best['adapter']}")


if __name__ == "__main__":
    main()
