"""Build results/summary.md, results/figures/*.png and results/resume_bullets.md.

Reads the latest full-test-set run of each system in results/runs/*.json and its per-item
JSONL. Every number comes from those files; a missing number keeps its {placeholder}.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolcall.data import AST_CATEGORIES, read_jsonl  # noqa: E402
from toolcall.metrics import bootstrap_ci, paired_bootstrap, summarize  # noqa: E402

ORDER = ["B0", "B1", "S1", "S2", "S2-q4", "S3", "REF"]
# Fixed categorical slots (dataviz reference palette, light mode): colour follows the system.
COLORS = {
    "B0": "#257de0",
    "B1": "#f47230",
    "S1": "#00b894",
    "S2": "#f2a600",
    "S2-q4": "#ee7fac",
    "S3": "#6a4ce2",
    "REF": "#008a17",
}
COLUMNS = [
    ("ast_overall", "Overall AST"),
    ("acc_simple", "Simple"),
    ("acc_multiple", "Multiple"),
    ("acc_parallel", "Parallel"),
    ("acc_parallel_multiple", "Parallel-multiple"),
    ("irrelevance_acc", "Irrelevance"),
    ("parse_rate", "Parse rate"),
    ("hallucination_rate", "Halluc. rate"),
]


def load_runs(runs_dir: Path, split: str = "test") -> dict[str, tuple[dict, list[dict]]]:
    """Latest full run per system on `split` ("test" = BFCL; "xlam_test" = secondary)."""
    latest: dict[str, dict] = {}
    for path in sorted(runs_dir.glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run.get("dataset", {}).get("split", "test") != split:
            continue
        if run.get("dataset", {}).get("subset"):
            print(f"skipping {path.name}: subset run ({run['dataset']['subset']})")
            continue
        sid = run["system_id"]
        if sid not in latest or run["run_id"] > latest[sid]["run_id"]:
            latest[sid] = run
    out = {}
    for sid, run in latest.items():
        out[sid] = (run, read_jsonl(ROOT / run["per_item_file"]))
    return dict(
        sorted(out.items(), key=lambda kv: (ORDER.index(kv[0]) if kv[0] in ORDER else 99, kv[0]))
    )


def pct(v: float | None, digits: int = 1) -> str:
    return "–" if v is None else f"{100 * v:.{digits}f}"


def cell(rows: list[dict], metrics: dict, key: str, n_boot: int) -> str:
    if key not in metrics:
        return "–"
    ci = bootstrap_ci(rows, key, n_boot=n_boot)
    return pct(metrics[key]) + (f" [{pct(ci[0])}, {pct(ci[1])}]" if ci else "")


def pick_best(systems: dict) -> str | None:
    if "S2" in systems:
        return "S2"
    candidates = [s for s in systems if s not in ("B0", "REF")]
    return max(candidates, key=lambda s: systems[s][2].get("ast_overall", -1), default=None)


def chart(systems: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cats = [*AST_CATEGORIES, "irrelevance"]
    labels = ["Simple", "Multiple", "Parallel", "Parallel-\nmultiple", "Irrelevance"]
    keys = [f"acc_{c}" for c in AST_CATEGORIES] + ["irrelevance_acc"]
    sids = list(systems)
    width = 0.8 / len(sids)
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    for k, sid in enumerate(sids):
        m = systems[sid][2]
        xs = [i - 0.4 + width * (k + 0.5) for i in range(len(cats))]
        ys = [100 * m.get(key, 0) for key in keys]
        ax.bar(
            xs,
            ys,
            width=width,
            color=COLORS.get(sid, "#9c9c9c"),
            label=sid,
            edgecolor="white",
            linewidth=1.0,
            zorder=2,
        )
    ax.set_xticks(range(len(cats)), labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)", color="#555555")
    n = systems[sids[0]][0]["dataset"]["n"]
    ax.set_title(f"BFCL accuracy by category (n = {n} test items)", loc="left", fontsize=11)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors="#555555", length=0)
    ax.legend(frameon=False, ncol=len(sids), loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


GRPO_PANELS = [  # (log key, panel title, y-limits)
    ("reward", "Total reward (weighted sum)", (-0.2, 1.0)),
    ("rewards/format/mean", "Format: parses into a call", (0, 1)),
    ("rewards/name/mean", "Function names match gold", (0, 1)),
    ("rewards/args/mean", "Gold arguments matched (share)", (0, 1)),
    ("rewards/hallucination/mean", "Calls a function not in the tools", (0, 1)),
    ("rewards/nocall/mean", "No-call items: declined", (0, 1)),
]


def latest_train_record(system_id: str) -> dict | None:
    paths = sorted((ROOT / "results" / "train").glob(f"*_{system_id}-train.json"))
    return json.loads(paths[-1].read_text(encoding="utf-8")) if paths else None


def grpo_chart(record: dict, path: Path, window: int = 5) -> None:
    """Small multiples, one per reward component: the logged mean (thin, gray) and its
    rolling mean over `window` logs (S2's colour). Components are unit scores."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    log = [h for h in record["log_history"] if "reward" in h]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), dpi=150, sharex=True)
    for ax, (key, title, ylim) in zip(axes.flat, GRPO_PANELS, strict=True):
        pts = [(h["step"], h[key]) for h in log if h.get(key) is not None]
        if pts:
            xs, ys = zip(*pts, strict=True)
            smooth = []
            for i in range(len(ys)):
                win = ys[max(0, i - window + 1) : i + 1]
                smooth.append(sum(win) / len(win))
            ax.plot(xs, ys, color="#c8c8c8", linewidth=1.0, zorder=2)
            ax.plot(xs, smooth, color=COLORS["S2"], linewidth=2.0, zorder=3)
        ax.set_title(title, loc="left", fontsize=9.5, color="#191919")
        ax.set_ylim(*ylim)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb")
        ax.tick_params(colors="#666666", length=0, labelsize=8)
    for ax in axes[1]:
        ax.set_xlabel("GRPO step", color="#666666", fontsize=9)
    cfg = record["config"]
    fig.suptitle(
        f"S2 GRPO training: {record['steps']} steps, {cfg['prompts_per_step']} prompts x "
        f"{cfg['train']['grpo']['num_generations']} samples per step, split {cfg['split']}. "
        f"Gray: logged mean; colour: rolling mean of {window} logs",
        x=0.01,
        ha="left",
        fontsize=10,
        color="#191919",
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def resume_bullets(systems: dict) -> str:
    text = (ROOT / "PROJECT.md").read_text(encoding="utf-8")
    section = text.split("## Resume bullets", 1)[1].split("\n## ", 1)[0]
    templates = [line for line in section.splitlines() if line.startswith("- ")]
    m = {sid: v[2] for sid, v in systems.items()}
    values: dict[str, str] = {}

    def get(sid, key):
        return m.get(sid, {}).get(key)

    for sid, tag in (("B0", "B0"), ("S2", "S2"), ("REF", "REF")):
        if get(sid, "ast_overall") is not None:
            values[f"{tag}_ast"] = pct(get(sid, "ast_overall"))
        if get(sid, "irrelevance_acc") is not None:
            values[f"{tag}_irr"] = pct(get(sid, "irrelevance_acc"))
    if get("B0", "ast_overall") is not None and get("S2", "ast_overall") is not None:
        values["delta_ast"] = f"{100 * (get('S2', 'ast_overall') - get('B0', 'ast_overall')):.1f}"
    q4 = get("S2-q4", "ast_overall")
    if q4 is not None and get("S2", "ast_overall"):
        values["S2q4_retention"] = f"{100 * q4 / get('S2', 'ast_overall'):.1f}"
    if get("S2-q4", "latency_p95_s") is not None:
        values["S2q4_p95"] = f"{get('S2-q4', 'latency_p95_s'):.2f}"
    if q4 is not None and get("REF", "ast_overall"):
        values["pct_of_ref"] = f"{100 * q4 / get('REF', 'ast_overall'):.1f}"

    def fill(line: str) -> str:
        return re.sub(r"\{(\w+)\}", lambda mt: values.get(mt.group(1), mt.group(0)), line)

    out = [
        "# Resume bullets",
        "",
        "Generated by `scripts/make_report.py` from `results/runs/`. "
        "Placeholders in {braces} have no run yet.",
        "",
    ]
    return "\n".join(out + [fill(t) for t in templates]) + "\n"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-dir", default="results/runs")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    loaded = load_runs(ROOT / args.runs_dir)
    systems = {sid: (run, rows, summarize(rows)) for sid, (run, rows) in loaded.items()}
    lines = [
        "# Results",
        "",
        "Generated by `scripts/make_report.py`. Accuracy in %, with 95% bootstrap CIs "
        "(resampling items within each category). Overall AST = unweighted mean of the four "
        "AST categories. Latest full run per system.",
        "",
    ]
    if not systems:
        lines.append("_No full runs in results/runs yet._")
    else:
        header = ["System", "n", *(label for _, label in COLUMNS), "p50 / p95 s", "Run"]
        lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for sid, (run, rows, m) in systems.items():
            lat = f"{m['latency_p50_s']:.2f} / {m['latency_p95_s']:.2f}" if rows else "–"
            cells = [cell(rows, m, key, args.n_boot) for key, _ in COLUMNS]
            lines.append("| " + " | ".join([sid, str(m["n"]), *cells, lat, run["run_id"]]) + " |")
        lines += [
            "",
            "Systems: " + "; ".join(f"**{s}**: {v[0]['description']}" for s, v in systems.items()),
        ]
        best = pick_best(systems)
        # (base, other) -> other - base. REF - B0 is the headroom the fine-tuning can close.
        comparisons = [("B0", "REF")] if {"B0", "REF"} <= set(systems) else []
        if best and "B0" in systems:
            comparisons.append(("B0", best))
        if best and "REF" in systems:
            comparisons.append(("REF", best))
        if comparisons:
            lines += ["", "## Paired comparisons (same items)", ""]
        for base, other in comparisons:
            for metric in ("ast_overall", "irrelevance_acc"):
                res = paired_bootstrap(
                    systems[other][1], systems[base][1], metric, n_boot=args.n_boot
                )
                if res:
                    lines.append(
                        f"- {other} − {base}, {metric}: {100 * res['diff']:+.1f} pts "
                        f"[95% CI {100 * res['ci95'][0]:+.1f}, {100 * res['ci95'][1]:+.1f}], "
                        f"n = {res['n_paired']} paired items"
                    )
        chart(systems, ROOT / "results" / "figures" / "ast_by_category.png")
        lines += ["", "![Accuracy by category](figures/ast_by_category.png)"]

    xlam = load_runs(ROOT / args.runs_dir, split="xlam_test")
    if xlam:
        lines += [
            "",
            "## Secondary: held-out xLAM test split (in-distribution, exact match)",
            "",
            "| System | n | Exact match (all) | Call items | No-call items | Parse rate | Run |",
            "|---|---|---|---|---|---|---|",
        ]
        for sid, (run, rows) in xlam.items():
            m = summarize(rows)
            cells = [
                cell(rows, m, "exact_match", args.n_boot),
                cell(rows, m, "acc_call", args.n_boot),
                cell(rows, m, "acc_nocall", args.n_boot),
                pct(m.get("parse_rate")),
            ]
            lines.append("| " + " | ".join([sid, str(m["n"]), *cells, run["run_id"]]) + " |")
        xlam_pairs = [("B0", s) for s in xlam if s != "B0"] if "B0" in xlam else []
        if xlam_pairs:
            lines += ["", "Paired comparisons (same items):", ""]
        for base, other in xlam_pairs:
            for metric in ("exact_match", "acc_call", "acc_nocall"):
                res = paired_bootstrap(xlam[other][1], xlam[base][1], metric, n_boot=args.n_boot)
                if res:
                    lines.append(
                        f"- {other} − {base}, {metric}: {100 * res['diff']:+.1f} pts "
                        f"[95% CI {100 * res['ci95'][0]:+.1f}, {100 * res['ci95'][1]:+.1f}], "
                        f"n = {res['n_paired']} paired items"
                    )

    single = load_runs(ROOT / "results" / "dev_runs", split="dev_single")
    if single:
        lines += [
            "",
            "## Dev diagnostic: one-tool near-miss no-call items (`dev_single`)",
            "",
            "Each item is an xLAM query given one of its own tools that the answer doesn't call; "
            "the right answer is no call. Dev data: used to choose the GRPO split, never test.",
            "",
            "| System | n | Declined (%) | Run |",
            "|---|---|---|---|",
        ]
        for sid, (run, rows) in single.items():
            m = summarize(rows)
            cells = [str(m["n"]), cell(rows, m, "acc_nocall", args.n_boot), run["run_id"]]
            lines.append("| " + " | ".join([sid, *cells]) + " |")
        pairs = [("B0", "S1"), ("S1", "S2"), ("B0", "S2")]
        diffs = []
        for base, other in pairs:
            if base in single and other in single:
                res = paired_bootstrap(
                    single[other][1], single[base][1], "acc_nocall", n_boot=args.n_boot
                )
                if res:
                    diffs.append(
                        f"- {other} − {base}: {100 * res['diff']:+.1f} pts "
                        f"[95% CI {100 * res['ci95'][0]:+.1f}, {100 * res['ci95'][1]:+.1f}], "
                        f"n = {res['n_paired']} paired items"
                    )
        if diffs:
            lines += ["", "Paired comparisons (same items):", "", *diffs]

    grpo = latest_train_record("S2")
    if grpo:
        grpo_chart(grpo, ROOT / "results" / "figures" / "grpo_rewards.png")
        lines += [
            "",
            "## S2 GRPO training curves",
            "",
            f"Train record `{grpo['run_id']}` (split `{grpo['config']['split']}`, "
            f"{grpo['steps']} steps, {grpo['gpu_hours']} GPU-hours).",
            "",
            "![GRPO reward curves](figures/grpo_rewards.png)",
        ]
    summary = "\n".join(lines) + "\n"
    (ROOT / "results" / "summary.md").write_text(summary, encoding="utf-8", newline="\n")
    (ROOT / "results" / "resume_bullets.md").write_text(
        resume_bullets(systems), encoding="utf-8", newline="\n"
    )
    print(summary)


if __name__ == "__main__":
    main()
