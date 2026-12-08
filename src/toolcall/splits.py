"""Build the xLAM training splits, synthetic no-call examples and the contamination check."""

from __future__ import annotations

import random
from collections import Counter, deque

from .schema import sanitize_name

SPLIT_ORDER = ("dev", "xlam_test", "grpo", "sft")  # held-out splits are taken first


def normalize_query(q: str) -> str:
    return " ".join(q.lower().split())


def _tool_names(tools: list[dict]) -> set[str]:
    return {t["function"]["name"] for t in tools}


def _called(row: dict) -> set[str]:
    return {c["name"] for c in row["answer"]}


def has_spare_tools(row: dict) -> bool:
    """True if the row keeps at least one tool after removing every function it calls."""
    return bool(_tool_names(row["tools"]) - _called(row))


class _Pool:
    def __init__(self, rows: list[dict]):
        self.rows = deque(rows)

    def take(self, n: int, pred=None) -> list[dict]:
        out, skipped = [], []
        while len(out) < n and self.rows:
            row = self.rows.popleft()
            (out if pred is None or pred(row) else skipped).append(row)
        self.rows.extendleft(reversed(skipped))  # keep skipped rows, in order, for later splits
        if len(out) < n:
            raise ValueError(f"not enough xLAM examples: wanted {n}, got {len(out)}")
        return out


def _record(
    row: dict, split: str, kind: str, tools: list[dict], answer: list[dict], reply, **extra
):
    rec = {
        "id": f"xlam{row['source_id']}-{kind}",
        "split": split,
        "kind": kind,
        "source_id": row["source_id"],
        "query": row["query"],
        "tools": tools,
        "answer": answer,
        "reply": reply,
    }
    rec.update(extra)
    return rec


def build_splits(
    rows: list[dict], test_queries: set[str], cfg: dict, seed: int
) -> tuple[dict[str, list[dict]], dict]:
    """rows: converted xLAM rows. Returns ({split: records}, stats).

    Each split gets `calls` real examples and `nocall` synthetic ones; no-call examples are
    `dropped_answer` (own tools minus the called functions) or `random_tools` (tools of
    another call example in the same split, sharing no function name with the query's own).
    Every source row is used at most once across all splits.
    """
    rng = random.Random(seed)
    clean = [r for r in rows if normalize_query(r["query"]) not in test_queries]
    removed = len(rows) - len(clean)
    clean.sort(key=lambda r: r["source_id"])
    rng.shuffle(clean)
    pool = _Pool(clean)
    reply = cfg["nocall"]["reply"]
    dropped_share = cfg["nocall"]["dropped_answer_share"]

    splits: dict[str, list[dict]] = {}
    for split in SPLIT_ORDER:
        sizes = cfg["splits"][split]
        n_dropped = round(sizes["nocall"] * dropped_share)
        n_random = sizes["nocall"] - n_dropped
        calls = pool.take(sizes["calls"])
        dropped_src = pool.take(n_dropped, has_spare_tools)
        random_src = pool.take(n_random)

        records = [_record(r, split, "call", r["tools"], r["answer"], None) for r in calls]
        for r in dropped_src:
            kept = [t for t in r["tools"] if t["function"]["name"] not in _called(r)]
            records.append(_record(r, split, "nocall_dropped", kept, [], reply))
        for r in random_src:
            own = _tool_names(r["tools"])
            donors = [d for d in calls if not (_tool_names(d["tools"]) & own)]
            if not donors:
                raise ValueError(f"no donor tools for source {r['source_id']}")
            donor = rng.choice(donors)
            records.append(
                _record(
                    r,
                    split,
                    "nocall_random",
                    donor["tools"],
                    [],
                    reply,
                    donor_id=donor["source_id"],
                )
            )
        rng.shuffle(records)
        splits[split] = records

    if "hard_nocall" in cfg:
        splits.update(_hard_nocall(pool, splits["grpo"], cfg["hard_nocall"], reply, rng))

    stats = {"n_rows": len(rows), "removed_exact_query_match": removed, "per_split": {}}
    for split, recs in splits.items():
        calls = [r for r in recs if r["kind"] == "call"]
        stats["per_split"][split] = {
            "n": len(recs),
            "kinds": dict(Counter(r["kind"] for r in recs)),
            "multi_call_share": round(sum(len(r["answer"]) > 1 for r in calls) / len(calls), 4)
            if calls
            else None,
            "mean_tools": round(sum(len(r["tools"]) for r in recs) / len(recs), 2)
            if recs
            else None,
        }
    return splits, stats


def _single_tool(row: dict, split: str, reply: str, rng: random.Random) -> dict:
    spare = sorted(
        (t for t in row["tools"] if t["function"]["name"] not in _called(row)),
        key=lambda t: t["function"]["name"],
    )
    return _record(row, split, "nocall_single", [rng.choice(spare)], [], reply)


def _hard_nocall(pool: _Pool, grpo: list[dict], cfg: dict, reply: str, rng: random.Random):
    """One-tool near misses (M4, 2026-12-08): the query with ONE of its own tools that the
    gold answer doesn't call. Built after the four frozen splits, from rows none of them use,
    so those splits stay byte-identical.

    dev_single: a dev set of these alone (measures near-miss no-call on dev).
    grpo_mix:   the grpo split with its no-call share split three ways: the first
                `grpo_single` dropped and random examples (in split order) plus as many new
                one-tool ones. Same size, same call examples, same 15% no-call.
    """
    n_dev, n_grpo = cfg["dev_single"], cfg["grpo_single"]
    src = pool.take(n_dev + n_grpo, has_spare_tools)
    dev = [_single_tool(r, "dev_single", reply, rng) for r in src[:n_dev]]
    single = [_single_tool(r, "grpo_mix", reply, rng) for r in src[n_dev:]]
    keep = {"call": None, "nocall_dropped": n_grpo, "nocall_random": n_grpo}
    taken: Counter = Counter()
    mix = []
    for r in grpo:
        limit = keep[r["kind"]]
        if limit is None or taken[r["kind"]] < limit:
            taken[r["kind"]] += 1
            mix.append({**r, "split": "grpo_mix"})
    mix += single
    rng.shuffle(mix)
    return {"dev_single": dev, "grpo_mix": mix}


def function_name_overlap(splits: dict[str, list[dict]], test_items: list[dict]) -> dict:
    """BFCL test function names (sanitized, as shown to models) that also occur as xLAM tools."""
    test_names = {sanitize_name(fn["name"]) for item in test_items for fn in item["functions"]}
    out = {"n_test_function_names": len(test_names), "per_split": {}}
    shared_all: set[str] = set()
    for split, recs in splits.items():
        shared = {n for r in recs for n in _tool_names(r["tools"]) if n in test_names}
        shared_all |= shared
        n_ex = sum(bool(_tool_names(r["tools"]) & test_names) for r in recs)
        out["per_split"][split] = {"examples_with_shared_name": n_ex, "shared_names": len(shared)}
    out["shared_names"] = sorted(shared_all)
    return out
