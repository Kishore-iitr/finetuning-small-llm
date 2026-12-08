"""Metrics over per-item rows, with stratified bootstrap CIs and a paired bootstrap."""

from __future__ import annotations

import numpy as np

from .data import AST_CATEGORIES

XLAM_CATEGORIES = ("call", "nocall")  # xLAM dev/test items

CI_METRICS = (
    "ast_overall",
    *(f"acc_{c}" for c in AST_CATEGORIES),
    "irrelevance_acc",
    "parse_rate",
    "hallucination_rate",
)


def _values(rows: list[dict], field: str, category: str) -> np.ndarray:
    return np.array([float(r[field]) for r in rows if r["category"] == category])


def summarize(rows: list[dict]) -> dict:
    m: dict = {"n": len(rows)}
    for cat in AST_CATEGORIES:
        v = _values(rows, "correct", cat)
        if len(v):
            m[f"acc_{cat}"], m[f"n_{cat}"] = float(v.mean()), len(v)
    if all(f"acc_{c}" in m for c in AST_CATEGORIES):
        m["ast_overall"] = float(np.mean([m[f"acc_{c}"] for c in AST_CATEGORIES]))
    irr = _values(rows, "correct", "irrelevance")
    if len(irr):
        m["irrelevance_acc"], m["n_irrelevance"] = float(irr.mean()), len(irr)
    for cat in XLAM_CATEGORIES:  # xLAM dev / test runs
        v = _values(rows, "correct", cat)
        if len(v):
            m[f"acc_{cat}"], m[f"n_{cat}"] = float(v.mean()), len(v)
    if all(f"acc_{c}" in m for c in XLAM_CATEGORIES):
        m["exact_match"] = float(np.mean([r["correct"] for r in rows]))
        m["balanced_acc"] = float(np.mean([m[f"acc_{c}"] for c in XLAM_CATEGORIES]))
    if rows:
        m["parse_rate"] = float(np.mean([r["parse_ok"] for r in rows]))
        m["hallucination_rate"] = float(np.mean([r["hallucinated"] for r in rows]))
        lat = np.array([r["latency_s"] for r in rows])
        m["latency_p50_s"] = float(np.percentile(lat, 50))
        m["latency_p95_s"] = float(np.percentile(lat, 95))
        out_tok = sum(r["output_tokens"] for r in rows)
        m["tokens_per_s"] = float(out_tok / lat.sum()) if lat.sum() > 0 else None
    return m


def _boot_means(arr: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    return arr[rng.integers(0, len(arr), size=(n_boot, len(arr)))].mean(axis=1)


def _boot_stat(cat_arrays: dict[str, np.ndarray], metric: str, n_boot: int, seed: int):
    """Bootstrap distribution of `metric`, resampling items within each category."""
    rng = np.random.default_rng(seed)
    if metric == "ast_overall":
        if not all(len(cat_arrays.get(c, [])) for c in AST_CATEGORIES):
            return None
        return np.mean([_boot_means(cat_arrays[c], n_boot, rng) for c in AST_CATEGORIES], axis=0)
    if metric == "exact_match":  # micro mean over all items: categories reweighted by size
        n = sum(len(a) for a in cat_arrays.values())
        if n == 0:
            return None
        return sum(len(a) * _boot_means(a, n_boot, rng) for a in cat_arrays.values() if len(a)) / n
    cat = "irrelevance" if metric == "irrelevance_acc" else metric.removeprefix("acc_")
    if len(cat_arrays.get(cat, [])) == 0:
        return None
    return _boot_means(cat_arrays[cat], n_boot, rng)


def bootstrap_ci(rows: list[dict], metric: str, n_boot: int = 2000, seed: int = 0):
    """95% CI. Accuracy metrics resample within categories; rates resample within categories
    and reweight by category size (stratified bootstrap)."""
    cats = sorted({r["category"] for r in rows})
    if metric in ("parse_rate", "hallucination_rate"):
        field = "parse_ok" if metric == "parse_rate" else "hallucinated"
        rng = np.random.default_rng(seed)
        arrays = {c: _values(rows, field, c) for c in cats}
        n = sum(len(a) for a in arrays.values())
        if n == 0:
            return None
        boots = sum(len(a) * _boot_means(a, n_boot, rng) for a in arrays.values() if len(a)) / n
    else:
        boots = _boot_stat({c: _values(rows, "correct", c) for c in cats}, metric, n_boot, seed)
        if boots is None:
            return None
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def paired_bootstrap(
    rows_a: list[dict],
    rows_b: list[dict],
    metric: str = "ast_overall",
    n_boot: int = 2000,
    seed: int = 0,
):
    """Difference a - b on the items both runs share, resampling item-level differences."""
    b_by_id = {r["id"]: r for r in rows_b}
    pairs = [(r, b_by_id[r["id"]]) for r in rows_a if r["id"] in b_by_id]
    diffs: dict[str, list[float]] = {}
    for a, b in pairs:
        diffs.setdefault(a["category"], []).append(float(a["correct"]) - float(b["correct"]))
    arrays = {c: np.array(v) for c, v in diffs.items()}
    boots = _boot_stat(arrays, metric, n_boot, seed)
    if boots is None:
        return None
    if metric == "ast_overall":
        point = float(np.mean([arrays[c].mean() for c in AST_CATEGORIES]))
    elif metric == "exact_match":
        point = float(np.mean(np.concatenate(list(arrays.values()))))
    else:
        cat = "irrelevance" if metric == "irrelevance_acc" else metric.removeprefix("acc_")
        point = float(arrays[cat].mean())
    return {
        "metric": metric,
        "diff": point,
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "n_paired": len(pairs),
    }
