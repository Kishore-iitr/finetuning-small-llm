"""GRPO reward (PROJECT.md, "GRPO reward"): deterministic, from the eval's own parser.

    gold "no call":  reward = 1.0 if the output is a valid "no call" else 0.0
    otherwise:       reward = 0.2·format + 0.3·name + 0.5·args − 0.2·hallucination

Each component is a unit score (a rate), so the training log shows interpretable curves;
the weights live in configs/train/grpo.yaml. A component that doesn't apply to an item
is None (no-call items have no format/name/args/hallucination; call items have no nocall).

- format: the output parses into at least one call. A "no call" answer to a call item
  parses too, but gets 0 here, so refusing is never rewarded on call items.
- name: the multiset of called function names equals gold's.
- args: gold (function, argument, value) triples matched, as multisets, with values
  type-normalized as in the exact-match grader (5 == 5.0, True != 1, strings stripped),
  divided by (gold triples + extra arguments). An extra argument is one the gold call
  doesn't have (an argument name, counted per call; duplicate calls count too). A wrong
  value or a missing argument just isn't matched. With extra_arg_penalty=False (the
  first GRPO run, 2026-12-10) the divisor is the gold triples alone, so extra arguments
  were free: S2 learned to add optional ones, which exact match and BFCL count as wrong.
  A gold answer without arguments scores args = name, or 0 if the output adds any.
- hallucination: some called function is not among the provided tools.
"""

from __future__ import annotations

import functools
import json
from collections import Counter

from .grade import _canon
from .parse import parse_text

COMPONENTS = ("format", "name", "args", "hallucination", "nocall")
SPEC_WEIGHTS = {"format": 0.2, "name": 0.3, "args": 0.5, "hallucination": -0.2, "nocall": 1.0}


def _triples(calls: list[dict]) -> Counter:
    return Counter(
        (c["name"], str(arg), _canon(value))
        for c in calls
        for arg, value in (c.get("arguments") or {}).items()
    )


def _arg_keys(calls: list[dict]) -> Counter:
    return Counter((c["name"], str(arg)) for c in calls for arg in (c.get("arguments") or {}))


def components(
    text: str, gold: list[dict], tool_names: set[str], extra_arg_penalty: bool = True
) -> dict[str, float | None]:
    parsed = parse_text(text)
    if not gold:
        ok = parsed.parse_ok and not parsed.calls
        return {c: None for c in COMPONENTS} | {"nocall": float(ok)}
    calls = parsed.calls if parsed.parse_ok else []
    name = float(
        bool(calls) and Counter(c["name"] for c in calls) == Counter(g["name"] for g in gold)
    )
    gold_t = _triples(gold)
    matched = sum((_triples(calls) & gold_t).values())
    extra = sum((_arg_keys(calls) - _arg_keys(gold)).values()) if extra_arg_penalty else 0
    denom = sum(gold_t.values()) + extra
    args = matched / denom if denom else name
    return {
        "format": float(bool(calls)),
        "name": name,
        "args": float(args),
        "hallucination": float(any(c["name"] not in tool_names for c in calls)),
        "nocall": None,
    }


def total(comp: dict[str, float | None], weights: dict[str, float]) -> float:
    return float(sum(weights[k] * v for k, v in comp.items() if v is not None))


@functools.lru_cache(maxsize=65536)
def _scored(completion: str, gold: str, tool_names: str, extra_arg_penalty: bool) -> dict:
    """Components for one completion; cached because TRL calls each component separately."""
    return components(completion, json.loads(gold), set(json.loads(tool_names)), extra_arg_penalty)


def trl_reward_functions(extra_arg_penalty: bool = True) -> list:
    """One TRL reward function per component, in COMPONENTS order (match reward_weights).

    TRL passes the dataset's extra columns as keyword lists: `gold` (JSON of the answer
    calls) and `tool_names` (JSON list). It logs each as rewards/<__name__>/mean, and a
    None (component doesn't apply) is left out of that mean and of the weighted sum.
    """

    def make(name: str):
        def fn(prompts, completions, gold, tool_names, **kwargs):
            return [
                _scored(c, g, t, extra_arg_penalty)[name]
                for c, g, t in zip(completions, gold, tool_names, strict=True)
            ]

        fn.__name__ = name
        return fn

    return [make(c) for c in COMPONENTS]
