"""Grade parsed outputs with BFCL's own AST checker (bfcl-eval, pinned, code unmodified).

Why the stub: `bfcl_eval.eval_checker.ast_eval.ast_checker` imports
`bfcl_eval.constants.model_config`, the registry of every model handler BFCL supports.
That registry is what pulls in numpy==1.26.4, torch, faiss, qwen-agent and a dozen API
SDKs; the checker only uses it to ask whether a model needs `_` -> `.` name conversion.
We register a stub that always answers "no" (we map names back ourselves), so the checker
runs with the standard library only.
"""

from __future__ import annotations

import copy
import sys
import types
from collections import Counter

from .parse import ParsedOutput

CHECKER_MODEL_NAME = "toolcall-harness"
_CHECKER = None


def _install_model_config_stub() -> None:
    name = "bfcl_eval.constants.model_config"
    if name in sys.modules:
        return
    import bfcl_eval.constants  # noqa: F401  (parent package must be imported first)

    class _Config:
        underscore_to_dot = False

    class _Mapping(dict):
        def __missing__(self, key):
            return _Config()

    stub = types.ModuleType(name)
    stub.MODEL_CONFIG_MAPPING = _Mapping()
    sys.modules[name] = stub


def _checker():
    global _CHECKER
    if _CHECKER is None:
        _install_model_config_stub()
        from bfcl_eval.constants.enums import Language
        from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

        _CHECKER = (ast_checker, Language.PYTHON)
    return _CHECKER


def _canon(v):
    """Type-normalized value: 5 == 5.0, but True != 1 and "5" != 5; strings stripped."""
    if v is None:
        return ("null",)
    if isinstance(v, bool):
        return ("bool", v)
    if isinstance(v, int | float):
        return ("num", float(v))
    if isinstance(v, str):
        return ("str", v.strip())
    if isinstance(v, list | tuple):
        return ("list", tuple(_canon(x) for x in v))
    if isinstance(v, dict):
        return ("dict", tuple(sorted((str(k), _canon(x)) for k, x in v.items())))
    return ("other", repr(v))


def _canon_call(call: dict):
    return call["name"], _canon(call["arguments"])


def grade_exact(gold: list[dict], tool_names: set[str], parsed: ParsedOutput) -> dict:
    """Exact match for xLAM dev/test items (secondary metric and checkpoint selection).

    - gold [] (no call): correct iff the output parses AND makes no call.
    - otherwise: correct iff the multiset of (name, type-normalized arguments) equals gold's,
      so the order of parallel calls doesn't matter but every argument must match.
    """
    names = [c["name"] for c in parsed.calls]
    result = {
        "parse_ok": parsed.parse_ok,
        "n_calls": len(names),
        "hallucinated": any(n not in tool_names for n in names),
        "correct": False,
        "error": None,
    }
    if not parsed.parse_ok:
        result["error"] = parsed.error or "parse_failure"
    elif not gold:
        result["correct"] = not names
        result["error"] = None if not names else "called_a_function"
    elif not names:
        result["error"] = "no_call"
    else:
        result["correct"] = Counter(map(_canon_call, parsed.calls)) == Counter(
            map(_canon_call, gold)
        )
        result["error"] = None if result["correct"] else "mismatch"
    return result


def grade(item: dict, parsed: ParsedOutput, name_map: dict[str, str]) -> dict:
    """Score one item.

    - AST categories: correct iff BFCL's ast_checker accepts the calls.
    - irrelevance: correct iff the output parses AND makes no call (stricter than BFCL,
      which also counts unparseable output as "no call").
    - hallucinated: any called function is not in the item's tool list.
    """
    originals = {fn["name"] for fn in item["functions"]}
    names = [name_map.get(c["name"], c["name"]) for c in parsed.calls]
    result = {
        "parse_ok": parsed.parse_ok,
        "n_calls": len(names),
        "hallucinated": any(n not in originals for n in names),
        "correct": False,
        "error": parsed.error,
    }
    if not parsed.parse_ok:
        result["error"] = parsed.error or "parse_failure"
        return result
    if item["category"] == "irrelevance":
        result["correct"] = not names
        result["error"] = None if not names else "called_a_function"
        return result
    if not names:
        result["error"] = "no_call"
        return result

    model_output = [
        {n: copy.deepcopy(c["arguments"])} for n, c in zip(names, parsed.calls, strict=True)
    ]
    ast_checker, language = _checker()
    try:
        res = ast_checker(
            copy.deepcopy(item["functions"]),
            model_output,
            copy.deepcopy(item["ground_truth"]),
            language,
            item["bfcl_category"],
            CHECKER_MODEL_NAME,
        )
    except Exception as e:  # the checker can raise on malformed values; that's a wrong answer
        result["error"] = f"checker_exception: {type(e).__name__}: {e}"
        return result
    result["correct"] = bool(res["valid"])
    if not res["valid"]:
        detail = "; ".join(str(x) for x in res.get("error", []))[:300]
        result["error"] = f"{res.get('error_type')}: {detail}"
    else:
        result["error"] = None
    return result
