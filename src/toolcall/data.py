"""Load the BFCL test data from the pinned bfcl-eval package and freeze it."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import re
from collections.abc import Iterable
from pathlib import Path

BFCL_PACKAGE = "bfcl-eval"
BFCL_VERSION = "2026.3.23"

# Our category name -> BFCL v4 file stem. `simple` is the Python-only simple set
# (BFCL v4 split the old `simple` into simple_python / simple_java / simple_javascript).
CATEGORIES: dict[str, str] = {
    "simple": "simple_python",
    "multiple": "multiple",
    "parallel": "parallel",
    "parallel_multiple": "parallel_multiple",
    "irrelevance": "irrelevance",
}
AST_CATEGORIES: tuple[str, ...] = ("simple", "multiple", "parallel", "parallel_multiple")


def check_bfcl_version() -> str:
    version = importlib.metadata.version(BFCL_PACKAGE)
    if version != BFCL_VERSION:
        raise RuntimeError(f"{BFCL_PACKAGE}=={BFCL_VERSION} is pinned, but {version} is installed")
    return version


def bfcl_data_dir() -> Path:
    spec = importlib.util.find_spec("bfcl_eval")
    if spec is None or spec.origin is None:
        raise RuntimeError("bfcl-eval is not installed")
    return Path(spec.origin).parent / "data"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


# Some xLAM queries contain strings shaped like GitHub access tokens (ghp_...). A model that
# copies one into its answer puts it in the per-item file, and GitHub push protection then
# rejects the commit (2026-12-08). Each such string becomes a placeholder with a hash of it:
# equal strings stay equal and different ones stay different, so re-grading gives the same result.
TOKEN_RE = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{82})\b")


def redact_tokens(text: str) -> str:
    def placeholder(m: re.Match) -> str:
        return f"<redacted-token-{hashlib.sha256(m.group().encode()).hexdigest()[:12]}>"

    return TOKEN_RE.sub(placeholder, text)


def write_jsonl(path: Path, rows: Iterable[dict], mode: str = "w", redact: bool = False) -> None:
    """Deterministic JSONL (sorted keys, LF endings) so the file hash is stable across OSes.

    redact=True masks token-shaped strings (for committed run outputs, never for data splits).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode, encoding="utf-8", newline="\n") as f:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False, sort_keys=True)
            f.write((redact_tokens(line) if redact else line) + "\n")


def load_bfcl() -> tuple[list[dict], dict[str, str]]:
    """Return (items, sha256 of each source file) for the five non-live categories."""
    check_bfcl_version()
    data_dir = bfcl_data_dir()
    items: list[dict] = []
    source_sha: dict[str, str] = {}
    for category, stem in CATEGORIES.items():
        q_path = data_dir / f"BFCL_v4_{stem}.json"
        source_sha[q_path.name] = sha256_file(q_path)
        answers: dict[str, list] = {}
        if category != "irrelevance":
            a_path = data_dir / "possible_answer" / q_path.name
            source_sha[f"possible_answer/{q_path.name}"] = sha256_file(a_path)
            answers = {a["id"]: a["ground_truth"] for a in read_jsonl(a_path)}
        for q in read_jsonl(q_path):
            if len(q["question"]) != 1:
                raise ValueError(f"{q['id']}: expected a single-turn question")
            if category != "irrelevance" and q["id"] not in answers:
                raise ValueError(f"{q['id']}: no ground truth")
            items.append(
                {
                    "id": q["id"],
                    "category": category,
                    "bfcl_category": stem,
                    "messages": q["question"][0],
                    "functions": q["function"],
                    "ground_truth": answers.get(q["id"]),
                }
            )
    return items, source_sha


def load_test_set(data_path: Path, lock_path: Path) -> tuple[list[dict], dict]:
    """Load the frozen test set and refuse to continue if it differs from the lock file."""
    lock = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    if not Path(data_path).exists():
        raise FileNotFoundError(f"{data_path} not found: run `scripts/prepare_data.py` first")
    sha = sha256_file(data_path)
    if sha != lock["sha256"]:
        raise RuntimeError(
            f"{data_path} (sha256 {sha[:12]}) differs from the frozen test set in {lock_path} "
            f"({lock['sha256'][:12]}). Re-create it with scripts/prepare_data.py."
        )
    return read_jsonl(data_path), lock


def load_train_split(split: str, lock_path: Path, root: Path) -> list[dict]:
    """Load an xLAM split (sft/grpo/dev/xlam_test), refusing if it differs from its lock."""
    entry = json.loads(Path(lock_path).read_text(encoding="utf-8"))["files"][split]
    path = Path(root) / entry["file"]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `scripts/prepare_train_data.py` first")
    sha = sha256_file(path)
    if sha != entry["sha256"]:
        raise RuntimeError(
            f"{path} (sha256 {sha[:12]}) differs from {lock_path} ({entry['sha256'][:12]}). "
            "Re-create it with scripts/prepare_train_data.py."
        )
    return read_jsonl(path)


def select_subset(items: list[dict], limit: int | None) -> list[dict]:
    """Deterministic stratified subset: round-robin over categories, in file order."""
    if not limit or limit >= len(items):
        return list(items)
    by_cat: dict[str, list[dict]] = {c: [] for c in CATEGORIES}
    for item in items:
        by_cat[item["category"]].append(item)
    out: list[dict] = []
    i = 0
    while len(out) < limit:
        for cat in CATEGORIES:
            if i < len(by_cat[cat]) and len(out) < limit:
                out.append(by_cat[cat][i])
        i += 1
    return out
