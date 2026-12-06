"""Freeze the BFCL test set: write data/splits/bfcl_test.jsonl and configs/test_set.lock.json.

The lock (committed) records the bfcl-eval version, the hash of every source file and of the
frozen file. Re-running reproduces the same bytes; if they ever differ, this script stops
instead of overwriting the lock (pass --force only if you mean to re-freeze, and log it).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolcall.data import BFCL_VERSION, load_bfcl, sha256_file, write_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="data/splits/bfcl_test.jsonl")
    ap.add_argument("--lock", default="configs/test_set.lock.json")
    ap.add_argument("--force", action="store_true", help="overwrite a lock that doesn't match")
    args = ap.parse_args()

    out, lock_path = ROOT / args.out, ROOT / args.lock
    items, source_sha = load_bfcl()
    write_jsonl(out, items)
    sha = sha256_file(out)
    counts = dict(Counter(item["category"] for item in items))
    lock = {
        "name": "BFCL v4 non-live: simple_python, multiple, parallel, parallel_multiple, irrelevance",  # noqa: E501
        "source": f"bfcl-eval=={BFCL_VERSION} (PyPI)",
        "file": args.out,
        "n": len(items),
        "counts": counts,
        "sha256": sha,
        "source_sha256": source_sha,
    }

    if lock_path.exists():
        old = json.loads(lock_path.read_text(encoding="utf-8"))
        if old["sha256"] != sha and not args.force:
            sys.exit(
                f"Frozen test set changed: lock has {old['sha256'][:12]}, rebuilt file is "
                f"{sha[:12]}. Not overwriting the lock (use --force and note it in PROJECT.md)."
            )
        print(f"Test set matches the lock ({sha[:12]}).")
    if not lock_path.exists() or args.force:
        lock_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote {args.lock}")
    print(f"{len(items)} items {counts} -> {args.out} (sha256 {sha[:12]})")


if __name__ == "__main__":
    main()
