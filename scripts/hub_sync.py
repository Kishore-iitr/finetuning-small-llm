"""Sync run outputs with the private Hugging Face repo (see src/toolcall/hub.py).

  python scripts/hub_sync.py check                                   # create repo, test write
  python scripts/hub_sync.py push --local results --remote results
  python scripts/hub_sync.py pull --remote results --local results  # e.g. locally, to commit
  python scripts/hub_sync.py pull --remote ckpt/S1 --local /kaggle/working/ckpt/S1

Needs HF_TOKEN with write access (env or .env). HF_RUNS_REPO overrides the repo id.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolcall import hub  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[1:]),
    )
    ap.add_argument("action", choices=["check", "push", "pull"])
    ap.add_argument("--local", help="local folder (relative to the repo root, or absolute)")
    ap.add_argument("--remote", help="folder in the Hub repo, e.g. results or ckpt/S1")
    ap.add_argument("--message", default="sync from Kaggle")
    args = ap.parse_args()
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass

    repo_id = hub.runs_repo()
    if args.action == "check":
        try:
            hub.ensure_repo(repo_id)
        except Exception as e:
            sys.exit(
                f"Can't write to https://huggingface.co/{repo_id} ({type(e).__name__}: {e}).\n"
                "HF_TOKEN needs write access: on huggingface.co -> Settings -> Access Tokens, "
                "create a token with 'Write' (or fine-grained: write to your repos), and use it."
            )
        print(f"OK: outputs sync to private repo https://huggingface.co/{repo_id}")
        return
    if not (args.local and args.remote):
        sys.exit("push/pull need --local and --remote")
    local = Path(args.local) if Path(args.local).is_absolute() else ROOT / args.local
    if args.action == "push":
        hub.push(local, args.remote, repo_id, args.message)
        print(f"pushed {local} -> {repo_id}/{args.remote}")
    else:
        n = hub.pull(args.remote, local, repo_id)
        print(f"pulled {n} files {repo_id}/{args.remote} -> {local}")


if __name__ == "__main__":
    main()
