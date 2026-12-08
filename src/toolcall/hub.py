"""Keep Kaggle outputs on a private Hugging Face repo, so a lost session loses nothing.

The repo mirrors two folders: `results/` (run JSONs, per-item files, dev runs, train records)
and `ckpt/<system>/` (LoRA checkpoints). The Kaggle notebook pulls both at the start, so a
re-run resumes training and skips finished evals, and pushes after every step. Locally,
`scripts/hub_sync.py pull` brings the results into the repo to commit.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

REPO_NAME = "finetuning-small-llm-runs"
README = """---
tags: [run-outputs]
---

# Run outputs for finetuning-small-llm (private)

Synced from Kaggle by `scripts/hub_sync.py`: `results/` (run records) and `ckpt/` (LoRA
checkpoints). Code: https://github.com/Kishore-iitr/finetuning-small-llm
"""


def api():
    from huggingface_hub import HfApi

    return HfApi(token=os.environ.get("HF_TOKEN") or None)


def runs_repo() -> str:
    """HF_RUNS_REPO, else <your user>/finetuning-small-llm-runs."""
    return os.environ.get("HF_RUNS_REPO") or f"{api().whoami()['name']}/{REPO_NAME}"


def ensure_repo(repo_id: str) -> None:
    """Create the private repo if needed and prove the token can write to it."""
    a = api()
    a.create_repo(repo_id, private=True, exist_ok=True)
    a.upload_file(
        path_or_fileobj=README.encode(),
        path_in_repo="README.md",
        repo_id=repo_id,
        commit_message="sync check",
    )


def push(local: Path, remote: str, repo_id: str, message: str = "sync", wait: bool = True):
    """Upload a folder (only what changed is transferred). wait=False returns a future."""
    if not Path(local).exists():
        return None
    return api().upload_folder(
        folder_path=str(local),
        path_in_repo=remote,
        repo_id=repo_id,
        commit_message=message,
        # PEFT writes a README.md model card into each checkpoint; the Hub validates any
        # README.md's metadata, and it isn't needed to resume, so it stays local.
        ignore_patterns=["smoke/*", "**/__pycache__/*", "README.md", "**/README.md"],
        run_as_future=not wait,
    )


def pull(remote: str, local: Path, repo_id: str) -> int:
    """Download `remote/` from the repo into `local/` (merging). Returns files copied."""
    from huggingface_hub import snapshot_download

    files = [f for f in api().list_repo_files(repo_id) if f.startswith(remote.rstrip("/") + "/")]
    if not files:
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_download(repo_id, allow_patterns=[f"{remote.rstrip('/')}/**"], local_dir=tmp)
        src = Path(tmp) / remote
        Path(local).mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, local, dirs_exist_ok=True)
    return len(files)
