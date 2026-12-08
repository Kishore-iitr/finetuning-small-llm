"""Run ids, git state and environment info for the run JSON."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def make_run_id(system_id: str, now: datetime | None = None) -> str:
    return f"{(now or datetime.now()).strftime('%Y%m%d-%H%M%S')}_{system_id}"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_sha(root: Path) -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def package_versions(names: list[str]) -> dict[str, str | None]:
    out = {}
    for name in names:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def detect_gpu() -> str | None:
    try:
        import torch

        if torch.cuda.is_available():
            names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            return f"{len(names)}x {names[0]}"
    except ImportError:
        pass
    return None


def python_version() -> str:
    return platform.python_version()


def write_json(path: Path, obj: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )


def find_done_run(
    out_dir: Path, system_id: str, split: str, adapter: str | None, n_full: int, sha256: str
) -> str | None:
    """run_id of a finished full run of this system/adapter on this data, else None.

    Lets the Kaggle notebook be re-run after a lost session: finished evals are skipped.
    """
    for path in sorted(Path(out_dir).glob("*.json"), reverse=True):
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
            ds = run["dataset"]
            same = (
                run["system_id"] == system_id
                and ds["split"] == split
                and not ds.get("subset")
                and ds["n"] == n_full
                and ds["sha256"] == sha256
                and run["config"]["system"]["backend"].get("adapter") == adapter
            )
        except (KeyError, TypeError, ValueError):
            continue
        if same:
            return run["run_id"]
    return None
