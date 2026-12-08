"""Trainer callback that uploads each checkpoint to the private runs repo as it is saved."""

from __future__ import annotations

from pathlib import Path

from transformers import TrainerCallback

from . import hub


class HubCheckpointSync(TrainerCallback):
    """Rank 0 uploads each checkpoint in the background as soon as it is written.

    An upload failure never stops training: it is counted and printed as a warning.
    """

    def __init__(self, repo_id: str, remote: str):
        self.repo_id, self.remote, self.futures, self.failed = repo_id, remote, [], 0

    def push(self, folder: Path, wait: bool) -> None:
        try:
            fut = hub.push(
                folder, f"{self.remote}/{folder.name}", self.repo_id, folder.name, wait=wait
            )
            if fut is not None and not wait:
                self.futures.append(fut)
        except Exception as e:  # never kill training over an upload
            self.failed += 1
            print(f"WARNING: upload of {folder} failed: {e}", flush=True)

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self.push(Path(args.output_dir) / f"checkpoint-{state.global_step}", False)

    def finish(self, final: Path) -> None:
        for fut in self.futures:
            try:
                fut.result()
            except Exception as e:
                self.failed += 1
                print(f"WARNING: a checkpoint upload failed: {e}", flush=True)
        self.push(final, True)

    def report(self) -> str:
        where = f"https://huggingface.co/{self.repo_id}/tree/main/{self.remote}"
        if self.failed:
            return f"{self.failed} uploads FAILED (see warnings); local copies are complete"
        return f"checkpoints and final adapter uploaded to {where}"
