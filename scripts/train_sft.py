"""LoRA SFT of the base model on the locked xLAM SFT split (system S1).

Writes LoRA checkpoints to --output-dir every `save_steps` (plus `final/`) and a training
record to results/train/<run_id>.json (config, data hashes, token counts, loss curve,
GPU-hours). Re-running with the same --output-dir resumes from the last checkpoint.

Examples:
  torchrun --nproc_per_node 2 scripts/train_sft.py --output-dir /kaggle/working/ckpt/S1
  uv run scripts/train_sft.py --model-path <tiny model> --limit 32 --max-steps 3 \\
      --output-dir <tmp>                                      # CPU smoke test
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolcall.data import load_train_split  # noqa: E402
from toolcall.prompt import load_prompt_config  # noqa: E402
from toolcall.runlog import (  # noqa: E402
    detect_gpu,
    git_sha,
    make_run_id,
    package_versions,
    python_version,
    utc_now,
    write_json,
)
from toolcall.sft import PadCollator, encode_example  # noqa: E402

TRAIN_LOCK = ROOT / "configs" / "train_data.lock.json"


class ListDataset:
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        return self.rows[i]


def group_by_length_kw(training_args_cls, on: bool) -> dict:
    """transformers >= 5 uses train_sampling_strategy; 4.x had group_by_length."""
    fields = {f.name for f in dataclasses.fields(training_args_cls)}
    if "train_sampling_strategy" in fields:
        return {"train_sampling_strategy": "group_by_length" if on else "random"}
    return {"group_by_length": on}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[5:]),
    )
    ap.add_argument("--config", default="configs/train/sft.yaml")
    ap.add_argument("--output-dir", default="checkpoints/S1")
    ap.add_argument("--model-path", help="load this model dir instead of the pinned base (smoke)")
    ap.add_argument("--limit", type=int, help="first N training records (smoke tests only)")
    ap.add_argument("--max-steps", type=int, help="stop after N optimizer steps (smoke tests)")
    ap.add_argument("--no-resume", action="store_true", help="ignore existing checkpoints")
    ap.add_argument("--record-dir", default="results/train", help="where the train record goes")
    ap.add_argument(
        "--hub-sync",
        action="store_true",
        help="upload each checkpoint to the private runs repo as it is saved (Kaggle)",
    )
    ap.add_argument("--notes", default="")
    args = ap.parse_args()
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass

    # Less fragmentation on 16 GB T4s; must be set before CUDA is initialized.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    import transformers
    from packaging.version import Version
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )
    from transformers.trainer_utils import get_last_checkpoint

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    model_cfg = yaml.safe_load((ROOT / "configs/models.yaml").read_text(encoding="utf-8"))[
        cfg["model"]
    ]
    prompt_cfg = load_prompt_config(ROOT / "configs/prompt.yaml")
    tc, lc = cfg["train"], cfg["lora"]
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank0 = int(os.environ.get("RANK", "0")) == 0
    cuda = torch.cuda.is_available()
    source = args.model_path or model_cfg["hf_id"]
    revision = None if args.model_path else model_cfg["hf_revision"]

    # --- data: same prompt rendering and tokenization as the eval backend ---
    tok = AutoTokenizer.from_pretrained(source, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    records = load_train_split(cfg["data"]["split"], TRAIN_LOCK, ROOT)
    if args.limit:
        records = records[: args.limit]
    max_len = cfg["data"]["max_len"]
    t0 = time.perf_counter()
    rows, dropped = [], 0
    for rec in records:
        ex = encode_example(tok, rec, prompt_cfg, max_len, model_cfg.get("enable_thinking", False))
        if ex is None:
            dropped += 1
        else:
            rows.append(ex)
    lengths = sorted(len(r["input_ids"]) for r in rows)
    completion_tokens = sum(sum(t != -100 for t in r["labels"]) for r in rows)
    if rank0:
        print(
            f"{len(rows)} examples ({dropped} longer than {max_len} dropped), "
            f"tokens: mean {statistics.mean(lengths):.0f}, max {lengths[-1]}; "
            f"tokenized in {time.perf_counter() - t0:.0f}s"
        )

    # --- model + LoRA ---
    dtype_kw = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(
        source, revision=revision, **{dtype_kw: torch.float16 if cuda else torch.float32}
    )
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=lc["r"],
            lora_alpha=lc["alpha"],
            lora_dropout=lc["dropout"],
            target_modules=lc["target_modules"],
            task_type="CAUSAL_LM",
        ),
    )  # LoRA weights are kept in fp32 (PEFT autocasts adapters), so fp16 AMP works on T4
    trainable, total = model.get_nb_trainable_parameters()

    eff_batch = tc["per_device_batch_size"] * tc["grad_accum"] * world
    steps_per_epoch = math.ceil(len(rows) / eff_batch)
    total_steps = args.max_steps or steps_per_epoch * tc["epochs"]
    targs = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=tc["per_device_batch_size"],
        gradient_accumulation_steps=tc["grad_accum"],
        learning_rate=tc["learning_rate"],
        lr_scheduler_type=tc["lr_scheduler"],
        warmup_steps=math.ceil(tc["warmup_ratio"] * total_steps),
        num_train_epochs=tc["epochs"],
        max_steps=args.max_steps or -1,
        weight_decay=tc["weight_decay"],
        max_grad_norm=tc["max_grad_norm"],
        logging_steps=tc["logging_steps"],
        save_strategy="steps",
        save_steps=tc["save_steps"],
        **group_by_length_kw(TrainingArguments, tc["group_by_length"]),
        gradient_checkpointing=tc["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=cuda,
        seed=tc["seed"],
        data_seed=tc["seed"],
        report_to="none",
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        dataloader_num_workers=2 if cuda else 0,
    )
    sync = None
    if args.hub_sync:
        from toolcall import hub

        class HubCheckpointSync(TrainerCallback):
            """Rank 0 uploads each checkpoint in the background as soon as it is written."""

            def __init__(self, repo_id: str, remote: str):
                self.repo_id, self.remote, self.futures, self.failed = repo_id, remote, [], 0

            def push(self, folder: Path, wait: bool) -> None:
                try:
                    fut = hub.push(
                        folder,
                        f"{self.remote}/{folder.name}",
                        self.repo_id,
                        f"{folder.name}",
                        wait=wait,
                    )
                    if fut is not None and not wait:
                        self.futures.append(fut)
                except Exception as e:  # never kill training over an upload
                    self.failed += 1
                    print(f"WARNING: upload of {folder} failed: {e}", flush=True)

            def on_save(self, args_, state, control, **kwargs):
                if state.is_world_process_zero:
                    self.push(Path(args_.output_dir) / f"checkpoint-{state.global_step}", False)

            def finish(self, final: Path) -> None:
                for fut in self.futures:
                    try:
                        fut.result()
                    except Exception as e:
                        self.failed += 1
                        print(f"WARNING: a checkpoint upload failed: {e}", flush=True)
                self.push(final, True)

        sync = HubCheckpointSync(hub.runs_repo(), f"ckpt/{cfg['system_id']}")
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ListDataset(rows),
        data_collator=PadCollator(tok.pad_token_id),
        callbacks=[sync] if sync else None,
    )
    # Every rank looks for a checkpoint to resume from; only rank 0 would create the folder,
    # so on a fresh start rank 1 could find it missing (Kaggle, 2026-12-08).
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    last = None if args.no_resume else get_last_checkpoint(args.output_dir)
    if last and rank0:
        print(f"resuming from {last}")

    started_at, t1 = utc_now(), time.perf_counter()
    result = trainer.train(resume_from_checkpoint=last)
    duration = time.perf_counter() - t1
    final_dir = Path(args.output_dir) / "final"
    trainer.save_model(str(final_dir))  # adapter only

    if not trainer.is_world_process_zero():
        return
    if sync:
        sync.finish(final_dir)
        where = f"https://huggingface.co/{sync.repo_id}/tree/main/{sync.remote}"
        print(
            f"{sync.failed} uploads FAILED (see warnings); local copies are complete"
            if sync.failed
            else f"checkpoints and final adapter uploaded to {where}"
        )
    run_id = make_run_id(f"{cfg['system_id']}-train")
    lock = json.loads(TRAIN_LOCK.read_text(encoding="utf-8"))
    log = [
        {k: h[k] for k in ("step", "epoch", "loss", "learning_rate", "grad_norm") if k in h}
        for h in trainer.state.log_history
        if "loss" in h
    ]
    record = {
        "run_id": run_id,
        "system_id": cfg["system_id"],
        "kind": "train",
        "config": {
            "train_config_file": args.config,
            "train": cfg,
            "model": model_cfg if not args.model_path else {"path": args.model_path},
            "prompt_file": "configs/prompt.yaml",
            "limit": args.limit,
            "max_steps_override": args.max_steps,
            "world_size": world,
            "effective_batch_size": eff_batch,
            "precision": "fp16 base + fp32 LoRA, fp16 autocast" if cuda else "fp32 (CPU)",
            "python": python_version(),
            "packages": package_versions(["transformers", "torch", "peft", "accelerate"]),
        },
        "git_sha": git_sha(ROOT),
        "dataset": {
            "name": "xlam-function-calling-60k",
            "split": cfg["data"]["split"],
            "sha256": lock["files"][cfg["data"]["split"]]["sha256"],
            "n_records": len(records),
            "n_used": len(rows),
            "n_dropped_too_long": dropped,
            "tokens_total": sum(lengths),
            "tokens_completion": completion_tokens,
            "tokens_mean": round(statistics.mean(lengths), 1),
            "tokens_p95": lengths[int(0.95 * (len(lengths) - 1))],
            "tokens_max": lengths[-1],
        },
        "trainable_params": trainable,
        "total_params": total,
        "steps": trainer.state.global_step,
        "epochs": round(trainer.state.epoch or 0, 3),
        "train_loss": round(result.training_loss, 4),
        "resumed_from": last,
        "output_dir": str(args.output_dir),
        "final_adapter": str(final_dir),
        "hardware": detect_gpu() or "CPU",
        "started_at": started_at,
        "duration_s": round(duration, 1),
        "gpu_hours": round(duration * world / 3600, 3) if cuda else 0.0,
        "log_history": log,
        "notes": " ".join(
            x
            for x in [
                args.notes,
                "resumed: duration_s covers this session only." if last else "",
            ]
            if x
        ),
    }
    out = ROOT / args.record_dir / f"{run_id}.json"
    write_json(out, record)
    print(
        f"wrote {out.as_posix()}: {record['steps']} steps, "
        f"train loss {record['train_loss']}, {record['duration_s']}s"
    )


if __name__ == "__main__":
    main()
