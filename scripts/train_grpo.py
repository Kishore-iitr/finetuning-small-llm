"""GRPO from the S1 adapter on the xLAM GRPO data (system S2), with TRL's GRPOTrainer.

The model samples `num_generations` answers per prompt; each is scored by the deterministic
reward in src/toolcall/reward.py (same parser as the eval). The five reward components are
separate reward functions, so TRL logs each one's mean (`rewards/<name>/mean`); the weights
come from the config. Prompts are rendered exactly as the eval backend renders them.

Writes LoRA checkpoints to --output-dir every `save_steps` (plus `final/`; with --hub-sync
they also go to ckpt/<output-dir name>/ on the private runs repo) and a training
record to results/train/<run_id>.json (config, data hashes, the full log history with the
reward curves, GPU-hours). Re-running with the same --output-dir resumes from the last
checkpoint.

Examples:
  torchrun --nproc_per_node 2 scripts/train_grpo.py --init-adapter /kaggle/working/ckpt/S1/final \\
      --split grpo --output-dir /kaggle/working/ckpt/S2r2 --hub-sync
  uv run scripts/train_grpo.py --model-path <tiny model> --init-adapter <tiny adapter> \\
      --limit 8 --max-steps 2 --output-dir <tmp>              # CPU smoke test
"""

from __future__ import annotations

import argparse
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

from toolcall.chat_format import render_prompt  # noqa: E402
from toolcall.data import load_train_split  # noqa: E402
from toolcall.prompt import load_prompt_config  # noqa: E402
from toolcall.reward import COMPONENTS, trl_reward_functions  # noqa: E402
from toolcall.runlog import (  # noqa: E402
    detect_gpu,
    git_sha,
    make_run_id,
    package_versions,
    python_version,
    utc_now,
    write_json,
)

TRAIN_LOCK = ROOT / "configs" / "train_data.lock.json"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[12:]),
    )
    ap.add_argument("--config", default="configs/train/grpo.yaml")
    ap.add_argument("--init-adapter", required=True, help="the S1 adapter to continue from")
    ap.add_argument("--split", help="training split (default: the config's data.split)")
    ap.add_argument("--output-dir", default="checkpoints/S2")
    ap.add_argument("--model-path", help="load this model dir instead of the pinned base (smoke)")
    ap.add_argument("--limit", type=int, help="first N training records (smoke tests only)")
    ap.add_argument("--max-steps", type=int, help="override the config's max_steps (smoke tests)")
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
    from datasets import Dataset
    from packaging.version import Version
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig, GRPOTrainer

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    model_cfg = yaml.safe_load((ROOT / "configs/models.yaml").read_text(encoding="utf-8"))[
        cfg["model"]
    ]
    prompt_cfg = load_prompt_config(ROOT / "configs/prompt.yaml")
    tc, gc = cfg["train"], cfg["grpo"]
    split = args.split or cfg["data"]["split"]
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank0 = int(os.environ.get("RANK", "0")) == 0
    cuda = torch.cuda.is_available()
    source = args.model_path or model_cfg["hf_id"]
    revision = None if args.model_path else model_cfg["hf_revision"]
    thinking = model_cfg.get("enable_thinking", False)

    # --- data: the prompt the eval backend would send; gold and tool names for the reward ---
    tok = AutoTokenizer.from_pretrained(source, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    records = load_train_split(split, TRAIN_LOCK, ROOT)
    if args.limit:
        records = records[: args.limit]
    max_prompt = cfg["data"]["max_prompt_tokens"]
    rows, lengths, dropped = [], [], 0
    for rec in records:
        prompt = render_prompt(tok, rec, prompt_cfg, thinking)
        n = len(tok(prompt, add_special_tokens=False)["input_ids"])
        if n > max_prompt:
            dropped += 1
            continue
        lengths.append(n)
        rows.append(
            {
                "prompt": prompt,  # plain text: TRL tokenizes it as is (Qwen adds no BOS)
                "gold": json.dumps(rec["answer"], ensure_ascii=False),
                "tool_names": json.dumps(sorted(t["function"]["name"] for t in rec["tools"])),
                "kind": rec["kind"],
            }
        )
    lengths.sort()
    kinds = {k: sum(r["kind"] == k for r in rows) for k in sorted({r["kind"] for r in rows})}
    if rank0:
        print(
            f"{split}: {len(rows)} prompts ({dropped} longer than {max_prompt} tokens dropped), "
            f"kinds {kinds}, prompt tokens mean {statistics.mean(lengths):.0f}, max {lengths[-1]}"
        )

    # --- model: base + the S1 adapter, trained further ---
    dtype_kw = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(
        source, revision=revision, **{dtype_kw: torch.float16 if cuda else torch.float32}
    )
    model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    lora_dtypes = sorted({str(p.dtype) for p in model.parameters() if p.requires_grad})
    trainable, total = model.get_nb_trainable_parameters()
    if rank0:
        print(f"init adapter {args.init_adapter}: {trainable:,} trainable, dtype {lora_dtypes}")

    max_steps = args.max_steps or tc["max_steps"]
    weights = cfg["reward"]["weights"]
    gargs = GRPOConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=tc["per_device_batch_size"],
        gradient_accumulation_steps=tc["grad_accum"],
        learning_rate=tc["learning_rate"],
        lr_scheduler_type=tc["lr_scheduler"],
        warmup_steps=math.ceil(tc["warmup_ratio"] * max_steps),
        max_steps=max_steps,
        weight_decay=tc["weight_decay"],
        max_grad_norm=tc["max_grad_norm"],
        logging_steps=tc["logging_steps"],
        save_strategy="steps",
        save_steps=tc["save_steps"],
        gradient_checkpointing=tc["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=cuda,
        bf16=False,  # TRL turns bf16 on by default; T4s have no bf16
        seed=tc["seed"],
        data_seed=tc["seed"],
        report_to="none",
        ddp_find_unused_parameters=False,
        num_generations=gc["num_generations"],
        max_completion_length=gc["max_completion_length"],
        temperature=gc["temperature"],
        top_p=gc["top_p"],
        top_k=gc["top_k"],
        beta=gc["beta"],
        loss_type=gc["loss_type"],
        scale_rewards=gc["scale_rewards"],
        mask_truncated_completions=gc["mask_truncated_completions"],
        reward_weights=[weights[c] for c in COMPONENTS],
        remove_unused_columns=False,
    )
    sync = None
    if args.hub_sync:
        from toolcall import hub
        from toolcall.hub_callback import HubCheckpointSync

        # One Hub folder per output dir, so a re-run never mixes with an earlier run's
        # checkpoints (first GRPO run: ckpt/S2; reward with the extra-argument penalty: S2r2).
        sync = HubCheckpointSync(hub.runs_repo(), f"ckpt/{Path(args.output_dir).name}")
    trainer = GRPOTrainer(
        model=model,
        # COMPONENTS order, like reward_weights. The first run had no extra-argument penalty.
        reward_funcs=trl_reward_functions(cfg["reward"].get("extra_arg_penalty", False)),
        args=gargs,
        train_dataset=Dataset.from_list(rows),
        processing_class=tok,
        callbacks=[sync] if sync else None,
    )
    # Every rank looks for a checkpoint; only rank 0 would create the folder (see train_sft).
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    last = None if args.no_resume else get_last_checkpoint(args.output_dir)
    if last and rank0:
        print(f"resuming from {last}")

    started_at, t1 = utc_now(), time.perf_counter()
    trainer.train(resume_from_checkpoint=last)
    duration = time.perf_counter() - t1
    final_dir = Path(args.output_dir) / "final"
    trainer.save_model(str(final_dir))  # adapter only

    if not trainer.is_world_process_zero():
        return
    if sync:
        sync.finish(final_dir)
        print(sync.report())
    run_id = make_run_id(f"{cfg['system_id']}-train")
    lock = json.loads(TRAIN_LOCK.read_text(encoding="utf-8"))
    log = [
        {k: (round(v, 6) if isinstance(v, float) else v) for k, v in h.items()}
        for h in trainer.state.log_history
    ]
    record = {
        "run_id": run_id,
        "system_id": cfg["system_id"],
        "kind": "train",
        "config": {
            "train_config_file": args.config,
            "train": cfg,
            "split": split,
            "init_adapter": args.init_adapter,
            "model": model_cfg if not args.model_path else {"path": args.model_path},
            "prompt_file": "configs/prompt.yaml",
            "limit": args.limit,
            "max_steps_override": args.max_steps,
            "world_size": world,
            "prompts_per_step": tc["per_device_batch_size"]
            * tc["grad_accum"]
            * world
            // gc["num_generations"],
            "completions_per_step": tc["per_device_batch_size"] * tc["grad_accum"] * world,
            "lora_dtype": lora_dtypes,
            "precision": "fp16 base + fp32 LoRA, fp16 autocast" if cuda else "fp32 (CPU)",
            "python": python_version(),
            "packages": package_versions(["trl", "transformers", "torch", "peft", "accelerate"]),
        },
        "git_sha": git_sha(ROOT),
        "dataset": {
            "name": "xlam-function-calling-60k",
            "split": split,
            "sha256": lock["files"][split]["sha256"],
            "n_records": len(records),
            "n_used": len(rows),
            "n_dropped_prompt_too_long": dropped,
            "kinds": kinds,
            "prompt_tokens_mean": round(statistics.mean(lengths), 1),
            "prompt_tokens_max": lengths[-1],
        },
        "trainable_params": trainable,
        "total_params": total,
        "steps": trainer.state.global_step,
        "epochs": round(trainer.state.epoch or 0, 3),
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
            for x in [args.notes, "resumed: duration_s covers this session only." if last else ""]
            if x
        ),
    }
    out = ROOT / args.record_dir / f"{run_id}.json"
    write_json(out, record)
    rewards = [h["reward"] for h in log if "reward" in h]
    print(
        f"wrote {out.as_posix()}: {record['steps']} steps, "
        f"mean reward first/last log {rewards[0] if rewards else None} / "
        f"{rewards[-1] if rewards else None}, {record['duration_s']}s"
    )


if __name__ == "__main__":
    main()
