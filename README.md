# Fine-tuning a 1.7B model for function calling

Small models can call tools, but they choose the wrong function, drop or garble arguments,
miss parallel calls, and call a tool when none fits. This project fine-tunes
**Qwen3-1.7B** with LoRA in two stages, supervised fine-tuning (SFT) on xLAM and then GRPO
with a deterministic reward, and measures each stage against the untuned model on the
**frozen BFCL v4 test set** with BFCL's own AST checker. The result is shipped as a 4-bit
GGUF that runs on a 4 GB laptop GPU, and compared with an untuned model 4.7× its size.
Everything runs on free compute (Kaggle 2×T4, a laptop) with no paid API.

## Results

<!-- results:start -->
BFCL v4 non-live test set, n = 1240 items (frozen before the first run). Accuracy in %, 95% bootstrap CI in brackets.

| System | What it is | Overall AST | Irrelevance (no call) | Weights (GB) |
|---|---|---|---|---|
| **B0** | Qwen3-1.7B base, zero-shot; tools via the model's own chat template (thinking off) | 87.4 [85.2, 89.5] | 83.3 [78.3, 87.9] | – |
| **S1** | Qwen3-1.7B + LoRA SFT on 15k xLAM examples (incl. 15% no-call); adapter merged for eval | 89.0 [86.9, 91.0] | 75.4 [69.6, 80.8] | – |
| **S2** | Qwen3-1.7B + LoRA SFT (S1) + GRPO on 3k xLAM prompts with a deterministic AST-match reward; adapter merged for eval | 88.1 [85.9, 90.2] | 73.8 [67.9, 79.2] | – |
| **REF** | Qwen3-8B untuned, zero-shot (same prompt and harness as B0); thinking off | 93.1 [91.3, 94.7] | 84.2 [79.2, 88.3] | – |

Main claim, S2 vs. B0 on the same items (paired bootstrap):

- overall AST: +0.7 pts [95% CI -1.5, +2.9]
- irrelevance: -9.6 pts [95% CI -13.8, -5.4]

Full tables, per-category results and the xLAM secondary metric: [results/summary.md](results/summary.md).
<!-- results:end -->

![BFCL accuracy by category](results/figures/ast_by_category.png)

![GRPO reward curves](results/figures/grpo_rewards.png)

![Accuracy vs. model memory](results/figures/accuracy_vs_memory.png)

The table above is written by `scripts/make_report.py` from the run records in
`results/runs/*.json`; no number in this README is typed by hand.

## Systems

| Id | System | Role |
|---|---|---|
| B0 | Qwen3-1.7B, zero-shot | Baseline |
| B1 | Qwen3-1.7B, 3 hand-written few-shot examples | Prompting-only baseline |
| S1 | + LoRA SFT on xLAM | Stage 1 |
| S2 | + GRPO with an AST-match reward, from S1 | Main system |
| S2-q4 | S2 merged, GGUF Q4_K_M in Ollama on a laptop | Deployed version |
| REF | Qwen3-8B, untuned, zero-shot | Larger reference |

Every system goes through the same harness: the same 1,240 test items, one system prompt
(`configs/prompt.yaml`), each model's own chat template with thinking off, one output
parser, and BFCL's `ast_checker` unmodified. An irrelevance item counts as correct only if
the output parses and makes no call. GGUF prompts are rendered with the Hugging Face
template and sent to Ollama raw, so S2-q4 sees byte-identical prompts.

## How it works

```mermaid
flowchart LR
    X[xLAM-60k<br/>pinned revision] --> P[prepare_train_data.py<br/>splits + no-call examples<br/>hashes frozen]
    B[BFCL v4 non-live<br/>1,240 items] --> T[prepare_data.py<br/>frozen test set + sha256 lock]
    P --> SFT[train_sft.py<br/>LoRA SFT · S1]
    SFT --> G[train_grpo.py<br/>GRPO, 5-part reward · S2]
    P -. dev split only .-> SEL[select_checkpoint.py]
    SFT --> SEL
    G --> SEL
    SEL --> E[run_eval.py<br/>same prompt · parser · AST grader]
    T --> E
    G --> M[export_gguf.py<br/>merge → GGUF → Q4_K_M]
    M --> O[Ollama on RTX 3050 4 GB<br/>S2-q4 · latency]
    O --> E
    E --> R[make_report.py<br/>tables · paired bootstrap · charts]
```

- **Data.** xLAM-60k is converted to the same JSON-schema tool format the BFCL items get,
  queries that occur in BFCL are removed, and the SFT / GRPO / dev / xLAM-test splits are
  frozen by hash (`configs/train_data.lock.json`, `results/data_report.md`). About 15% of
  the examples are *no-call*: the tool the query needs is removed, or the tools come from
  another example.
- **SFT (S1).** LoRA r=16 on all attention and MLP projections; loss on the answer only;
  the training prompt is byte-identical to the eval prompt (tested).
- **GRPO (S2).** TRL `GRPOTrainer` from the S1 adapter. Reward = weighted sum of five
  deterministic parts: the output parses into a call, function names match, gold
  arguments match (type-normalized), no invented functions (penalty), and no call on
  no-call items. Weights in `configs/train/grpo.yaml`.
- **Checkpoint choice** for S1 and S2 uses the xLAM dev split only, never the test set.
- **Statistics.** 95% bootstrap CIs per metric, and a paired bootstrap on the same items
  for every comparison.

## Disclosures

- The test set was frozen before the first baseline run, and no hyperparameter, prompt or
  checkpoint was chosen on it.
- One design idea came from a test-set result: S1 lost accuracy on BFCL irrelevance, which
  led to a harder kind of no-call example (one of the query's own tools that the answer
  doesn't use). Whether GRPO trains on it was decided by a rule on dev data only
  (`results/train/S2_data_choice.json`).
- The first GRPO run's reward didn't penalize extra arguments, and S2 learned to add
  optional ones: dev accuracy fell below S1's (33 of 39 dev regressions were extra
  arguments). Its BFCL numbers had been computed before the fix. The reward was fixed
  (extra arguments now cost reward) and GRPO re-run with nothing else changed; the rule
  for the re-run was set before it: ship S2 only if it beats S1 on dev balanced accuracy,
  otherwise ship S1. The first run's results stay in `results/summary.md`.
- 27 of BFCL's 977 function names also occur as xLAM tools (generic names such as
  `circle_area`); they are reported in `results/data_report.md`, not removed.

## Reproduce

Local setup (Windows, Python 3.12 via [uv](https://docs.astral.sh/uv/)):

```
uv sync --extra hf --extra demo
cp .env.example .env        # HF_TOKEN: xLAM is gated (accept its license first)
uv run pytest
```

1. **Data.** `uv run scripts/prepare_data.py` (BFCL test set) and
   `uv run scripts/prepare_train_data.py` (xLAM splits). Both check their lock files.
2. **Baselines and training on Kaggle** (GPU T4×2, Internet on, `HF_TOKEN` secret with
   write access). Each notebook pushes results and checkpoints to a private Hugging Face
   repo after every step, so Run All resumes after a lost session.
   - `notebooks/kaggle_eval.ipynb`: B0, B1, REF.
   - `notebooks/kaggle_sft.ipynb`: S1 training, dev selection, evals.
   - `notebooks/kaggle_grpo.ipynb`: S2 training, dev selection, evals.

   Then pull the results: `uv run scripts/hub_sync.py pull --remote results --local results`.
3. **Export and serve on the laptop** (Ollama installed; llama.cpp cloned for its converter):
   ```
   git clone https://github.com/ggml-org/llama.cpp ../llama.cpp
   uv run scripts/export_gguf.py --llama-cpp ../llama.cpp
   uv run scripts/run_eval.py --system configs/systems/S2-q4.yaml
   uv run scripts/compare_runs.py          # S2 (HF) vs S2-q4 (GGUF), item by item
   uv run scripts/model_sizes.py
   ```
4. **Report.** `uv run scripts/make_report.py` writes `results/summary.md`, the charts,
   `results/resume_bullets.md` and the results block of this README.
5. **Demo.** `ollama pull qwen3:1.7b`, then `uv run scripts/demo.py`: the fine-tuned and the
   base model side by side on your own request and tools.

## Repository

```
configs/      models (pinned revisions), prompt, data, training and one file per system
src/toolcall/ schema conversion, prompt, parser, grader, reward, metrics, backends (HF, Ollama)
scripts/      prepare_*, train_sft, train_grpo, select_checkpoint, run_eval, export_gguf,
              compare_runs, model_sizes, make_report, demo, publish_model, hub_sync
notebooks/    thin Kaggle runners that call the scripts
results/      run records (runs/, dev_runs/, train/), summary.md, figures/
tests/        parser, grader, reward, splits, metrics, chat format
```

## Limits

- BFCL non-live checks the syntax and values of a call (AST match), not whether running it
  would succeed. Multi-turn, live and agentic categories were not evaluated.
- Training data is English, single-turn and synthetic (xLAM).
- Results are from one training run per system; greedy decoding makes each eval
  deterministic, but a second training seed would vary.
