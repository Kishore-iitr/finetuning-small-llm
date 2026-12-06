# 01 · Fine-tuning a small LLM for an industry task

**Task: reliable function calling (tool use) for AI agents.** The user confirmed this on 2026-12-06. The other industry tasks at the end are kept only as a reference; don't switch unless the user asks.

## Summary

Fine-tune a ~1.7B open model with LoRA so it calls tools (APIs) correctly: right function, right arguments, and no call when no tool fits. Compare **base model → SFT → SFT + GRPO** on the Berkeley Function Calling Leaderboard (BFCL) test data. Then ship the best model as a 4-bit file served on a 4 GB laptop GPU, and compare its accuracy, latency and cost with a frontier API model.

## Why this gets you hired

- Every company building agents needs reliable tool calls. Many want a small, cheap, private model for it instead of paying a frontier API for every call.
- Shows the full post-training workflow that ML engineer, LLM engineer and applied scientist roles ask about: data preparation, LoRA SFT, RL with a verifiable reward (GRPO), evaluation, quantization and serving.
- The result is one clear sentence: "my 1.7B model reaches X% of the frontier model's accuracy at Y× lower cost".

## What you build

```
xLAM-60k (train) ──> data prep ──> SFT (LoRA, Unsloth) ──> GRPO (reward = parse + AST match)
                       │                                         │
                       └─ synthetic "no tool fits" examples       └─> merge LoRA ─> GGUF Q4_K_M
                                                                                   │
BFCL test data ──> eval harness (same prompts, parser, grader for every system) <──┘
                     ├─ HF checkpoints on Kaggle (vLLM or transformers)
                     ├─ GGUF via Ollama / llama.cpp on the laptop (latency)
                     └─ claude-opus-5-5 via native tool use (reference)
```

## Systems compared (all on the same test items)

| ID | System | Role |
|---|---|---|
| B0 | Base model, zero-shot, tool schemas in the prompt via the model's own tool-calling chat template | Baseline |
| B1 | Base model + 3 fixed few-shot examples | "Prompt engineering only" baseline |
| S1 | B0 + LoRA SFT | Improvement 1 |
| S2 | S1 + GRPO | Improvement 2 (main result) |
| S2-q4 | S2 merged and quantized to GGUF Q4_K_M | Deployed version |
| REF | `claude-opus-5-5` with native tool use | Quality ceiling and cost reference |
| *S3 (stretch)* | S1 + DPO (pairs: gold call vs. the SFT model's wrong call) | Optional third method |

**Base model:** `Qwen/Qwen3-1.7B` (thinking mode **off**: `enable_thinking=False`). At the start, check whether a newer ~1.5–2B instruct model with good Unsloth GRPO support exists, and propose it to the user if so. Stretch: repeat S1/S2 with the 4B size.

## Metrics

| Metric | Definition |
|---|---|
| **AST accuracy** (primary) | BFCL-style abstract-syntax-tree match of predicted calls vs. gold, per category: `simple`, `multiple`, `parallel`, `parallel_multiple`. Overall = unweighted mean of the four. |
| **Irrelevance accuracy** | Share of BFCL `irrelevance` items where the model correctly makes **no** call |
| Parse rate | Share of outputs that parse into a valid call list (or a valid "no call") |
| Hallucinated-function rate | Share of outputs that call a function not in the provided tool list |
| In-distribution accuracy | Exact match on a held-out xLAM split (secondary) |
| Q4 retention | S2-q4 accuracy ÷ S2 (fp16) accuracy |
| Latency | p50/p95 seconds per request and tokens/s. S2-q4 on the RTX 3050 vs. REF over the API, same 200 prompts |
| Cost per 1k calls | REF: from logged usage × price. S2-q4: $0 marginal (local); also report one-time training GPU-hours |

## Data

- **Train:** `Salesforce/xlam-function-calling-60k` (Hugging Face, gated: accept the license; CC-BY-4.0). Fields: `query`, `tools` (JSON), `answers` (JSON list of `{name, arguments}`).
  - SFT: ~15k examples. GRPO: a separate ~3k examples, not used in SFT.
  - **Synthetic "no call" examples (~15% of each set):** pair a query with tools from *another* example, so the right answer is "no call". xLAM has almost none of these, and BFCL tests for it.
- **Test:** BFCL non-live categories (`simple`, `multiple`, `parallel`, `parallel_multiple`, `irrelevance`) from the `gorilla` repo / `bfcl-eval` package. **Pin the commit or version**, because file names change between BFCL versions. Never train on BFCL.
- **Dev:** 500 held-out xLAM examples + 10% of the synthetic no-call set, for checkpoint selection.
- **Contamination check:** report the overlap between train and test by exact query match and by function name. Remove any exact query matches.

## GRPO reward (deterministic, unit-tested)

```
if gold is "no call":   reward = 1.0 if output is a valid "no call" else 0.0
else:
  r_format = 0.2 if output parses into a call list else 0
  r_name   = 0.3 if the multiset of function names equals gold
  r_args   = 0.5 × (fraction of gold (function, arg, value) triples matched, values type-normalized)
  penalty  = -0.2 if any called function is not in the provided tools
  reward   = r_format + r_name + r_args + penalty
```

Keep the weights in config. Log the mean reward of each component during training. If the model learns to game one component (for example, answering "no call" too often), the component curves will show it.

## Stack

Unsloth + TRL (`SFTTrainer`, `GRPOTrainer`), PEFT/LoRA, `datasets`, vLLM or transformers for batch eval on Kaggle, Ollama or llama.cpp for local serving, the `anthropic` SDK for REF, `bfcl-eval` (or a port of its AST checker if the package won't run in the setup), matplotlib, pytest, Gradio for the demo.

## Compute and cost

- **Kaggle T4 (16 GB):** SFT of 1.7B with LoRA on ~15k examples ≈ 1–2 h. GRPO (~500 steps, 8 generations per prompt) ≈ 4–8 h, split across sessions with checkpoints.
- **Laptop RTX 3050 (4 GB):** the 1.7B Q4_K_M GGUF is ~1.1 GB and fits easily. Use it for latency and the demo.
- **API:** REF on ~1,500 BFCL items + 200 latency prompts with `claude-opus-5-5` at low effort ≈ 1,700 × (~1.5k input + ~0.3k output tokens) ≈ $10–15 at $4/$20 per MTok. Confirm with the user before running.

## Milestones

| # | Milestone | Done when | Est. |
|---|---|---|---|
| M0 | Setup: uv project, Kaggle notebook template, HF login, accept the xLAM and model licenses | Notebook clones the repo and runs `scripts/run_eval.py --help` | 0.5 d |
| M1 | Eval harness + B0, B1, REF on BFCL; freeze the test set | Three run JSONs; `make_report.py` prints the first table | 3–4 d |
| M2 | Data pipeline: xLAM → chat format, synthetic no-call examples, splits, contamination report | `data/splits/` built by one script; report committed | 2 d |
| M3 | SFT (S1) | S1 run JSON; S1 beats B1 on overall AST accuracy | 2–3 d |
| M4 | GRPO (S2): reward + tests, training, reward curves, read 30 failures | S2 run JSON; curves in `results/figures/`; failure notes in the Progress log | 4–6 d |
| M5 | Export and serve: merge, GGUF Q4_K_M, Ollama; S2-q4 accuracy; latency/cost benchmark vs. REF | S2-q4 and latency runs logged; Q4 retention computed | 2 d |
| M6 | README, charts, HF Hub model card, Gradio demo, resume bullets | Everything in README.md's "done" list is checked | 2 d |
| *M7* | *Stretch: DPO (S3) and/or the 4B model* | | |

## Charts for the README

1. Grouped bar chart: AST accuracy per category for B0, B1, S1, S2, REF.
2. GRPO training curves: total reward and each reward component.
3. Accuracy vs. cost per 1k calls (log scale): S2-q4 vs. REF.

## Resume bullets (filled in by `make_report.py`)

- Fine-tuned Qwen3-1.7B with LoRA for function calling (SFT + GRPO with a deterministic AST-match reward), raising BFCL accuracy from {B0_ast}% to {S2_ast}% (+{delta_ast} pts) and no-call accuracy from {B0_irr}% to {S2_irr}%.
- Shipped the model as a 4-bit GGUF on a 4 GB laptop GPU: {S2q4_retention}% of full-precision accuracy, p95 latency {S2q4_p95} s, reaching {pct_of_ref}% of Claude Opus 5.5's accuracy at $0 marginal cost vs. ${ref_cost_per_1k} per 1k calls.
- Built a reproducible eval harness (same prompts, parser and grader for local and API models) and published the model and results on Hugging Face.

## Pitfalls

- **Chat-template mismatch** between training, vLLM and GGUF/Ollama silently drops accuracy. Run the same 50 prompts through the HF checkpoint and the GGUF and compare outputs before trusting S2-q4 numbers.
- **Qwen3 thinking mode** must stay off in training and in eval, or the output format drifts.
- **Reward gaming:** if the no-call share in GRPO data is too high, the model learns to refuse. Keep it near 15% and watch the irrelevance and AST metrics together.
- **Kaggle limits:** 12 h sessions and ~30 GPU-h/week. Save LoRA checkpoints every 50–100 steps to `/kaggle/working` and resume from them.
- **BFCL version drift:** pin it, and record the commit in every run config.

## Out of scope (keeps it simple)

Full fine-tuning, multi-turn or live BFCL categories, custom CUDA work, and serving with vLLM on Windows.

## Other industry tasks (same pipeline; swap data, reward and metric)

| Task | Data | GRPO reward | Primary metric | Extra baseline |
|---|---|---|---|---|
| **A. Invoice/receipt → JSON extraction** (fintech, logistics, insurance) | `naver-clova-ix/cord-v2` (use the OCR words included in the annotations as text input) | JSON valid + field-level F1 vs. gold | Field-level F1, whole-document exact match, schema-valid rate | Frontier API with a JSON schema (structured outputs) |
| **B. PII detection and redaction** (banks, healthcare, compliance) | `ai4privacy/pii-masking-400k` (or the 200k/300k versions) | Entity-level F1 of masked spans | Precision/recall/F1 per entity type, **leak rate** (PII left unmasked) | Microsoft Presidio (the industry-standard tool) |
| **C. Financial numerical QA** (fintech, analytics) | FinQA / TAT-QA (questions over report tables and text) | 1 if the numeric answer matches within tolerance | Exact-match accuracy | Frontier API |
| **D. Support-ticket triage** (SaaS support) | `bitext/Bitext-customer-support-llm-chatbot-training-dataset` | 1 per correct field in `{intent, category, urgency}` JSON | Macro-F1 per field | TF-IDF + logistic regression (a classic ML baseline) |

To switch task: replace `scripts/prepare_data.py`, `src/<pkg>/reward.py` and `src/<pkg>/grader.py`, update the metrics table and resume bullets above, and rename the default-task line at the top.

## Progress log

_(Claude appends here at the end of each session: date, what was done, run ids, open problems, next step.)_

### 2026-12-06 — session 1 (stopped early: usage limit)
- **Done:** M0 skeleton committed (`3ef4196`): pyproject (pins `bfcl-eval==2026.3.23`), `.python-version` 3.12, layout, `configs/models.yaml`, `configs/pricing.yaml`, `.env.example`, `.gitignore`. `uv sync` has **not** been run yet.
- **Checked:** uv 0.13.12, git, and Ollama 0.40.21 are installed (`qwen3:1.7b` not pulled yet). `Qwen/Qwen3-1.7B` is not gated, so there's no license to accept. No Claude credentials on this machine yet (`ant` isn't installed and `ANTHROPIC_API_KEY` isn't set).
- **BFCL facts (v4 files in bfcl-eval 2026.3.23):** `BFCL_v4_simple_python` (400), `multiple` (200), `parallel` (200), `parallel_multiple` (200), `irrelevance` (240) = 1,240 items, with gold answers in `data/possible_answer/`.
- **Design decisions (details in the side-session note):** use bfcl-eval's `ast_checker` unmodified, but install it without its dependencies and stub `bfcl_eval.constants.model_config` before import. Its `ast_checker` imports the registry of every model handler, which pins numpy==1.26.4 and pulls in torch, faiss and qwen-agent. That would break Kaggle's environment.
- **Next:** finish M0 (Kaggle notebook, `uv sync`), then M1: `prepare_data.py` (freeze + sha256 lock), schema/prompt/parser/grader with tests, HF, OpenAI-compatible and Claude backends, run JSON + `make_report.py`, and an Ollama smoke test on 20 items.
- **Decision (user, 2026-12-06): no Claude API for testing or evaluation in this project.** All Qwen systems are graded against BFCL's gold answers with the AST checker, which needs no API. REF (`claude-opus-5-5`) is on hold: drop it, or replace it with a free open model run through the same harness on Kaggle. Waiting on the user's choice. Until then, don't build or run the Claude backend, and don't use answers written in Claude Code as a reference: they aren't the same harness, can't be shown to be blind, and have no cost or latency data.
