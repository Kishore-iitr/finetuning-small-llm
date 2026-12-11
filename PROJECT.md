# 01 · Fine-tuning a small LLM for an industry task

**Task: reliable function calling (tool use) for AI agents.** The user confirmed this on 2026-12-06. The other industry tasks at the end are kept only as a reference; don't switch unless the user asks.

## Summary

Fine-tune a ~1.7B open model with LoRA so it calls tools (APIs) correctly: right function, right arguments, and no call when no tool fits. Compare **base model → SFT → SFT + GRPO** on the Berkeley Function Calling Leaderboard (BFCL) test data. Then ship the best model as a 4-bit file served on a 4 GB laptop GPU, and compare its accuracy with a 4.7× larger open model (untuned `Qwen/Qwen3-8B`). No paid API is used anywhere in this project (user decision, 2026-12-06).

## Why this gets you hired

- Every company building agents needs reliable tool calls. Many want a small, cheap, private model for it instead of paying a frontier API for every call.
- Shows the full post-training workflow that ML engineer, LLM engineer and applied scientist roles ask about: data preparation, LoRA SFT, RL with a verifiable reward (GRPO), evaluation, quantization and serving.
- The result is one clear sentence: "my fine-tuned 1.7B model reaches X% of the accuracy of an untuned model 4.7× its size, on a 4 GB laptop GPU".

## What you build

```
xLAM-60k (train) ──> data prep ──> SFT (LoRA, Unsloth) ──> GRPO (reward = parse + AST match)
                       │                                         │
                       └─ synthetic "no tool fits" examples       └─> merge LoRA ─> GGUF Q4_K_M
                                                                                   │
BFCL test data ──> eval harness (same prompts, parser, grader for every system) <──┘
                     ├─ HF checkpoints on Kaggle (vLLM or transformers)
                     ├─ GGUF via Ollama / llama.cpp on the laptop (latency)
                     └─ untuned Qwen3-8B on Kaggle 2×T4, same harness (reference)
```

## Systems compared (all on the same test items)

| ID | System | Role |
|---|---|---|
| B0 | Base model, zero-shot, tool schemas in the prompt via the model's own tool-calling chat template | Baseline |
| B1 | Base model + 3 fixed few-shot examples | "Prompt engineering only" baseline |
| S1 | B0 + LoRA SFT | Improvement 1 |
| S2 | S1 + GRPO | Improvement 2 (main result) |
| S2-q4 | S2 merged and quantized to GGUF Q4_K_M | Deployed version |
| REF | `Qwen/Qwen3-8B`, untuned, zero-shot (same prompt and harness as B0) on Kaggle 2×T4 | Larger-model reference (replaces `claude-opus-5-5`: no paid API, user decision 2026-12-06) |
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
| Latency | p50/p95 seconds per request and tokens/s for S2-q4 on the RTX 3050 (200 prompts) |
| Cost | S2-q4: $0 marginal (local). Report one-time training GPU-hours and model memory (GB) vs. REF |

## Data

- **Train:** `Salesforce/xlam-function-calling-60k` (Hugging Face, gated: accept the license; CC-BY-4.0). Fields: `query`, `tools` (JSON), `answers` (JSON list of `{name, arguments}`).
  - SFT: ~15k examples. GRPO: a separate ~3k examples, not used in SFT.
  - **Synthetic "no call" examples (~15% of each set):** the right answer is "no call". xLAM has almost none of these, and BFCL tests for it. Two kinds, half each (user decision 2026-12-07, after M1 showed B0 and REF both fail ~16% of irrelevance items by calling a near-miss function):
    - *random tools:* the query paired with the tools of another example (easy negatives);
    - *dropped answer:* the query with its own tool list minus every function the gold answer calls (same-domain near misses, correct by construction). Only for examples that have at least one other tool.
- **Test:** BFCL non-live categories (`simple`, `multiple`, `parallel`, `parallel_multiple`, `irrelevance`) from the `gorilla` repo / `bfcl-eval` package. **Pin the commit or version**, because file names change between BFCL versions. Never train on BFCL.
- **Dev:** 500 held-out xLAM examples + 10% of the synthetic no-call set, for checkpoint selection.
- **xLAM test:** 1,000 more held-out xLAM examples (same no-call share), never used for any decision. Only for the secondary in-distribution metric.
- **Contamination check:** report the overlap between train and test by exact query match and by function name. Remove any exact query matches.

## GRPO reward (deterministic, unit-tested)

```
if gold is "no call":   reward = 1.0 if output is a valid "no call" else 0.0
else:
  r_format = 0.2 if output parses into a call list else 0
  r_name   = 0.3 if the multiset of function names equals gold
  r_args   = 0.5 × matched gold (function, arg, value) triples / (gold triples + extra args),
             values type-normalized; an extra arg is one the gold call doesn't have
             (changed 2026-12-11: the first GRPO run divided by gold triples only, so extra
             args were free and the model learned to add optional ones)
  penalty  = -0.2 if any called function is not in the provided tools
  reward   = r_format + r_name + r_args + penalty
```

Keep the weights in config. Log the mean reward of each component during training. If the model learns to game one component (for example, answering "no call" too often), the component curves will show it.

## Stack

Unsloth + TRL (`SFTTrainer`, `GRPOTrainer`), PEFT/LoRA (M3 note: SFT uses plain transformers `Trainer` + PEFT instead, see the Progress log, 2026-12-08), `datasets`, vLLM or transformers for batch eval on Kaggle, Ollama or llama.cpp for local serving, `bfcl-eval` (or a port of its AST checker if the package won't run in the setup), matplotlib, pytest, Gradio for the demo.

## Compute and cost

- **Kaggle T4 (16 GB):** SFT of 1.7B with LoRA on ~15k examples ≈ 1–2 h. GRPO (~500 steps, 8 generations per prompt) ≈ 4–8 h, split across sessions with checkpoints.
- **Laptop RTX 3050 (4 GB):** the 1.7B Q4_K_M GGUF is ~1.1 GB and fits easily. Use it for latency and the demo.
- **API:** none. REF is untuned Qwen3-8B (fp16, ~16 GB) split across Kaggle's 2×T4: free GPU time.

## Milestones

| # | Milestone | Done when | Est. |
|---|---|---|---|
| M0 | Setup: uv project, Kaggle notebook template, HF login, accept the xLAM and model licenses | Notebook clones the repo and runs `scripts/run_eval.py --help` | 0.5 d |
| M1 | Eval harness + B0, B1, REF on BFCL; freeze the test set | Three run JSONs; `make_report.py` prints the first table | 3–4 d |
| M2 | Data pipeline: xLAM → chat format, synthetic no-call examples, splits, contamination report | `data/splits/` built by one script; report committed | 2 d |
| M3 | SFT (S1) | S1 run JSON; S1 beats B0, the stronger baseline (user decision 2026-12-07; B1 < B0), on overall AST accuracy | 2–3 d |
| M4 | GRPO (S2): reward + tests, training, reward curves, read 30 failures | S2 run JSON; curves in `results/figures/`; failure notes in the Progress log | 4–6 d |
| M5 | Export and serve: merge, GGUF Q4_K_M, Ollama; S2-q4 accuracy; latency benchmark on the laptop | S2-q4 and latency runs logged; Q4 retention computed | 2 d |
| M6 | README, charts, HF Hub model card, Gradio demo, resume bullets | Everything in README.md's "done" list is checked | 2 d |
| *M7* | *Stretch: DPO (S3) and/or the 4B model* | | |

## Charts for the README

1. Grouped bar chart: AST accuracy per category for B0, B1, S1, S2, REF.
2. GRPO training curves: total reward and each reward component.
3. Accuracy vs. model memory (GB): B0, S2, S2-q4 vs. REF.

## Resume bullets (filled in by `make_report.py`)

- Fine-tuned Qwen3-1.7B with LoRA for function calling (SFT + GRPO with a deterministic AST-match reward), raising BFCL accuracy from {B0_ast}% to {S2_ast}% (+{delta_ast} pts) and no-call accuracy from {B0_irr}% to {S2_irr}%.
- Shipped the model as a 4-bit GGUF on a 4 GB laptop GPU: {S2q4_retention}% of full-precision accuracy at p95 latency {S2q4_p95} s, reaching {pct_of_ref}% of the BFCL accuracy of the untuned 4.7× larger Qwen3-8B ({REF_ast}%).
- Built a reproducible eval harness (same prompts, parser and BFCL AST grader for Hugging Face and GGUF/Ollama models) and published the model and results on Hugging Face.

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

### 2026-12-06 — session 1, continued: M0 + M1 code done (Kaggle runs pending)
- **User decisions:** no paid API in this project. REF is now untuned `Qwen/Qwen3-8B` (rev `b968826d…`) through the same harness on Kaggle 2×T4. The spec above is updated (systems table, metrics, charts, resume bullets); the anthropic dependency and Claude pricing are removed.
- **Test set frozen:** `scripts/prepare_data.py` → `data/splits/bfcl_test.jsonl`, 1,240 items (simple 400, multiple 200, parallel 200, parallel_multiple 200, irrelevance 240), sha256 `4f658e644513…`, lock in `configs/test_set.lock.json` (bfcl-eval 2026.3.23). Rebuilding gives the same bytes; `run_eval.py` refuses a file that doesn't match the lock.
- **Harness:** one prompt (`configs/prompt.yaml`; B1 adds 3 handwritten few-shot examples whose function names and queries don't occur in BFCL; a test checks this) and one parser (`<tool_call>` JSON or server-parsed tool calls). The grader is BFCL's `ast_checker`, unmodified, imported through a stub of `bfcl_eval.constants.model_config` so it needs none of bfcl-eval's heavy dependencies (see `grade.py`). Irrelevance is correct only if the output parses and makes no call (stricter than BFCL). Tool names have "." replaced with "_" for every system and are mapped back before grading. Backends: HF transformers (Kaggle; fp16, batched greedy) and an OpenAI-compatible endpoint (Ollama/llama.cpp). There is no Claude backend.
- **Tests:** 36 pass (`uv run pytest`). They include BFCL's own gold answers for all 1,000 AST items passing through our name mapping and the checker. ruff is clean.
- **Smoke test (not a result):** `qwen3:1.7b` via Ollama with `reasoning_effort: none` (thinking off), 20 stratified items → run `20261206-224746_smoke-ollama` in gitignored `results/smoke/`: parse rate 1.0, 17/20 correct, ~0.9 s p50 per request once loaded. The 3 misses are real model errors (too few calls on parallel items).
- **Checked locally:** Qwen3's chat template renders our system prompt, the tools block and an empty `<think>` block (thinking off) correctly; `<tool_call>` is not a special token.
- **Open problems:**
  1. fp16 on T4 hasn't been tested with real weights (no torch here). The notebook runs a 20-item B0 sanity check first. If it's far below the smoke score or the output is garbage, fp16 may be overflowing: try `dtype: float32` for 1.7B.
  2. Ollama's first request took ~150 s (model load) and the first few were slow. Warm up before any latency run (M5).
  3. uv couldn't create its Python 3.12 minor-version link on this machine. The venv was created with `uv venv --python <path to the uv-managed 3.12.16 python.exe>`.
- **Next (user):** push the repo to a public GitHub repo, then run `notebooks/kaggle_eval.ipynb` on Kaggle (GPU T4 ×2) for B0, B1, REF. Download `results_runs.zip`, unzip into this repo and commit. Then `uv run scripts/make_report.py` prints the first table, which closes M1. **Then M2** (xLAM: accept its license on HF, add `HF_TOKEN` to `.env`).

### 2026-12-07 — M1 done: B0, B1, REF on the frozen test set
- **Runs** (Kaggle 2×T4, commit `fb29a27`, test-set sha matches the lock, n = 1,240, no truncated outputs; transformers 5.20.2, torch 2.11.0+cu130, Python 3.13.16):
  - `20261206-174637_B0`: overall AST 87.4% [85.2, 89.5], irrelevance 83.3%, parse rate 99.8%, 599 s.
  - `20261206-175649_B1`: overall AST 86.4% [84.1, 88.6], irrelevance 55.8%, 766 s.
  - `20261206-180948_REF` (Qwen3-8B): overall AST 93.1% [91.3, 94.7], irrelevance 84.2%, 1,980 s.
  - fp16 on T4 was fine: parse rate ≥ 99.8% for all three, and the sanity check matched the local smoke test.
- **Paired (same items):** REF − B0 = +5.6 pts AST [+3.6, +7.6]; this is the headroom. B1 − B0 = −1.1 AST [−2.6, +0.4] and **−27.5 pts irrelevance** [−33.3, −22.1]: the few-shot examples make the model call a function far more readily (66 no-call items flipped from right to wrong). `make_report.py` locally reproduces Kaggle's summary byte for byte; it now also reports REF − B0.
- **Where B0 fails (156 items):**
  1. **Parallel items, too few calls:** 29 items, e.g. 2 calls when 4 are needed.
  2. **Argument formats that don't match BFCL's accepted values:** 44 parallel "cannot_find_match" plus 25 simple/multiple value errors, e.g. `interest_rate: 4` vs `0.04`, `"New York"` vs `"New York, NY"`, `"human cell"` vs `"human"`.
  3. **Calling a near-miss function on irrelevance items:** 40 items, e.g. a boiling-point tool for a freezing-point question.
  REF gets 35 items wrong that B0 gets right, so neither model's errors are a subset of the other's.
- **Proposals for the user (not applied; they change the spec):**
  1. **M2 no-call data:** build some synthetic no-call examples with *near-miss* tools (same domain or a similar description) instead of only tools from a random other example. BFCL's irrelevance items are near misses, and random tools are too easy to teach this.
  2. **M3 bar:** the spec says "S1 beats B1", but B0 is the stronger baseline (B1 < B0). Use "S1 beats B0" instead.
  3. **Headroom is modest:** B0 is already at 87.4%, against 93.1% for an 8B model. A realistic S2 claim is "closes most of the gap to a 4.7× larger model", not a big jump.
- **Next:** M2 data pipeline (accept the xLAM license on Hugging Face, put `HF_TOKEN` in `.env`), once the user has decided on proposals 1 and 2.

### 2026-12-07 — M2 code done (real splits pending the xLAM token)
- **User decisions** (reply "continue" to the M1 proposals, read as yes to both; correct me if not): (1) no-call training data is half *dropped answer* (near misses), half *random tools*; (2) the M3 bar is "S1 beats B0". Both are written into the Data section and the milestone table above.
- **Built:** `scripts/prepare_train_data.py` (one script: download xLAM at the pinned revision, convert, remove exact query matches with the BFCL test set, build the splits, freeze their hashes in `configs/train_data.lock.json`, write `results/data_report.md`); `src/toolcall/xlam.py` (xLAM types such as `"int, optional"`, `List[str]`, `Optional[float]` → the same JSON-schema tools BFCL items get, names sanitized the same way); `src/toolcall/splits.py` (splits + both no-call kinds + function-name overlap); `src/toolcall/chat_format.py` (training record → chat + target completion); `load_train_split` in `data.py` (refuses a split whose hash differs from the lock). Sizes in `configs/data.yaml`, seed 13: SFT 15,000 (12,750 call + 2,250 no-call), GRPO 3,000 (2,550 + 450), dev 770 (500 + 270), xLAM test 1,000 (850 + 150). Every xLAM row is used at most once across all splits; held-out splits are taken first.
- **Checked:** 74 tests pass (ruff clean), including properties of the splits on a synthetic xLAM-format set (sources disjoint across splits, dropped-answer tools never include a gold function, random-tools donors share no name with the query's own tools, contaminated query removed, deterministic). With the cached Qwen3-1.7B tokenizer, the training prompt is byte-identical to the prompt the eval backend renders, and the target completion parses back to the gold calls (no-call target: the reply text + `<|im_end|>`). End-to-end run of the script on 25k synthetic rows: re-run reproduces the same hashes; a changed split is refused without overwriting anything.
- **Open:** the real splits and `results/data_report.md` need the xLAM file. No `HF_TOKEN` is set locally. Risk to check on the real data: a *dropped answer* example is mislabeled if one of the remaining tools can still do the job (read ~30 of them before M3).
- **Next (user):** accept the license at https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k and put `HF_TOKEN=...` in `.env`. Then `uv run scripts/prepare_train_data.py` builds and freezes the splits (commit the lock and the report), and M3 (SFT on Kaggle; the notebook will need `HF_TOKEN` as a Kaggle secret to rebuild the same locked splits there).

### 2026-12-07 — M2 done: real xLAM splits built and frozen
- **Built** with `uv run scripts/prepare_train_data.py` (HF_TOKEN in `.env`). Source: xLAM @ `26d14ebf`, file sha256 `4ef5c6f0dc55`, 60,000 rows. Split hashes are in `configs/train_data.lock.json`: sft `c383f31d6ff9`, grpo `d02b26f6e795`, dev `80263338398f`, xlam_test `d224f6a509a1`. Three builds gave the same hashes. Sizes are as planned; about 52% of the call examples have more than one call. Details: `results/data_report.md`.
- **Skipped 260 rows:** 259 give the same name to two different tools (ambiguous), and 1 lists the same tool twice.
- **Contamination:** 5 xLAM rows are exact copies of BFCL test questions and were removed: `simple_python_9` appears 4 times, `simple_python_310` once. The report lists them.
- **Function-name overlap** (reported, not removed, as the spec says): 27 of the 977 BFCL test function names also occur as xLAM tools. They are generic names such as `circle_area`, `triangle_area` and `solve_quadratic`. 1,581 SFT examples contain one of them.
- **Read 30 "dropped answer" no-call examples** (SFT, random sample):
  - 0 clearly mislabeled. 1 borderline: xLAM 6929, where a kept Instagram-highlights tool takes a username but the query gives a user ID.
  - About half keep a same-domain tool, e.g. MLS standings with only an F1-standings tool left, or stock tools for a market-trends query.
  - The rest keep unrelated tools, because xLAM's distractor tools are often random. On average these are easier than BFCL's near misses.
- **Next:** M3, SFT (S1) on Kaggle. The notebook needs `HF_TOKEN` as a Kaggle secret to rebuild the same locked splits. Optional idea (not in the spec): also report S1 − B0 on the BFCL items whose function names never occur in training, so the gain can't be put down to seen names.

### 2026-12-08 — M3 code done (Kaggle run pending)
- **Built:**
  - `scripts/train_sft.py` + `configs/train/sft.yaml`: LoRA SFT with transformers `Trainer` + PEFT.
    - LoRA r=16, α=32, dropout 0.05, on all attention and MLP projections.
    - lr 2e-4 cosine with 3% warmup, 1 epoch, effective batch 32 on 2×T4 (2 per GPU × 8 accumulation steps).
    - fp16 base model with fp32 LoRA weights, gradient checkpointing, length-grouped batches.
    - Checkpoints every 50 steps; re-running resumes automatically.
    - Loss is on the completion only. The prompt tokens are identical to what the eval backend sends (tested with the real Qwen3 tokenizer).
    - Writes a training record to `results/train/*.json`: data hashes, token counts, loss curve, GPU-hours.
  - `scripts/select_checkpoint.py`: picks the checkpoint on the **dev** split, among the checkpoints nearest 50% and 75% of training plus the final one. The score is balanced accuracy (mean of call and no-call exact match). It never touches the BFCL test set.
  - Harness:
    - `run_eval.py --dataset dev|xlam_test`: same prompt and parser, graded by a new exact-match grader (`grade_exact`, tested).
    - `make_report.py` adds a secondary xLAM-test table and ignores dev runs.
    - The HF backend merges the LoRA adapter before generating.
    - `configs/systems/S1.yaml` refuses to run without `--adapter`, so the base model can never be scored as S1.
  - `notebooks/kaggle_sft.ipynb` runs, in order:
    - fail-fast install, with HF_TOKEN from Kaggle secrets;
    - data rebuild, checked against both locks;
    - a 2-step GPU smoke test;
    - training, then dev selection;
    - S1 on BFCL, then B0 and S1 on xLAM test;
    - zips of the results and the adapter.
- **Decision (mine, reversible):** SFT uses plain transformers `Trainer` + PEFT, not Unsloth / TRL `SFTTrainer` as the Stack line says. Reasons:
  - it tokenizes the prompt exactly like the eval backend;
  - it needs no extra install on Kaggle;
  - it could be tested end to end on CPU before spending GPU hours.
  TRL is still planned for GRPO in M4.
- **Measured on the SFT split** (Qwen3 tokenizer): 8.9M tokens in total, of which 0.74M are completion tokens. The median example is 553 tokens, p99 1,327, max 2,285. `max_len` 2,048 drops 4 examples. Batch size is 2 per GPU because a batch of 4 × 2,048 tokens needs about 10 GB just for fp32 logits over the 152k vocabulary.
- **Checked:**
  - 90 tests pass; ruff is clean; `make_report.py` still reproduces the M1 summary unchanged.
  - CPU smoke on a tiny random Qwen3 (2 layers): train 4 steps → checkpoints → resume to step 6 → selection over 3 candidates on 8 dev items → eval with the merged adapter.
  - Training also ran under Kaggle's versions (transformers 5.20.2, peft 0.21.2). Both versions renamed `group_by_length` to `train_sampling_strategy`; the script handles both names.
  - **Not checked locally:** fp16 on GPU and training across both GPUs. The notebook's smoke cell does that first.
- **Note on the secondary metric:** xLAM exact match is strict, so an extra optional argument counts as wrong. In a 10-item local check, qwen3:1.7b in Ollama added `material: "copper"`, a default the tool describes but the gold answer leaves out. xLAM's declared defaults are too noisy to normalize against (e.g. `"default": "copper"` on numeric parameters), so they're left alone. The BFCL grader is unaffected.
- **Next (user):** push, then run `notebooks/kaggle_sft.ipynb` on Kaggle (T4×2, Internet on, `HF_TOKEN` secret, Save & Run All). Download `s1_results.zip` and `s1_adapter.zip`. Then: unzip, commit, and check "S1 beats B0" with the paired bootstrap.
- **2026-12-08, first Kaggle attempts:**
  1. The `HF_TOKEN` secret wasn't attached; the notebook now checks it first.
  2. Kaggle's torchao 0.10 makes PEFT refuse to build LoRA layers; the notebook now uninstalls torchao.
  3. The full training run died at step 1 while the 128-example smoke test passed. The likely cause is CUDA out of memory: length-grouped batching puts the longest batch (2 × ~2,048 tokens) first. The batch is now 1 per GPU × 16 accumulation steps (same effective batch of 32), and `expandable_segments` is on. In the running session the user applies this by editing the cloned config, so that run's git sha shows `-dirty`; the full config is in the train record.

### 2026-12-08 — first full S1 run finished on Kaggle, then its files were lost
- The pipeline ran to the end in an interactive Kaggle session (batch 1 per GPU × 16 accumulation steps; the git sha was dirty because of the config edit). Then the session restarted and `/kaggle/working` was wiped: run JSONs, per-item files, checkpoints and the adapter are all gone. **None of these numbers can be cited.** They exist only as console output the user pasted, and nothing here can reproduce them. Noted only as a guide for the re-run:
  - Training: 469 steps, 5,502 s on 2×T4, train loss 0.0415; 4 of 15,000 examples dropped for length.
  - Dev (balanced acc): step 250 0.879, step 350 0.890, final 0.891 (selected).
  - BFCL: S1 AST 88.3% vs B0 87.4%, paired diff +0.9 [−1.2, +2.9], so **not significant**. Irrelevance 75.8% vs 83.3%, paired diff −7.5 [−11.2, −3.8], a **significant drop**. Parallel went 80.0 → 86.0.
  - xLAM test exact match: B0 72.9%, S1 82.8%.
- **Reading (not a tuning decision):**
  - SFT helps in-distribution (xLAM) and on parallel calls, but the model calls a function more readily on BFCL's near-miss irrelevance items.
  - The dev split can't see this. Dev no-call accuracy was 97%, because xLAM's no-call examples are mostly easy (see the M2 log).
  - Changing the S1 recipe because of these BFCL numbers would be tuning on the test set. So S1 is re-run unchanged, and the irrelevance drop is reported as a finding. Any fix belongs to M4 and must be chosen on dev, which would first need near-miss no-call examples to be able to measure it.
- **Persistence (user's rule from now on, also added to ai-portfolio/CLAUDE.md):**
  - Kaggle outputs go to the private repo `huggingface.co/kishore-iitr/finetuning-small-llm-runs`, via `scripts/hub_sync.py` (check / push / pull).
  - `train_sft.py --hub-sync` uploads each checkpoint in the background as it is saved, and the final adapter at the end. PEFT's model cards stay local.
  - `run_eval.py --skip-if-done` skips finished runs.
  - Both notebooks pull at the start and push after every step, so after a lost session "Run All" resumes training and skips finished work.
  - Tested locally with the tiny model: checkpoints uploaded → local copy deleted → pulled back → training resumed from step 4. The results folder round-trips byte for byte. The test checkpoints were then deleted from the Hub.
  - 93 tests pass.
- **Next (user):** push, then Run All on `notebooks/kaggle_sft.ipynb`. The `HF_TOKEN` secret must have write access; the current fine-grained token has it. Then, locally: `uv run scripts/hub_sync.py pull --remote results --local results`, make the report, commit.
- **2026-12-08, re-run attempt:** training failed at once. Rank 1 raised `FileNotFoundError` for `/kaggle/working/ckpt/S1` in `get_last_checkpoint`. On a fresh start the Hub pull copies no files, so the folder doesn't exist, and only rank 0 creates it. Fix: `train_sft.py` now creates the output folder on every rank before looking for a checkpoint. A 1-step local smoke run into a new folder passed.

### 2026-12-08 — M3 done: S1 trained and evaluated on Kaggle (persisted on the Hub)
- **Run:** Kaggle 2×T4, code at `ae6795a` (clean), so without the `0e8bf01` folder fix, which changes nothing else. Everything was pushed to the private repo `kishore-iitr/finetuning-small-llm-runs` (results plus `ckpt/S1/checkpoint-*` and `final`) and pulled from there into `results/`.
- **Training** (`results/train/20261208-160407_S1-train.json`): 469 steps, 1 epoch, 14,996 examples (4 dropped for length), train loss 0.0415, 5,570 s = 3.1 GPU-hours.
- **Checkpoint choice** on xLAM dev only (`results/train/S1_selection.json`). Balanced accuracy was 0.889 at step 250, 0.892 at step 350 and 0.895 at `final` (step 469), so `final` was chosen.
- **BFCL test** (`20261208-163213_S1` vs `20261206-174637_B0`):
  - Overall AST: S1 89.0 vs B0 87.4; paired S1 − B0 = +1.6 pts [95% CI −0.4, +3.7]. **The M3 bar ("S1 beats B0 on overall AST") is met on the point estimate only.** The difference is not significant at 95%.
  - Irrelevance: 75.4 vs 83.3; paired diff −7.9 [−11.7, −4.2]. This is a **significant drop**: after SFT the model calls a tool more often when none fits.
  - Parallel: 87.0 vs 80.0. Untuned Qwen3-8B (REF) is still ahead: S1 − REF = −4.1 [−6.1, −2.0].
  - These numbers are close to the lost run's console output (AST 88.3, irrelevance 75.8), so the result holds across two training runs.
- **xLAM test, in-distribution** (`20261208-165443_S1_xlam_test` vs `20261208-164300_B0_xlam_test`), exact match:
  - Overall: 72.9 → 82.1, paired +9.2 [+7.0, +11.4].
  - Call items: +10.0 [+7.5, +12.7].
  - No-call items: +4.7 [+2.0, +8.7].
- **Report:** `make_report.py` now gives a CI for xLAM exact match (micro mean, categories weighted by size) and paired S1 − B0 lines for the xLAM split. The test for this is in `tests/test_metrics.py`; 94 tests pass.
- **Reading:** SFT on xLAM clearly helps in-distribution. It transfers only weakly to BFCL calls, and it hurts BFCL no-call. xLAM's no-call examples are easy: dev no-call accuracy is 97%, against 75% on BFCL irrelevance. So the M4 reward and data can target near-miss no-call cases. Any choice must be made on dev, which first needs near-miss no-call dev items to be able to measure it.
- **Next:** M4 (GRPO, S2), starting from the S1 `final` adapter, which is in the Hub runs repo.
- **Push blocked, then fixed (2026-12-08):** GitHub push protection rejected the M3 commit. A string shaped like a GitHub access token (`ghp_…`) from an xLAM test query appeared in the B0 and S1 per-item files, because the models copied it into a tool argument. `run_eval.py` now masks such strings when it writes per-item files, as `<redacted-token-<sha256[:12]>>`. Equal strings stay equal, so re-grading a file gives the same result. The two files were masked the same way, and their metrics are unchanged. The data splits are not touched, so their hashes stand. The unpushed commits were redone so that no commit contains the string.

### 2026-12-09 — M4 code done (GRPO, S2); the Kaggle run is pending
- **User decision (2026-12-08): "measure first".** GRPO's no-call examples are the easy kinds: S1 declines 99.3% of the random-tools ones and 94.8% of the dropped-answer ones on dev, but only 75.4% of BFCL irrelevance items. So a third, harder kind is built: **one tool**, meaning the query plus ONE of its own tools that the gold answer doesn't call.
  - B0 and S1 are measured on a dev set of these first. If S1 declines fewer of them than B0, GRPO trains on `grpo_mix`, otherwise on `grpo`.
  - In `grpo_mix` the 15% no-call share is split three ways: 150 random, 150 dropped and 150 one-tool. Same size and the same 2,550 call examples.
  - `scripts/choose_grpo_split.py` applies the rule (point estimates; the paired CI is recorded) and writes `results/train/S2_data_choice.json`.
  - **Disclosure:** the idea for this kind came from S1's drop on BFCL irrelevance, a test-set result. The choice itself uses dev data only.
- **Data:** `dev_single` (300) and `grpo_mix` (3,000) are built after the four frozen splits, from xLAM rows none of them use.
  - The four frozen splits came out byte-identical. The lock gained the two new entries (`dev_single` sha `cb6e48e6b7ef`, `grpo_mix` sha `c7e7d36b56bc`).
  - `prepare_train_data.py` now adds a new split to the lock but still stops if an existing split changes.
  - I read 30 `dev_single` items. 29 are clear misses. One is borderline: xLAM 19363 asks for a stock summary and gets a stock-profile tool; it was kept.
  - xLAM tool lists are often mixed-domain, so the one spare tool is often unrelated rather than a near miss.
- **Reward** (`src/toolcall/reward.py`, 10 tests):
  - As in the spec. Each component is a unit score (a rate), and the weights are in `configs/train/grpo.yaml`.
  - Choices the spec leaves open: "format" needs at least one parsed call, so refusing a call item earns nothing. "args" is the share of gold (function, argument, value) triples matched as multisets, with values type-normalized as in the grader; extra arguments are free. A gold answer with no arguments scores args = name.
- **Trainer** (`scripts/train_grpo.py`):
  - TRL 1.19 `GRPOTrainer`, continuing the S1 adapter. As in M3, Unsloth is not used.
  - Prompts are rendered exactly as the eval backend renders them. The five components are separate reward functions, so TRL logs each one's mean.
  - Settings: 500 steps, 4 prompts × 8 samples per step on 2 GPUs (about 2/3 of an epoch), lr 1e-5 cosine with 3% warmup, temperature 1.0, beta 0 (no KL term, no reference model; TRL's default), loss `dapo`, cut-off answers masked.
  - Limits: prompts up to 1,536 tokens (drops 1–2 of 3,000); answers up to 256 tokens (gold max 292; 2 of 3,000 are longer).
  - Checkpoints every 50 steps go to the Hub; a re-run resumes.
- **Other changes:**
  - `HubCheckpointSync` moved to `src/toolcall/hub_callback.py`, shared by SFT and GRPO.
  - The Python floor is raised to 3.11, because TRL needs it.
  - `run_eval.py` accepts `--dataset dev_single`.
  - The report adds GRPO reward curves (small multiples, `results/figures/grpo_rewards.png`) and a `dev_single` table.
  - `select_checkpoint.py` is reused for S2 with S1's rule: the checkpoints nearest 50% and 75% of training plus final, best `balanced_acc` on dev.
- **Checks:**
  - CPU smoke test on the tiny Qwen3: 2 GRPO steps from a tiny adapter, resume to step 4, then the eval loads the GRPO adapter on `dev_single`.
  - 107 tests pass.
  - fp16 and two-GPU GRPO are untested until the notebook's smoke cell runs.
- **Next (user):** push, then run `notebooks/kaggle_grpo.ipynb` (T4×2, Internet on, `HF_TOKEN` with write access).
  - Estimate: about 5–7 h, roughly 10–14 of the ~30 free GPU-hours a week. GRPO speed on T4 is a first guess, and the training log shows the real pace.
  - Then, locally: pull `results`, build the report, and read 30 S2 failures on dev. The M4 done-when needs these failure notes and the curves.

### 2026-12-11 — M4 to M6 code written; nothing run yet (user's request: write now, run later)
- **GRPO smoke failure on Kaggle (2026-12-10):** CUDA out of memory, but GRPO itself held only ~4.5 GiB. Another process already held ~9.8 GiB on each T4, most likely a run left over from an interrupted cell. Fix for the user: restart the session, then Run All. `kaggle_grpo.ipynb` now checks that the GPUs are free before the smoke test and before training (`3f75394`). A leftover repo clone is now brought to the latest commit instead of being reused (`de85a99`). Both pushed.
- **Dev data choice for GRPO** (Kaggle runs on the Hub, not yet pulled into `results/`): on `dev_single`, B0 `20261210-133348_B0_dev_single` declines 93.0%, S1 `20261210-133641_S1_dev_single` 96.0%; paired S1 − B0 = +3.0 [+1.3, +5.0]. S1 is not worse, so the rule picked split `grpo` (`results/train/S2_data_choice.json` on the Hub).
- **M4 (still to run):** `scripts/sample_failures.py` writes N failures of a run (default: S2's dev run of the checkpoint chosen on dev) to `results/failures/`, spread over error kinds. This serves the "read 30 failures" step.
- **M5 code:**
  - `src/toolcall/backends/ollama_raw.py` (`type: ollama_raw`): renders the prompt with the HF chat template and sends it to Ollama with `raw: true`, so the GGUF sees byte-identical prompts. This is the PROJECT.md template-mismatch pitfall, solved by construction; tested against the HF backend's prompt. One request at a time, after a warm-up. Prompts that would not fit `num_ctx` are errors, never truncated. Each run records the Ollama version and the model digest, size and quantization (`config.backend_info`).
  - `configs/systems/S2-q4.yaml`, plus optional `S2-f16.yaml` (control: runtime without quantization).
  - `scripts/export_gguf.py`: S2 adapter (chosen on dev, pulled from the Hub) → merged fp16 on the CPU → llama.cpp `convert_hf_to_gguf.py` → `ollama create toolcall-s2:q4_k_m --quantize q4_K_M`. Writes `results/export/S2_export.json` (hashes, sizes, llama.cpp commit, Ollama version, digests). Big files go to `exports/` (gitignored).
  - `scripts/compare_runs.py`: S2 (HF, Kaggle) vs S2-q4 (GGUF) item by item: identical text, identical calls and the same verdict on the first 50 items and on all of them. Writes to `results/checks/`.
  - `scripts/model_sizes.py`: measured weight sizes (Hub file sizes for B0 and REF, the merged S2, the Ollama Q4 model) → `results/model_sizes.json`.
  - Latency comes from the full S2-q4 BFCL run (1,240 requests one at a time), which is more than the 200 prompts the spec asks for, so no separate latency run is needed.
  - `make_report.py`: a deployment section (Q4 retention, paired S2-q4 − S2, p50/p95 latency, tokens/s, the HF-vs-GGUF check, training GPU-hours, the sizes table) and chart 3, `results/figures/accuracy_vs_memory.png`.
- **M6 code:**
  - `README.md`: pitch, systems, mermaid diagram, disclosures (incl. the `dev_single` idea coming from a test result), reproduce steps. It contains no typed numbers: `make_report.py` writes `results/headline.md` and replaces the README text between `<!-- results:start -->` and `<!-- results:end -->` with it.
  - `scripts/demo.py`: Gradio, fine-tuned S2-q4 next to the base `qwen3:1.7b` in Ollama, with the eval's prompt and parser and 4 hand-written examples (not from BFCL or xLAM). New optional extra: `uv sync --extra hf --extra demo`.
  - `scripts/publish_model.py`: builds `exports/hub_model/` (adapter, Q4 GGUF, model card with `results/headline.md`). It uploads only with `--push`; public unless `--private`.
- **Checked:** 117 tests pass, ruff clean. The new report sections and chart were built in memory from the real B0/S1/REF runs, with S1 relabelled as S2 and S2-q4 and fake sizes (format check only; written to the scratchpad, nothing in `results/` changed). **Not run:** the GRPO training, export, S2-q4 eval, demo and publishing.
- **Next (user), in order:**
  1. Kaggle: restart the session, Run All `notebooks/kaggle_grpo.ipynb`.
  2. Locally: `uv run scripts/hub_sync.py pull --remote results --local results`, then `uv run scripts/sample_failures.py` and read the 30 failures (closes M4 with the curves).
  3. `git clone https://github.com/ggml-org/llama.cpp ../llama.cpp`, then `uv sync --extra hf --extra demo`, `uv run scripts/export_gguf.py --llama-cpp ../llama.cpp`, `uv run scripts/run_eval.py --system configs/systems/S2-q4.yaml --limit 50` (a quick check; subset runs are left out of the report), then the full run without `--limit`, `uv run scripts/compare_runs.py`, `uv run scripts/model_sizes.py`, `uv run scripts/make_report.py`.
  4. `uv run scripts/demo.py`, then `uv run scripts/publish_model.py` (build, read the card), then `--push` when happy.

### 2026-12-11 — M4 run done: S2 (GRPO) is worse than S1
- **Runs** (Kaggle 2×T4, pulled from the Hub runs repo): train `20261210-181000_S2-train`, selection `results/train/S2_selection.json`, BFCL `20261210-183851_S2`, xLAM test `20261210-184912_S2_xlam_test`, dev `20261210-181005/181943/182916_S2_dev`, `dev_single` `20261210-190211_S2_dev_single`.
  - Git sha `6370671-dirty`. The recorded training config is identical to the committed `configs/train/grpo.yaml`. The flag counts modified tracked files, and the notebook pulls `results/` (summary, figures) from the Hub into the clone, which is the likely cause.
  - Training: split `grpo` (dev_single rule), 500 steps, 2,998 prompts used (2 too long), 4.377 GPU-hours in the last session (resumed from step 200; the earlier session's time isn't in the record).
- **Dev selection:** balanced accuracy 0.859 at step 250 (chosen), 0.850 at 350 and at 500. **S1 had 0.895**, so GRPO lowered the dev score at every checkpoint (call items 0.82 → 0.756; no-call 0.970 → 0.963).
- **BFCL test** (paired, same 1,240 items):
  - S2 − S1: overall AST −0.9 [−2.3, +0.5]; irrelevance −1.7 [−3.3, −0.4].
  - S2 − B0: overall AST +0.7 [−1.5, +2.9]; irrelevance −9.6 [−13.8, −5.4].
- **xLAM test:** S2 − S1 exact match −4.5 [−6.2, −2.8]; call items −5.3 [−7.3, −3.3]; no-call items +0.0.
- **dev_single:** S2 95.7%, S2 − S1 −0.3 [−1.0, +0.0].
- **Failure reading** (dev only; notes in `results/failures/20261210-181005_S2_dev_notes.md`):
  - 33 of the 39 dev items that flipped from right (S1) to wrong (S2) fail only on **extra arguments**, usually optional ones such as `limit`, `offset` or `page`. Mean arguments per call went from 1.680 to 1.822 (gold: 1.662).
  - Cause: the args reward counts the share of gold triples matched, and extra arguments are free. Adding an optional argument can only raise the expected reward, but exact match and BFCL count it as wrong. This is a flaw in our reward, found on dev.
  - The training signal was weak too: in about 80% of groups all 8 samples scored the same, entropy stayed near 0.02, and the reward started near 0.94.
  - Of the 30 read: 8 failures have gold values the query can't determine; 3 of the 10 no-call failures look mislabeled (a kept tool does the job).
- **Report:** `make_report.py` now also prints S2 − S1 (the GRPO stage on its own) for BFCL and xLAM. Charts: `results/figures/grpo_rewards.png` (flat curves).
- **Open decision (user):** re-run GRPO with the reward fixed (extra arguments penalized), which is justified by the dev results, or ship S1 and report GRPO as a negative result. Either way the BFCL S2 numbers above were seen first, and that will be disclosed.

### 2026-12-11 — GRPO reward fixed; re-run set up (Kaggle run pending)
- **User decision:** fix the reward and re-run GRPO.
- **Rule fixed before the re-run:** ship the new S2 (S2-q4 in M5) only if its dev balanced accuracy beats S1's 0.895 (`results/train/S1_selection.json`). Otherwise ship S1 and report GRPO as a negative result. Either way, the first run's BFCL numbers were seen before the fix; this is disclosed in the README.
- **The fix** (`src/toolcall/reward.py`, `configs/train/grpo.yaml: reward.extra_arg_penalty: true`):
  - args = gold triples matched / (gold triples + extra arguments). An extra argument is an argument name the gold call doesn't have, counted per call, so duplicate calls count too.
  - Wrong values and missing arguments score exactly as before. A gold call with no arguments now scores args 0 if the output adds any.
  - Nothing else in the GRPO config changed. With the key absent, the trainer uses the first run's rule, so that run stays reproducible from its record.
  - 12 reward tests.
- **Check on real outputs** (dev call items, n = 500, mean reward with the spec weights):
  - Old reward: the first S2 scored *higher* than S1, 0.9628 vs 0.9590, despite 4.5 points lower exact match.
  - New reward: S2 scores 0.9403, S1 0.9517. The new reward ranks them as exact match does.
- **Keeping the two runs apart:**
  - The re-run writes to `ckpt/S2r2` on the Hub; `train_grpo.py --hub-sync` now names the Hub folder after `--output-dir`.
  - `select_checkpoint.py` writes `results/train/<ckpt dir>_selection.json` (S1, S2 = first run, S2r2) with a `ckpt_remote` field.
  - `configs/systems/S2.yaml` has `checkpoints: S2r2`; `export_gguf.py` and `sample_failures.py` follow it. The export refuses to reuse a pulled adapter from a different folder unless `--force`.
  - S2's description now says "(extra arguments penalized)". The first run's records keep the old one.
  - `--skip-if-done` keys on the adapter path, so the re-run's evals aren't skipped.
  - `make_report.py` lists superseded full runs (the first S2) under "Earlier runs".
- **Checks:** 119 tests pass, ruff clean. A 2-step CPU GRPO smoke run on the tiny Qwen3 with the new config worked; the record shows `extra_arg_penalty: true`.
- **Next (user):** Run All `notebooks/kaggle_grpo.ipynb` (Kaggle restarted, GPUs free). The first run took 7,878 s for 300 steps, so 500 steps take ~3.6 h, plus ~1 h of dev selection and evals: about 4.7 h of session time, roughly 9–10 of the ~30 weekly GPU-hours. Then pull, compare against the rule above, and read 30 failures of the new S2.
