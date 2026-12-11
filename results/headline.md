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
