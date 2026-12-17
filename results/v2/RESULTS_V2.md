# Ghostwriter v2 Evaluation Results

## Binary Human vs. AI Detection (AUROC / TPR@1%FPR)

| Evaluation Set | n | Stylometry + LR (v2) | TF-IDF + LR (v2) | DistilRoBERTa fine-tuned (v2) |
|---|---:|---:|---:|---:|
| v2 ID test | 2500 | 0.938 (0.42) | 0.991 (0.85) | 0.991 (0.88) |
| TextSight 2026 (honest) | 394 | 0.910 (0.05) | 0.965 (0.68) | 0.960 (0.50) |
| TextSight 2026 (lit control) | 362 | 0.973 (0.68) | 0.988 (0.88) | 0.996 (0.91) |
| CoAI frontier benchmark | 1190 | 0.863 (0.25) | 0.975 (0.70) | 0.975 (0.46) |
| EditLens Enron (held-out domain) | 2000 | 0.894 (0.32) | 0.969 (0.54) | 0.982 (0.64) |
| EditLens Llama-3.3-70B (unseen model) | 2000 | 0.899 (0.16) | 0.996 (0.93) | 0.997 (0.97) |
| EditLens AI-edited | 1600 | 0.780 (0.14) | 0.831 (0.30) | 0.876 (0.31) |
| MAGE test | 600 | 0.557 (0.06) | 0.479 (0.00) | 0.508 (0.01) |
| MAGE OOD GPT-4 | 595 | 0.706 (0.08) | 0.850 (0.14) | 0.868 (0.16) |
| MAGE OOD GPT-4 paraphrased | 598 | 0.736 (0.06) | 0.856 (0.14) | 0.837 (0.06) |
| RAID clean | 840 | 0.428 (0.06) | 0.654 (0.13) | 0.692 (0.16) |
| RAID attacked | 660 | 0.577 (0.02) | 0.632 (0.08) | 0.617 (0.12) |
| v1 ID test (small open models) | 913 | 0.861 (0.36) | 0.961 (0.74) | 0.979 (0.79) |

## TextSight 2026 Per-Model AUROC (vs Wiki+PMC humans)

| Frontier Model | v1 TF-IDF | v1 DistilRoBERTa | Stylometry + LR (v2) | TF-IDF + LR (v2) | DistilRoBERTa fine-tuned (v2) |
|---|---:|---:|---:|---:|---:|
| claude-haiku-4-5 | 0.939 | 0.966 | 0.952 | 0.999 | 0.992 |
| claude-opus-5 | 0.442 | 0.511 | 0.865 | 0.907 | 0.889 |
| gpt-4.1 | 0.855 | 0.972 | 0.844 | 0.980 | 0.986 |
| gpt-oss-120b | 0.899 | 0.929 | 0.937 | 0.998 | 0.994 |
| qwen-3.8-27b | 0.736 | 0.753 | 0.972 | 0.930 | 0.929 |

## CoAI Frontier Benchmark Per-Model AUROC & Lab Attribution

| Unseen Frontier Model | Stylometry + LR (v2) | TF-IDF + LR (v2) | DistilRoBERTa fine-tuned (v2) |
|---|---:|---:|---:|
| anthropic/claude-opus-4.5 | AUC 0.811 / Lab 0.37 | AUC 0.959 / Lab 0.26 | AUC 0.956 / Lab 0.15 |
| anthropic/claude-sonnet-4.5 | AUC 0.921 / Lab 0.65 | AUC 0.994 / Lab 0.71 | AUC 0.986 / Lab 0.42 |
| google/gemini-3-pro-preview | AUC 0.896 / Lab 0.31 | AUC 0.983 / Lab 0.51 | AUC 0.991 / Lab 0.27 |
| openai/gpt-5.2-chat | AUC 0.821 / Lab 0.18 | AUC 0.965 / Lab 0.45 | AUC 0.964 / Lab 0.07 |

## 5-Way Multi-Lab Attribution (Accuracy / Macro-F1)

- **v2 ID test:** Stylometry + LR (v2): 0.545 / 0.534 | TF-IDF + LR (v2): 0.841 / 0.840 | DistilRoBERTa fine-tuned (v2): 0.752 / 0.750
- **CoAI frontier benchmark:** Stylometry + LR (v2): 0.403 / 0.398 | TF-IDF + LR (v2): 0.662 / 0.613 | DistilRoBERTa fine-tuned (v2): 0.378 / 0.385
- **EditLens Enron (held-out domain):** Stylometry + LR (v2): 0.665 / 0.363 | TF-IDF + LR (v2): 0.689 / 0.488 | DistilRoBERTa fine-tuned (v2): 0.679 / 0.433

## Kaggle Name That LLM 2026 (4-Lab AI-Only Attribution, n=4,000)

- **Stylometry + LR (v2) (zero-shot):** Acc 0.269, Macro-F1 0.234
- **TF-IDF + LR (v2) (zero-shot):** Acc 0.373, Macro-F1 0.341
- **DistilRoBERTa fine-tuned (v2) (zero-shot):** Acc 0.375, Macro-F1 0.338
- **Stylometry + LR (NTL in-domain):** Acc 0.520, Macro-F1 0.508
- **TF-IDF + LR (NTL in-domain):** Acc 0.715, Macro-F1 0.711
