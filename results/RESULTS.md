# Results

All numbers below were produced by scripts/evaluate.py from the prediction files in results/preds/ and results/lm_scores.jsonl.

## Evaluation sets

| set | n | human | AI |
|---|---:|---:|---:|
| ID test | 913 | 160 | 753 |
| Held-out domain (qa) | 456 | 80 | 376 |
| Held-out model (olmo2-1b) | 557 | 160 | 397 |
| Held-out domain + model | 160 | 80 | 80 |
| Adversarial: paraphrase | 280 | 160 | 120 |
| Adversarial: typo/drop edits | 280 | 160 | 120 |
| MAGE test | 600 | 300 | 300 |
| MAGE OOD GPT-4 | 595 | 300 | 295 |
| MAGE OOD GPT-4 paraphrased | 598 | 300 | 298 |
| RAID clean | 840 | 400 | 440 |
| RAID attacked | 660 | 330 | 330 |

## Binary detection: AUROC

| detector | ID test | Held-out domain (qa) | Held-out model (olmo2-1b) | Held-out domain + model | Adversarial: paraphrase | Adversarial: typo/drop edits | MAGE test | MAGE OOD GPT-4 | MAGE OOD GPT-4 paraphrased | RAID clean | RAID attacked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Log-perplexity (zero-shot) | 0.912 | 0.894 | 0.896 | 0.920 | 0.687 | 0.844 | 0.603 | 0.851 | 0.634 | 0.783 | 0.724 |
| Binoculars (zero-shot) | 0.897 | 0.790 | 0.909 | 0.821 | 0.684 | 0.761 | 0.574 | 0.738 | 0.542 | 0.773 | 0.695 |
| Stylometry + LR | 0.907 | 0.873 | 0.924 | 0.903 | 0.949 | 0.869 | 0.537 | 0.721 | 0.755 | 0.470 | 0.601 |
| TF-IDF + LR | 0.977 | 0.958 | 0.971 | 0.982 | 0.990 | 0.969 | 0.494 | 0.858 | 0.878 | 0.619 | 0.673 |
| LM features + LR | 0.948 | 0.937 | 0.943 | 0.939 | 0.776 | 0.898 | 0.627 | 0.870 | 0.644 | 0.823 | 0.745 |
| DistilRoBERTa fine-tuned | 0.988 | 0.975 | 0.989 | 0.983 | 0.988 | 0.981 | 0.647 | 0.895 | 0.897 | 0.757 | 0.727 |

## Binary detection: TPR at 1% FPR

| detector | ID test | Held-out domain (qa) | Held-out model (olmo2-1b) | Held-out domain + model | Adversarial: paraphrase | Adversarial: typo/drop edits | MAGE test | MAGE OOD GPT-4 | MAGE OOD GPT-4 paraphrased | RAID clean | RAID attacked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Log-perplexity (zero-shot) | 0.343 | 0.061 | 0.254 | 0.037 | 0.025 | 0.100 | 0.157 | 0.322 | 0.007 | 0.282 | 0.130 |
| Binoculars (zero-shot) | 0.502 | 0.279 | 0.506 | 0.287 | 0.058 | 0.158 | 0.147 | 0.102 | 0.007 | 0.445 | 0.027 |
| Stylometry + LR | 0.530 | 0.309 | 0.542 | 0.338 | 0.742 | 0.400 | 0.047 | 0.024 | 0.007 | 0.050 | 0.012 |
| TF-IDF + LR | 0.861 | 0.758 | 0.844 | 0.812 | 0.900 | 0.883 | 0.023 | 0.251 | 0.262 | 0.180 | 0.200 |
| LM features + LR | 0.085 | 0.287 | 0.091 | 0.287 | 0.058 | 0.092 | 0.017 | 0.044 | 0.017 | 0.614 | 0.052 |
| DistilRoBERTa fine-tuned | 0.830 | 0.814 | 0.879 | 0.775 | 0.933 | 0.817 | 0.013 | 0.183 | 0.181 | 0.180 | 0.233 |

## Binary detection: TPR at 5% FPR

| detector | ID test | Held-out domain (qa) | Held-out model (olmo2-1b) | Held-out domain + model | Adversarial: paraphrase | Adversarial: typo/drop edits | MAGE test | MAGE OOD GPT-4 | MAGE OOD GPT-4 paraphrased | RAID clean | RAID attacked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Log-perplexity (zero-shot) | 0.655 | 0.481 | 0.617 | 0.475 | 0.117 | 0.392 | 0.267 | 0.424 | 0.023 | 0.616 | 0.215 |
| Binoculars (zero-shot) | 0.628 | 0.489 | 0.657 | 0.525 | 0.142 | 0.383 | 0.260 | 0.261 | 0.074 | 0.605 | 0.073 |
| Stylometry + LR | 0.635 | 0.588 | 0.630 | 0.625 | 0.800 | 0.567 | 0.087 | 0.132 | 0.111 | 0.132 | 0.042 |
| TF-IDF + LR | 0.891 | 0.848 | 0.882 | 0.900 | 0.950 | 0.917 | 0.080 | 0.539 | 0.544 | 0.323 | 0.300 |
| LM features + LR | 0.785 | 0.713 | 0.751 | 0.662 | 0.292 | 0.492 | 0.197 | 0.434 | 0.040 | 0.702 | 0.167 |
| DistilRoBERTa fine-tuned | 0.932 | 0.928 | 0.947 | 0.938 | 0.950 | 0.883 | 0.077 | 0.390 | 0.399 | 0.420 | 0.388 |

## Binary detection: binary macro-F1 at the validation threshold

| detector | ID test | Held-out domain (qa) | Held-out model (olmo2-1b) | Held-out domain + model | Adversarial: paraphrase | Adversarial: typo/drop edits | MAGE test | MAGE OOD GPT-4 | MAGE OOD GPT-4 paraphrased | RAID clean | RAID attacked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Log-perplexity (zero-shot) | 0.786 | 0.800 | 0.772 | 0.779 | 0.614 | 0.761 | 0.583 | 0.708 | 0.609 | 0.487 | 0.628 |
| Binoculars (zero-shot) | 0.756 | 0.642 | 0.785 | 0.721 | 0.616 | 0.721 | 0.537 | 0.672 | 0.541 | 0.636 | 0.647 |
| Stylometry + LR | 0.765 | 0.728 | 0.838 | 0.831 | 0.850 | 0.774 | 0.516 | 0.659 | 0.706 | 0.472 | 0.599 |
| TF-IDF + LR | 0.872 | 0.755 | 0.905 | 0.906 | 0.938 | 0.920 | 0.466 | 0.770 | 0.797 | 0.579 | 0.613 |
| LM features + LR | 0.837 | 0.836 | 0.820 | 0.813 | 0.686 | 0.803 | 0.584 | 0.739 | 0.610 | 0.625 | 0.686 |
| DistilRoBERTa fine-tuned | 0.906 | 0.802 | 0.936 | 0.893 | 0.945 | 0.902 | 0.519 | 0.821 | 0.790 | 0.680 | 0.596 |

## Binary detection: binary accuracy at the validation threshold

| detector | ID test | Held-out domain (qa) | Held-out model (olmo2-1b) | Held-out domain + model | Adversarial: paraphrase | Adversarial: typo/drop edits | MAGE test | MAGE OOD GPT-4 | MAGE OOD GPT-4 paraphrased | RAID clean | RAID attacked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Log-perplexity (zero-shot) | 0.887 | 0.895 | 0.829 | 0.787 | 0.614 | 0.771 | 0.583 | 0.721 | 0.614 | 0.549 | 0.636 |
| Binoculars (zero-shot) | 0.857 | 0.741 | 0.835 | 0.725 | 0.618 | 0.736 | 0.537 | 0.672 | 0.543 | 0.648 | 0.650 |
| Stylometry + LR | 0.839 | 0.800 | 0.865 | 0.831 | 0.850 | 0.775 | 0.522 | 0.661 | 0.706 | 0.474 | 0.602 |
| TF-IDF + LR | 0.917 | 0.807 | 0.919 | 0.906 | 0.939 | 0.921 | 0.508 | 0.771 | 0.798 | 0.580 | 0.615 |
| LM features + LR | 0.918 | 0.914 | 0.869 | 0.819 | 0.686 | 0.811 | 0.585 | 0.748 | 0.610 | 0.646 | 0.691 |
| DistilRoBERTa fine-tuned | 0.941 | 0.853 | 0.946 | 0.894 | 0.946 | 0.907 | 0.557 | 0.822 | 0.791 | 0.693 | 0.641 |

## Binary detection: false-positive rate on human text at the validation threshold

| detector | ID test | Held-out domain (qa) | Held-out model (olmo2-1b) | Held-out domain + model | Adversarial: paraphrase | Adversarial: typo/drop edits | MAGE test | MAGE OOD GPT-4 | MAGE OOD GPT-4 paraphrased | RAID clean | RAID attacked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Log-perplexity (zero-shot) | 0.431 | 0.412 | 0.431 | 0.412 | 0.450 | 0.144 | 0.413 | 0.497 | 0.497 | 0.787 | 0.512 |
| Binoculars (zero-shot) | 0.388 | 0.388 | 0.388 | 0.388 | 0.394 | 0.156 | 0.450 | 0.373 | 0.380 | 0.505 | 0.439 |
| Stylometry + LR | 0.206 | 0.188 | 0.206 | 0.188 | 0.206 | 0.263 | 0.367 | 0.290 | 0.290 | 0.560 | 0.324 |
| TF-IDF + LR | 0.075 | 0.013 | 0.075 | 0.013 | 0.075 | 0.087 | 0.210 | 0.163 | 0.163 | 0.340 | 0.312 |
| LM features + LR | 0.394 | 0.362 | 0.394 | 0.362 | 0.388 | 0.119 | 0.457 | 0.437 | 0.430 | 0.573 | 0.439 |
| DistilRoBERTa fine-tuned | 0.056 | 0.013 | 0.056 | 0.013 | 0.056 | 0.006 | 0.163 | 0.133 | 0.130 | 0.062 | 0.024 |

## AUROC 95% bootstrap intervals (1,000 resamples)

| detector | set | AUROC | 95% CI |
|---|---|---:|---|
| Log-perplexity (zero-shot) | ID test | 0.912 | 0.884 to 0.935 |
| Log-perplexity (zero-shot) | Held-out domain (qa) | 0.894 | 0.845 to 0.935 |
| Log-perplexity (zero-shot) | Held-out model (olmo2-1b) | 0.896 | 0.864 to 0.922 |
| Log-perplexity (zero-shot) | MAGE OOD GPT-4 | 0.851 | 0.819 to 0.881 |
| Log-perplexity (zero-shot) | RAID clean | 0.783 | 0.750 to 0.816 |
| Binoculars (zero-shot) | ID test | 0.897 | 0.876 to 0.918 |
| Binoculars (zero-shot) | Held-out domain (qa) | 0.790 | 0.743 to 0.834 |
| Binoculars (zero-shot) | Held-out model (olmo2-1b) | 0.909 | 0.887 to 0.932 |
| Binoculars (zero-shot) | MAGE OOD GPT-4 | 0.738 | 0.696 to 0.778 |
| Binoculars (zero-shot) | RAID clean | 0.773 | 0.739 to 0.808 |
| Stylometry + LR | ID test | 0.907 | 0.885 to 0.928 |
| Stylometry + LR | Held-out domain (qa) | 0.873 | 0.838 to 0.905 |
| Stylometry + LR | Held-out model (olmo2-1b) | 0.924 | 0.900 to 0.944 |
| Stylometry + LR | MAGE OOD GPT-4 | 0.721 | 0.676 to 0.760 |
| Stylometry + LR | RAID clean | 0.470 | 0.432 to 0.510 |
| TF-IDF + LR | ID test | 0.977 | 0.969 to 0.985 |
| TF-IDF + LR | Held-out domain (qa) | 0.958 | 0.940 to 0.973 |
| TF-IDF + LR | Held-out model (olmo2-1b) | 0.971 | 0.958 to 0.982 |
| TF-IDF + LR | MAGE OOD GPT-4 | 0.858 | 0.825 to 0.886 |
| TF-IDF + LR | RAID clean | 0.619 | 0.582 to 0.656 |
| LM features + LR | ID test | 0.948 | 0.927 to 0.968 |
| LM features + LR | Held-out domain (qa) | 0.937 | 0.908 to 0.961 |
| LM features + LR | Held-out model (olmo2-1b) | 0.943 | 0.919 to 0.963 |
| LM features + LR | MAGE OOD GPT-4 | 0.870 | 0.841 to 0.897 |
| LM features + LR | RAID clean | 0.823 | 0.789 to 0.853 |
| DistilRoBERTa fine-tuned | ID test | 0.988 | 0.981 to 0.993 |
| DistilRoBERTa fine-tuned | Held-out domain (qa) | 0.975 | 0.964 to 0.986 |
| DistilRoBERTa fine-tuned | Held-out model (olmo2-1b) | 0.989 | 0.982 to 0.995 |
| DistilRoBERTa fine-tuned | MAGE OOD GPT-4 | 0.895 | 0.867 to 0.918 |
| DistilRoBERTa fine-tuned | RAID clean | 0.757 | 0.724 to 0.786 |

## Recall per generator (ID test) and on the unseen generator, at the validation threshold

| detector | qwen2.5-0.5b | llama3.2-1b | gemma3-1b | smollm2-360m | tinyllama-1.1b | olmo2-1b (unseen) |
|---|---:|---:|---:|---:|---:|---:|
| Log-perplexity (zero-shot) | 0.960 | 0.994 | 0.887 | 0.952 | 0.981 | 0.935 |
| Binoculars (zero-shot) | 0.772 | 0.969 | 0.912 | 0.927 | 0.956 | 0.924 |
| Stylometry + LR | 0.946 | 0.838 | 0.975 | 0.839 | 0.650 | 0.894 |
| TF-IDF + LR | 0.966 | 0.975 | 1.000 | 0.855 | 0.769 | 0.917 |
| LM features + LR | 0.980 | 1.000 | 0.969 | 0.976 | 0.994 | 0.975 |
| DistilRoBERTa fine-tuned | 0.973 | 0.975 | 1.000 | 0.927 | 0.825 | 0.947 |

## AUROC per domain (ID test)

| detector | abstract | creative | news | review | wiki |
|---|---:|---:|---:|---:|---:|
| Log-perplexity (zero-shot) | 0.871 | 0.970 | 0.895 | 0.961 | 0.939 |
| Binoculars (zero-shot) | 0.880 | 0.965 | 0.910 | 0.853 | 0.898 |
| Stylometry + LR | 0.844 | 0.913 | 0.896 | 0.946 | 0.940 |
| TF-IDF + LR | 0.983 | 0.989 | 0.954 | 0.991 | 0.971 |
| LM features + LR | 0.933 | 0.970 | 0.971 | 0.958 | 0.940 |
| DistilRoBERTa fine-tuned | 0.985 | 0.986 | 0.973 | 0.997 | 0.996 |

## RAID: AUROC of attacked AI text vs. clean RAID human text (30 attacked AI texts per attack)

| detector | alternative_spelling | article_deletion | homoglyph | insert_paragraphs | number | paraphrase | perplexity_misspelling | synonym | upper_lower | whitespace | zero_width_space |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Log-perplexity (zero-shot) | 0.700 | 0.619 | 0.417 | 0.819 | 0.799 | 0.662 | 0.737 | 0.464 | 0.565 | 0.725 | 0.996 |
| Binoculars (zero-shot) | 0.663 | 0.643 | 0.695 | 0.818 | 0.637 | 0.824 | 0.797 | 0.371 | 0.666 | 0.819 | 1.000 |
| Stylometry + LR | 0.439 | 0.526 | 0.545 | 0.400 | 0.456 | 0.311 | 0.520 | 0.478 | 0.384 | 0.477 | 1.000 |
| TF-IDF + LR | 0.660 | 0.603 | 0.766 | 0.619 | 0.643 | 0.401 | 0.566 | 0.661 | 0.577 | 0.530 | 0.718 |
| LM features + LR | 0.742 | 0.674 | 0.984 | 0.866 | 0.788 | 0.808 | 0.829 | 0.456 | 0.681 | 0.833 | 1.000 |
| DistilRoBERTa fine-tuned | 0.702 | 0.623 | 0.200 | 0.804 | 0.680 | 0.751 | 0.692 | 0.782 | 0.643 | 0.729 | 0.236 |

## RAID clean: AUROC per RAID generator (vs. RAID human)

| detector | chatgpt | cohere | cohere-chat | gpt2 | gpt3 | gpt4 | llama-chat | mistral | mistral-chat | mpt | mpt-chat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Log-perplexity (zero-shot) | 0.971 | 0.871 | 0.958 | 0.702 | 0.923 | 0.767 | 0.962 | 0.578 | 0.950 | 0.285 | 0.652 |
| Binoculars (zero-shot) | 0.874 | 0.915 | 0.877 | 0.749 | 0.985 | 0.771 | 0.897 | 0.588 | 0.850 | 0.366 | 0.635 |
| Stylometry + LR | 0.691 | 0.317 | 0.323 | 0.318 | 0.271 | 0.883 | 0.609 | 0.191 | 0.560 | 0.463 | 0.546 |
| TF-IDF + LR | 0.956 | 0.501 | 0.665 | 0.348 | 0.399 | 0.985 | 0.894 | 0.299 | 0.885 | 0.295 | 0.586 |
| LM features + LR | 0.980 | 0.936 | 0.976 | 0.742 | 0.966 | 0.858 | 0.960 | 0.610 | 0.979 | 0.354 | 0.697 |
| DistilRoBERTa fine-tuned | 0.983 | 0.710 | 0.835 | 0.668 | 0.746 | 0.987 | 0.977 | 0.492 | 0.966 | 0.315 | 0.644 |

## Attribution (human + 5 seen generators, chance = 0.167)

| detector | ID accuracy | ID macro-F1 | held-out domain accuracy | held-out domain macro-F1 |
|---|---:|---:|---:|---:|
| Stylometry + LR | 0.540 | 0.527 | 0.515 | 0.500 |
| TF-IDF + LR | 0.682 | 0.651 | 0.520 | 0.470 |
| LM features + LR | 0.496 | 0.480 | 0.478 | 0.461 |
| DistilRoBERTa fine-tuned | 0.655 | 0.654 | 0.529 | 0.528 |

## Where the unseen generator (olmo2-1b) gets attributed (share of its texts)

| detector | human | qwen2.5-0.5b | llama3.2-1b | gemma3-1b | smollm2-360m | tinyllama-1.1b |
|---|---:|---:|---:|---:|---:|---:|
| Stylometry + LR | 0.11 | 0.22 | 0.25 | 0.18 | 0.10 | 0.14 |
| TF-IDF + LR | 0.13 | 0.31 | 0.28 | 0.07 | 0.09 | 0.13 |
| LM features + LR | 0.06 | 0.13 | 0.20 | 0.47 | 0.06 | 0.08 |
| DistilRoBERTa fine-tuned | 0.01 | 0.32 | 0.49 | 0.07 | 0.04 | 0.08 |

### Confusion matrix, ID test: Stylometry + LR (rows = true, columns = predicted)

| | human | qwen2.5-0.5b | llama3.2-1b | gemma3-1b | smollm2-360m | tinyllama-1.1b |
|---|---:|---:|---:|---:|---:|---:|
| human | 109 | 2 | 6 | 5 | 6 | 32 |
| qwen2.5-0.5b | 6 | 90 | 17 | 16 | 13 | 7 |
| llama3.2-1b | 12 | 30 | 54 | 17 | 14 | 33 |
| gemma3-1b | 4 | 15 | 9 | 125 | 4 | 3 |
| smollm2-360m | 10 | 33 | 9 | 8 | 42 | 22 |
| tinyllama-1.1b | 25 | 13 | 23 | 7 | 19 | 73 |

### Confusion matrix, Held-out domain (qa): Stylometry + LR (rows = true, columns = predicted)

| | human | qwen2.5-0.5b | llama3.2-1b | gemma3-1b | smollm2-360m | tinyllama-1.1b |
|---|---:|---:|---:|---:|---:|---:|
| human | 55 | 2 | 4 | 0 | 3 | 16 |
| qwen2.5-0.5b | 8 | 46 | 2 | 15 | 2 | 3 |
| llama3.2-1b | 16 | 11 | 17 | 14 | 4 | 17 |
| gemma3-1b | 6 | 3 | 12 | 57 | 0 | 2 |
| smollm2-360m | 7 | 15 | 4 | 2 | 24 | 9 |
| tinyllama-1.1b | 14 | 10 | 8 | 4 | 8 | 36 |

### Confusion matrix, ID test: TF-IDF + LR (rows = true, columns = predicted)

| | human | qwen2.5-0.5b | llama3.2-1b | gemma3-1b | smollm2-360m | tinyllama-1.1b |
|---|---:|---:|---:|---:|---:|---:|
| human | 143 | 0 | 1 | 0 | 2 | 14 |
| qwen2.5-0.5b | 5 | 106 | 15 | 2 | 6 | 15 |
| llama3.2-1b | 8 | 25 | 90 | 7 | 9 | 21 |
| gemma3-1b | 0 | 1 | 0 | 159 | 0 | 0 |
| smollm2-360m | 16 | 27 | 18 | 2 | 27 | 34 |
| tinyllama-1.1b | 29 | 15 | 11 | 0 | 7 | 98 |

### Confusion matrix, Held-out domain (qa): TF-IDF + LR (rows = true, columns = predicted)

| | human | qwen2.5-0.5b | llama3.2-1b | gemma3-1b | smollm2-360m | tinyllama-1.1b |
|---|---:|---:|---:|---:|---:|---:|
| human | 78 | 1 | 0 | 0 | 0 | 1 |
| qwen2.5-0.5b | 11 | 62 | 0 | 0 | 2 | 1 |
| llama3.2-1b | 19 | 31 | 18 | 0 | 4 | 7 |
| gemma3-1b | 17 | 6 | 2 | 54 | 1 | 0 |
| smollm2-360m | 18 | 20 | 7 | 1 | 10 | 5 |
| tinyllama-1.1b | 29 | 23 | 7 | 0 | 6 | 15 |

### Confusion matrix, ID test: LM features + LR (rows = true, columns = predicted)

| | human | qwen2.5-0.5b | llama3.2-1b | gemma3-1b | smollm2-360m | tinyllama-1.1b |
|---|---:|---:|---:|---:|---:|---:|
| human | 138 | 5 | 1 | 9 | 6 | 1 |
| qwen2.5-0.5b | 23 | 52 | 20 | 16 | 15 | 23 |
| llama3.2-1b | 3 | 27 | 52 | 26 | 13 | 39 |
| gemma3-1b | 14 | 19 | 19 | 88 | 3 | 17 |
| smollm2-360m | 5 | 27 | 18 | 6 | 39 | 29 |
| tinyllama-1.1b | 14 | 15 | 19 | 10 | 18 | 84 |

### Confusion matrix, Held-out domain (qa): LM features + LR (rows = true, columns = predicted)

| | human | qwen2.5-0.5b | llama3.2-1b | gemma3-1b | smollm2-360m | tinyllama-1.1b |
|---|---:|---:|---:|---:|---:|---:|
| human | 68 | 4 | 0 | 4 | 1 | 3 |
| qwen2.5-0.5b | 9 | 47 | 6 | 4 | 1 | 9 |
| llama3.2-1b | 3 | 22 | 18 | 4 | 10 | 22 |
| gemma3-1b | 6 | 22 | 7 | 41 | 1 | 3 |
| smollm2-360m | 8 | 24 | 6 | 3 | 16 | 4 |
| tinyllama-1.1b | 4 | 21 | 14 | 1 | 12 | 28 |

### Confusion matrix, ID test: DistilRoBERTa fine-tuned (rows = true, columns = predicted)

| | human | qwen2.5-0.5b | llama3.2-1b | gemma3-1b | smollm2-360m | tinyllama-1.1b |
|---|---:|---:|---:|---:|---:|---:|
| human | 107 | 0 | 2 | 0 | 4 | 47 |
| qwen2.5-0.5b | 2 | 105 | 21 | 0 | 15 | 6 |
| llama3.2-1b | 0 | 59 | 79 | 6 | 2 | 14 |
| gemma3-1b | 0 | 3 | 2 | 155 | 0 | 0 |
| smollm2-360m | 2 | 43 | 8 | 0 | 58 | 13 |
| tinyllama-1.1b | 0 | 28 | 15 | 0 | 23 | 94 |

### Confusion matrix, Held-out domain (qa): DistilRoBERTa fine-tuned (rows = true, columns = predicted)

| | human | qwen2.5-0.5b | llama3.2-1b | gemma3-1b | smollm2-360m | tinyllama-1.1b |
|---|---:|---:|---:|---:|---:|---:|
| human | 61 | 1 | 2 | 0 | 0 | 16 |
| qwen2.5-0.5b | 3 | 42 | 19 | 3 | 4 | 5 |
| llama3.2-1b | 2 | 31 | 27 | 1 | 7 | 11 |
| gemma3-1b | 3 | 2 | 14 | 60 | 0 | 1 |
| smollm2-360m | 3 | 32 | 1 | 0 | 17 | 8 |
| tinyllama-1.1b | 4 | 27 | 8 | 0 | 7 | 34 |
