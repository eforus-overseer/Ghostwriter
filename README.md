<p align="center"><img src="assets/hero.png" alt="" width="100%"></p>

# Ghostwriter

**Was this written by a person or a model, and if a model, which one? A matched dataset and CPU baselines for AI-text detection and source attribution.**

Most AI-text benchmarks pair human texts from one corpus with machine texts from another prompt or generator, so part of what a detector learns is the source, the topic or the formatting. Ghostwriter builds a **matched** set instead: 480 human texts from six domains, and for every one of them a text written by each of **six small open models** from six labs, under the same prompt template, at a matched length, with decoding varied. Splits are by source text, so a human text and all of its machine twins always stay together. On top of that come a held-out domain, a held-out generator, a robustness slice and evaluation-only slices of **MAGE** and **RAID**.

A [live demo](https://eforus-overseer.github.io/Ghostwriter/#demo) on the project page runs the TF-IDF + LR detector in the browser on any pasted text. Six detectors are compared on binary detection (human vs AI) and four of them also on six-way attribution (human + five seen generators): zero-shot log-perplexity and Binoculars, stylometry, TF-IDF, a logistic regression on the language-model scores, and a fine-tuned DistilRoBERTa. Everything runs on an 8-core CPU.

## Results

Every number here comes from results/metrics.json (written by scripts/evaluate.py). The full tables, including accuracy, macro-F1, false-positive rates, bootstrap intervals, per-generator recall, per-domain AUROC, per-attack RAID AUROC and all confusion matrices, are in [results/RESULTS.md](results/RESULTS.md).

### Binary detection: AUROC

### Evaluation sets: what each column means

Each column of the results tables is one evaluation set. The first six come from the Ghostwriter matched set; the last five are slices of public benchmarks used only for evaluation. Sizes are texts (human / AI), from results/metrics.json. The same glossary is on the [project page](https://eforus-overseer.github.io/Ghostwriter/#sets).

| evaluation set | group | texts | human / AI | what is in it | seen during training? | what it tests |
|---|---|---:|---:|---|---|---|
| **ID test** | Matched set | 913 | 160 / 753 | Held-out sources from the five training domains (news, Wikipedia, arXiv abstracts, reviews, short stories), with their twins from the five generators seen in training (Qwen2.5, Llama 3.2, Gemma 3, SmolLM2, TinyLlama). | Domains and generators seen; these source texts were not used for training. | Baseline: detection when domain and generator match training. |
| **Held-out domain (qa)** | Held-out split | 456 | 80 / 376 | The Stack Exchange (qa) domain: its 80 human answers and their twins from the five seen generators. | Domain never seen in training; generators seen. | Generalisation to a new domain. |
| **Held-out model (olmo2-1b)** | Held-out split | 557 | 160 / 397 | Texts written by OLMo 2 for the in-distribution test sources, plus the 160 human texts of the ID test. | Generator never seen in training; domains seen. | Generalisation to a new generator. |
| **Held-out domain + model** | Held-out split | 160 | 80 / 80 | OLMo 2 texts for the Stack Exchange sources, plus the 80 Stack Exchange human texts. | Neither the domain nor the generator was seen in training. | Both shifts at once. |
| **Adversarial: paraphrase** | Robustness slice | 280 | 160 / 120 | 120 AI texts from the ID test (24 per seen generator) paraphrased by Granite 3.3 2B Instruct, a model outside the generator pool, against the 160 unedited human ID-test texts. | The paraphraser was never seen. | Robustness to paraphrase by an outside model. |
| **Adversarial: typo/drop edits** | Robustness slice | 280 | 160 / 120 | The same 120 AI texts and all 160 human ID-test texts, each lightly noised: about 2.5% of words get two adjacent letters swapped and about 2.5% are deleted. Both classes are edited. | Edit type not used in training. | Robustness to typos and dropped words. |
| **MAGE test** | Public benchmark | 600 | 300 / 300 | Sample of the MAGE benchmark test split: human and machine texts across 10 domains and 27 generators, written as continuations, topical or specified generations. | Evaluation only; never used for training or thresholds. | Transfer to a public multi-generator benchmark. |
| **MAGE OOD GPT-4** | Public benchmark | 595 | 300 / 295 | MAGE out-of-distribution GPT-4 set: GPT-4 texts on CNN, DialogSum, IMDb and PubMed, against human texts from the same sources. | Evaluation only; GPT-4 is not among the generators. | Transfer to a frontier model on other domains. |
| **MAGE OOD GPT-4 paraphrased** | Public benchmark | 598 | 300 / 298 | The same MAGE GPT-4 set after the GPT-4 texts were paraphrased, against the original human texts. | Evaluation only. | Transfer to paraphrased frontier-model text. |
| **RAID clean** | Public benchmark | 840 | 400 / 440 | Sample of RAID without attacks: 400 human texts (all abstracts) and 40 texts from each of 11 RAID generators. | Evaluation only. | Transfer to RAID's generators without attacks. |
| **RAID attacked** | Public benchmark | 660 | 330 / 330 | RAID texts under one of 11 attacks (paraphrase, synonym swap, homoglyphs, misspellings, whitespace and others), 30 human and 30 AI per attack. Attacks hit both classes. | Evaluation only. | Transfer under adversarial edits. |

### Binary detection: AUROC

![AUROC by evaluation set](assets/charts/auroc_by_set.png)

| detector | ID test | Held-out domain (qa) | Held-out model (olmo2-1b) | Held-out domain + model | Adversarial: paraphrase | Adversarial: typo/drop edits | MAGE test | MAGE OOD GPT-4 | MAGE OOD GPT-4 paraphrased | RAID clean | RAID attacked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Log-perplexity (zero-shot) | 0.912 | 0.894 | 0.896 | 0.920 | 0.687 | 0.844 | 0.603 | 0.851 | 0.634 | 0.783 | 0.724 |
| Binoculars (zero-shot) | 0.897 | 0.790 | 0.909 | 0.821 | 0.684 | 0.761 | 0.574 | 0.738 | 0.542 | 0.773 | 0.695 |
| Stylometry + LR | 0.907 | 0.873 | 0.924 | 0.903 | 0.949 | 0.869 | 0.537 | 0.721 | 0.755 | 0.470 | 0.601 |
| TF-IDF + LR | 0.977 | 0.958 | 0.971 | 0.982 | 0.990 | 0.969 | 0.494 | 0.858 | 0.878 | 0.619 | 0.673 |
| LM features + LR | 0.948 | 0.937 | 0.943 | 0.939 | 0.776 | 0.898 | 0.627 | 0.870 | 0.644 | 0.823 | 0.745 |
| DistilRoBERTa fine-tuned | 0.988 | 0.975 | 0.989 | 0.983 | 0.988 | 0.981 | 0.647 | 0.895 | 0.897 | 0.757 | 0.727 |

### Binary detection: TPR at 1% FPR

![TPR at 1% FPR](assets/charts/tpr_low_fpr.png)

| detector | ID test | Held-out domain (qa) | Held-out model (olmo2-1b) | Held-out domain + model | Adversarial: paraphrase | Adversarial: typo/drop edits | MAGE test | MAGE OOD GPT-4 | MAGE OOD GPT-4 paraphrased | RAID clean | RAID attacked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Log-perplexity (zero-shot) | 0.343 | 0.061 | 0.254 | 0.037 | 0.025 | 0.100 | 0.157 | 0.322 | 0.007 | 0.282 | 0.130 |
| Binoculars (zero-shot) | 0.502 | 0.279 | 0.506 | 0.287 | 0.058 | 0.158 | 0.147 | 0.102 | 0.007 | 0.445 | 0.027 |
| Stylometry + LR | 0.530 | 0.309 | 0.542 | 0.338 | 0.742 | 0.400 | 0.047 | 0.024 | 0.007 | 0.050 | 0.012 |
| TF-IDF + LR | 0.861 | 0.758 | 0.844 | 0.812 | 0.900 | 0.883 | 0.023 | 0.251 | 0.262 | 0.180 | 0.200 |
| LM features + LR | 0.085 | 0.287 | 0.091 | 0.287 | 0.058 | 0.092 | 0.017 | 0.044 | 0.017 | 0.614 | 0.052 |
| DistilRoBERTa fine-tuned | 0.830 | 0.814 | 0.879 | 0.775 | 0.933 | 0.817 | 0.013 | 0.183 | 0.181 | 0.180 | 0.233 |

### Binary macro-F1 at the validation threshold

| detector | ID test | Held-out domain (qa) | Held-out model (olmo2-1b) | Held-out domain + model | Adversarial: paraphrase | Adversarial: typo/drop edits | MAGE test | MAGE OOD GPT-4 | MAGE OOD GPT-4 paraphrased | RAID clean | RAID attacked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Log-perplexity (zero-shot) | 0.786 | 0.800 | 0.772 | 0.779 | 0.614 | 0.761 | 0.583 | 0.708 | 0.609 | 0.487 | 0.628 |
| Binoculars (zero-shot) | 0.756 | 0.642 | 0.785 | 0.721 | 0.616 | 0.721 | 0.537 | 0.672 | 0.541 | 0.636 | 0.647 |
| Stylometry + LR | 0.765 | 0.728 | 0.838 | 0.831 | 0.850 | 0.774 | 0.516 | 0.659 | 0.706 | 0.472 | 0.599 |
| TF-IDF + LR | 0.872 | 0.755 | 0.905 | 0.906 | 0.938 | 0.920 | 0.466 | 0.770 | 0.797 | 0.579 | 0.613 |
| LM features + LR | 0.837 | 0.836 | 0.820 | 0.813 | 0.686 | 0.803 | 0.584 | 0.739 | 0.610 | 0.625 | 0.686 |
| DistilRoBERTa fine-tuned | 0.906 | 0.802 | 0.936 | 0.893 | 0.945 | 0.902 | 0.519 | 0.821 | 0.790 | 0.680 | 0.596 |

### Attribution: human + 5 seen generators (chance accuracy 0.167)

| detector | ID accuracy | ID macro-F1 | held-out domain accuracy | held-out domain macro-F1 |
|---|---:|---:|---:|---:|
| Stylometry + LR | 0.540 | 0.527 | 0.515 | 0.500 |
| TF-IDF + LR | 0.682 | 0.651 | 0.520 | 0.470 |
| LM features + LR | 0.496 | 0.480 | 0.478 | 0.461 |
| DistilRoBERTa fine-tuned | 0.655 | 0.654 | 0.529 | 0.528 |

![Confusion matrix, in-distribution test](assets/charts/confusion_id.png)

![Confusion matrix, held-out domain](assets/charts/confusion_domain.png)

![Where the unseen generator is attributed](assets/charts/heldout_assign.png)

![Binoculars score distribution](assets/charts/binoculars_dist.png)

![Dataset composition](assets/charts/composition.png)


## Dataset

Full documentation: [DATASET_CARD.md](DATASET_CARD.md).

| part | rows | role |
|---|---:|---|
| `data/matched/matched.jsonl` | 3,229 | 480 human + 2,749 AI (six generators) |
| `data/matched/adversarial.jsonl` | 560 | paraphrased AI text; typo/word-drop edits on both classes |
| `data/external/external_eval.jsonl` | 3,293 | MAGE (3 slices) and RAID (clean + attacked), evaluation only |

**Human sources.** News (`abisee/cnn_dailymail`), Wikipedia (`wikimedia/wikipedia`), arXiv abstracts (`gfissore/arxiv-abstracts-2021`), Amazon reviews (`fancyzhx/amazon_polarity`), short stories (`euclaise/writingprompts`), Stack Exchange answers (`HuggingFaceH4/stack-exchange-preferences`); 80 texts per domain, 90-190 words.

**Generators.** `Qwen/Qwen2.5-0.5B-Instruct`, `unsloth/Llama-3.2-1B-Instruct`, `unsloth/gemma-3-1b-it`, `HuggingFaceTB/SmolLM2-360M-Instruct`, `allenai/OLMo-2-0425-1B-Instruct`, `TinyLlama/TinyLlama-1.1B-Chat-v1.0`. Half of the prompts continue a human prefix, half write from a title, prompt or question. Decoding rotates between greedy (repetition penalty 1.15), sampling at temperature 0.7 and at 1.0.

**Splits** (by source): train 1,153, val 230, in-distribution test 913; held-out domain (Stack Exchange, 456 rows); held-out generator (OLMo 2, 397 rows, never in training); held-out domain + generator (80 rows). One identical normalisation (unicode, quotes, detokenisation, spacing) is applied to every text, human or AI, so corpus formatting cannot give the label away.

## Method

| detector | type | trained on |
|---|---|---|
| Log-perplexity (zero-shot) | `tiiuae/Falcon3-1B-Base` mean token log-perplexity | nothing |
| Binoculars (zero-shot) | Hans et al. 2024 score, observer `Falcon3-1B-Base`, performer `Falcon3-1B-Instruct` | nothing |
| Stylometry + LR | 18 features (length, sentence length, vocabulary richness, punctuation rates...) | train |
| TF-IDF + LR | char 2-5 + word 1-2 TF-IDF | train |
| LM features + LR | the six zero-shot LM scores | train |
| DistilRoBERTa fine-tuned | `distilbert/distilroberta-base`, 6-way head, P(AI) = 1 - P(human), 4 epochs, best epoch on val | train |

The Falcon3 pair is outside the generator pool. Regularisation C is chosen on the validation split; every decision threshold is the one that maximises validation macro-F1. AUROC and TPR at fixed FPR do not depend on that threshold.


## What the numbers say

- **Inside the matched set the trained detectors are strong.** On the in-distribution test, DistilRoBERTa reaches AUROC 0.988 (95% CI 0.981-0.993) and TF-IDF + LR 0.977 (0.969-0.985); the zero-shot scores reach 0.912 (log-perplexity) and 0.897 (Binoculars).
- **Holding out a domain or a generator barely hurts them here.** On the unseen Stack Exchange domain DistilRoBERTa gets 0.975 and TF-IDF 0.958; on the unseen OLMo 2 generator, 0.989 and 0.971. Small open models leave similar traces, so an unseen small model is still caught.
- **The public benchmarks are a different story.** On MAGE test, AUROC drops to 0.494-0.647 for every detector, at or near chance. On RAID clean it is 0.470-0.823, best for LM features + LR (0.823), then log-perplexity (0.783). Detectors trained on six small generators and six domains learn those generators' style, not "machine-ness" in general. Per RAID generator, MPT is below chance for every detector (0.285-0.463), i.e. its text looks more human than human text to them.
- **At a 1% false-positive rate the picture is harsher.** In-distribution, TF-IDF catches 0.861 of AI texts and DistilRoBERTa 0.830; on MAGE test every detector is at or below 0.157, and on RAID attacked at or below 0.233.
- **Paraphrase by an outside model (Granite 3.3 2B) breaks the zero-shot scores** (log-perplexity 0.912 -> 0.687, Binoculars 0.897 -> 0.684) but not the trained classifiers (TF-IDF 0.990, DistilRoBERTa 0.988). Light typos hurt the zero-shot and stylometric scores more than TF-IDF or DistilRoBERTa. On MAGE's GPT-4 paraphrased slice the zero-shot scores fall to 0.634 and 0.542.
- **Attribution is much harder than detection.** The best six-way accuracy is 0.682 (TF-IDF; macro-F1 0.651) and 0.655 (DistilRoBERTa; macro-F1 0.654) on the in-distribution test, against 0.167 chance; on the held-out domain all attributors fall to 0.478-0.529. Gemma is the most recognisable (0.97 of its texts correct for DistilRoBERTa); Llama, SmolLM2 and Qwen are often confused with each other. DistilRoBERTa also calls 29% of human texts TinyLlama.
- **An unseen generator has no class, so attributors assign it to a known one.** DistilRoBERTa puts 49% of OLMo 2 texts on Llama 3.2 and 32% on Qwen2.5; LM features + LR puts 47% on Gemma. Only 1-13% are called human, so OLMo 2 is recognised as AI but misattributed.

## Reproduce

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
export PYTHONPATH=scripts

python scripts/prep_sources.py          # human sources from Hugging Face
python scripts/generate.py              # six generators (CPU; several hours)
python scripts/build_dataset.py         # normalise, filter, assign splits
python scripts/make_adversarial.py      # paraphrase + edit slice
python scripts/fetch_raid_slice.py && python scripts/fetch_raid_slice_b.py   # RAID byte-range sample
python scripts/build_external.py        # MAGE + RAID evaluation slices (MAGE files in raw/mage/)
python scripts/score_lm.py results/lm_scores.jsonl data/matched/matched.jsonl data/matched/adversarial.jsonl data/external/external_eval.jsonl
python scripts/classic.py               # tfidf_lr, stylo_lr, lmfeat_lr
python scripts/finetune.py              # DistilRoBERTa
python scripts/evaluate.py              # results/metrics.json, results/RESULTS.md
python charts/make_charts.py
python scripts/build_site.py            # docs/index.html
python scripts/export_demo_model.py     # docs/assets/demo_model.json for the in-browser live demo
```

Versions used: CPU torch 2.16.0, transformers 5.27.1, scikit-learn 1.10.0, datasets 5.2.0.

## Limitations

- Generators are small (0.36-1.5B) instruct models; frontier models appear only in the MAGE and RAID slices.
- 160 human texts in the test split, so TPR at 1% FPR rests on one or two human scores and is noisy.
- English only, one split seed, one training seed.
- SmolLM2 and Qwen2.5 often stop early, so their texts are shorter than the human ones.
- Wikipedia and Stack Exchange may contain some machine-written text.

## Credits

Hero image: ["Woodstock typewriter, 1940s, daylight"](https://commons.wikimedia.org/wiki/File:Woodstock_typewriter,_1940s,_daylight.jpg) by Cbaile19, CC0, pixelized. Chart style from [visual-vocabulary-skill](https://github.com/eforus-overseer/visual-vocabulary-skill). Binoculars: Hans et al., *Spotting LLMs With Binoculars* (ICML 2024). Code MIT; data keeps its source licenses (see the dataset card).
