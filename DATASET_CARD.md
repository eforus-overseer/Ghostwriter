# Dataset card: Ghostwriter matched set

A matched set for AI-text detection and source-model attribution. Every human-written source text has a counterpart written by each of six small open models under the same prompt, so a detector cannot win by learning topic or source. On top of that come three generalisation splits, a robustness slice, and evaluation-only slices of two public benchmarks.

## Files

| file | rows | what |
|---|---:|---|
| `data/sources/human_sources.jsonl` | 660 | human source texts collected (110 per domain); the first 80 per domain are used |
| `data/generated/gen_a.jsonl`, `gen_b.jsonl` | 2,880 | raw generations with prompt, decoding config, raw output, cleaned text, model id, revision and dtype |
| `data/matched/matched.jsonl` | 3,229 | the matched set after normalisation and filtering, with split labels |
| `data/matched/adversarial.jsonl` | 560 | robustness slice built from the test split |
| `data/external/external_eval.jsonl` | 3,293 | MAGE and RAID slices, evaluation only |

Fields in `matched.jsonl`: `id, source_id, domain, template, label` (`human` or a model name), `is_ai, model, decoding, split, text`.

## Human sources (six domains, 80 texts each)

| domain | dataset | revision | split | license | template |
|---|---|---|---|---|---|
| news | `abisee/cnn_dailymail` (3.0.0) | 96df5e6 | test | Apache-2.0 | continue |
| wiki | `wikimedia/wikipedia` (20231101.en) | b04c8d1 | train | CC BY-SA 3.0 / GFDL | continue or write-from-title |
| abstract | `gfissore/arxiv-abstracts-2021` | e4c5fbd | train | CC0-1.0 | continue or write-from-title |
| review | `fancyzhx/amazon_polarity` | 9d9c45c | test | Apache-2.0 | continue or write-from-title+polarity |
| creative | `euclaise/writingprompts` | 35f0aa3 | test | MIT | continue or write-from-prompt |
| qa | `HuggingFaceH4/stack-exchange-preferences` | c7bda74 | train | CC BY-SA 4.0 | continue or answer-the-question |

Collection (`scripts/prep_sources.py`): streamed with a seeded shuffle buffer (seed 13), HTML stripped, texts with URLs dropped, Stack Exchange answers containing code dropped (accepted answer, else top-voted). Each text is cut at a sentence boundary to 90-190 words (reviews: at least 60). News always uses the continuation template; the other domains alternate between continuation and write-from-header, and the same template is used for every model on a given source. For continuation, the first sentence(s) (at least 15 words) become the prompt and only the remainder is kept as the human text, so neither side contains the prefix.

## Generators

| label | Hugging Face id | revision | params | license |
|---|---|---|---:|---|
| qwen2.5-0.5b | `Qwen/Qwen2.5-0.5B-Instruct` | 7ae5576 | 0.49B | Apache-2.0 |
| llama3.2-1b | `unsloth/Llama-3.2-1B-Instruct` (ungated mirror of Meta's weights) | 5a8abab | 1.24B | Llama 3.2 Community |
| gemma3-1b | `unsloth/gemma-3-1b-it` (ungated mirror of Google's weights) | 5b11413 | 1.00B | Gemma terms |
| smollm2-360m | `HuggingFaceTB/SmolLM2-360M-Instruct` | a10cc15 | 0.36B | Apache-2.0 |
| olmo2-1b | `allenai/OLMo-2-0425-1B-Instruct` | 48d788e | 1.48B | Apache-2.0 |
| tinyllama-1.1b | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | fe8a4ea | 1.10B | Apache-2.0 |

Six labs, six training recipes. TinyLlama shares the Llama architecture but not Meta's data or tuning.

**Prompts** (`scripts/generate.py`, one user turn through each model's own chat template, no system prompt). Continuation: *"Continue the following {news article / encyclopedia article / scientific paper abstract / customer product review / short story / answer on a Q&A forum}. Write about N more words. Output only the continuation, without repeating the given text."* followed by the prefix. Write-from-header prompts ask for an encyclopedia opening for a title, an abstract for a paper title, a positive/negative review for a review title, a story for a WritingPrompts prompt, or a forum answer to a question. N is the word count of the matched human text.

**Decoding.** Three configs rotate over (source, model) so that each model gets each config on a third of the sources and each source sees all three: `greedy_rp1.15` (greedy, repetition penalty 1.15; plain greedy loops on models this small), `sample_t0.7` (temperature 0.7, top-p 0.95), `sample_t1.0` (temperature 1.0, top-p 0.95). `max_new_tokens` = 1.5 x the human word count + 24, capped at 320. Batch 16, left padding, seeded per batch.

**Hardware and dtype.** 8 CPU cores, no GPU. The first 80 Llama and 144 Gemma generations ran in float32; the run was then switched to bfloat16 after an out-of-memory kill, and the rest (2,656 rows) are bfloat16. The `dtype` field records this per row.

**Cleaning** (applied to the output before anything else): strip a leading "Sure, here is...:" style preamble, a leading markdown heading, `**` markers and "Title:/Abstract:" labels; collapse whitespace; cut at a sentence boundary to at most 1.1 x the human length. Outputs under 40 words are dropped: 131 of 2,880 (SmolLM2 98, Qwen2.5 28, OLMo 3, Llama 1, Gemma 1). SmolLM2 often stops early, so its texts are shorter (median 89 words vs. 159 for human); length is therefore a usable cue for that class, and the stylometric baseline gets it.

**Normalisation** (`scripts/common.py`, identical for every text including the benchmark slices): NFKC; curly quotes, dashes and ellipses to ASCII; PTB-style detokenisation (WritingPrompts stores `do n't`, spaced punctuation and doubled backticks); a missing space after a full stop is restored (Amazon reviews). Without this a classifier can separate human from AI by corpus formatting alone. A side effect: on RAID, the whitespace attack is undone by this step.

## Splits

Splits are by **source**, never by row, so a human text and its six machine twins always land together. Domains other than qa are split per domain 50% train / 10% val / 40% test (seed 2026).

| split | what it tests | human | qwen2.5 | llama3.2 | gemma3 | smollm2 | tinyllama | olmo2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| train | | 200 | 191 | 200 | 199 | 163 | 200 | - |
| val | threshold and hyper-parameter choice | 40 | 36 | 40 | 40 | 34 | 40 | - |
| test | in-distribution | 160 | 149 | 160 | 160 | 124 | 160 | - |
| test_model | unseen generator (OLMo 2 never appears in training) | uses test humans | | | | | | 397 |
| test_domain | unseen domain (qa never appears in training) | 80 | 76 | 79 | 80 | 61 | 80 | - |
| test_domain_model | unseen domain and generator together | uses test_domain humans | | | | | | 80 |

Total: 3,229 rows (480 human, 2,749 AI).

## Robustness slice (`adversarial.jsonl`, built from the test split only)

- **adv_para**: 120 AI test texts (24 per seen generator, spread over domains) paraphrased by `ibm-granite/granite-3.3-2b-instruct` (707f574, Apache-2.0, bfloat16, temperature 0.7, top-p 0.95) with *"Paraphrase the following text so it reads naturally. Keep the meaning and roughly the same length. Output only the paraphrased text."*, against the 160 unedited human test texts. Granite is outside the generator pool and outside the scorer pair.
- **adv_edit**: the same 120 AI texts and all 160 human test texts, each with light noise: about 2.5% of words get two adjacent inner letters swapped and about 2.5% are deleted (seeded). Both classes are edited, so "edited" does not mean "AI".

## External benchmark slices (evaluation only)

| slice | source | license | rows (human / AI) |
|---|---|---|---|
| mage_test | `yaful/MAGE` @342663f, `test.csv`, random | Apache-2.0 | 300 / 300 |
| mage_ood_gpt4 | MAGE `test_ood_set_gpt.csv` (GPT-4 text, unseen domains: CNN, DialogSum, IMDb, PubMed) | Apache-2.0 | 300 / 295 |
| mage_ood_gpt4_para | MAGE `test_ood_set_gpt_para.csv`: GPT-4 text paraphrased, vs. original human | Apache-2.0 | 300 / 298 |
| raid_clean | `liamdugan/raid` @865cac7, `train.csv`, no attack: 400 human + 40 per generator for 11 generators | MIT | 400 / 440 |
| raid_attacked | RAID with one of 11 attacks; 30 human + 30 AI per attack | MIT | 330 / 330 |

MAGE labels are 1 = human, 0 = machine (checked against the `src` column). The RAID train file is 11.8 GB, so `scripts/fetch_raid_slice.py` and `fetch_raid_slice_b.py` read 159 evenly spaced 3 MB byte ranges, re-synchronise on row starts and keep only complete rows (223,976 rows); the slice above is a seeded sample of those. All external texts are cut to their first 190 words and normalised like the rest. Texts under 40 words are dropped.

## Known limitations

- **Small generators only.** All six generators are 0.36-1.5B instruct models that run on a CPU. Frontier models are only present through the MAGE GPT-4 and RAID slices.
- **Size.** 80 sources per domain. With 160 human test texts, "TPR at 1% FPR" rests on the top one or two human scores and is noisy; confidence intervals are given for AUROC.
- **English only.**
- **Human text can be contaminated.** Wikipedia (2023 dump) and Stack Exchange could contain some machine-written text; the other sources predate 2022. The generators were very likely trained on parts of these corpora.
- **Length is not fully matched** for SmolLM2 and Qwen2.5 (early stops); see above.
- **Mixed dtype** for the Llama and Gemma generations (float32 then bfloat16).
- **One seed** for the splits and for training.

## Licenses

Code: MIT. Each text keeps the license of its source dataset (table above); generated texts are additionally subject to the generator's license (Llama 3.2 Community License and Gemma terms for those two models). Wikipedia and Stack Exchange derived rows are CC BY-SA.

<!-- V2_CARD_START -->
---

# Ghostwriter v2: Frontier Multi-Lab Dataset Card

## Overview

Ghostwriter v2 extends v1 from small CPU-runnable open models (0.36B–1.5B) to modern 2025–2026 frontier models across five classes (`human`, `openai`, `anthropic`, `google`, `open_models`), built strictly without leaking external benchmarks into training. Raw source corpora are kept untracked/gitignored (`data_v2/`, `v2_frontier/`); `scripts/v2/build_v2_dataset.py` deterministically reproduces every split.

## Splits and Sizes

| File / Track | Split | Rows | Class balance |
|---|---|---:|---|
| `main_v2.jsonl` | `train` | 12,500 | 2,500 per class (`human`, `openai`, `anthropic`, `google`, `open_models`) |
| `main_v2.jsonl` | `val` | 2,000 | 400 per class |
| `main_v2.jsonl` | `id_test` | 2,500 | 500 per class |
| `external_v2.jsonl` | 12 held-out sets | 11,696 | Strictly held out (TextSight 2026, CoAI bench, EditLens Enron/Llama/Edited, MAGE, RAID, v1 ID test) |
| `ntl_attr.jsonl` | `train` / `val` / `test` | 12,000 / 2,000 / 4,000 | AI-only 4-lab frontier attribution (`openai`, `anthropic`, `google`, `open_models`), 16 unseen 2026 models, split by `prompt_group` |

## Source Corpora & Licenses

| Source | Role in v2 | Models used | Domains | License / caveats |
|---|---|---|---|---|
| `ml-resources/editlens_iclr` (mirror of `pangram/editlens_iclr`) | Train / Val / ID test + held-out `test_enron`, `test_llama`, `ai_edited` | `human`, `gpt-4.1-2025-04-14`, `claude-sonnet-4-20250514`, `gemini-2.5-flash`; held-out `Llama-3.3-70B-Instruct-Turbo` | Reddit WritingPrompts, News, FineWeb-Edu, Amazon/Google reviews; held-out Enron emails | Non-commercial research terms on original card; raw text is not redistributed in this repo. |
| `coai/ai-text-detection-training` | Train / Val / ID test | `human`, `openai/gpt-5-nano`, `anthropic/claude-haiku-4.5`, `google/gemini-3-flash-preview`, `gpt-oss-120b` | arXiv abstracts | License not stated on card; raw text not redistributed. |
| `coai/ai-text-detection-benchmark` | **Strictly held-out external eval** (1,190 rows) | `human`, `anthropic/claude-opus-4.5`, `anthropic/claude-sonnet-4.5`, `google/gemini-3-pro-preview`, `openai/gpt-5.2-chat` | arXiv Dec 2017 abstracts | External evaluation only. |
| `WUJUNCHAO/DetectRL-X` (English `Wiki` & `Academic` only) | Train / Val / ID test | `human`, `gpt-4o`, `gemini-2.5-flash`, `deepseek-v3`, `qwen-max` | Wikipedia, Academic (News & SEO/Webtext excluded due to prompt prefix leakage and product-spec spam) | MIT |
| `textsightai/ai-text-detection-benchmark-2026` | **Strictly held-out external eval** (700 rows) | `human` (Wiki pre-2022, PMC non-Anglophone, pre-1940 literature control), `claude-opus-5`, `claude-haiku-4-5`, `gpt-4.1`, `gpt-oss-120b`, `qwen-3.8-27b` | Encyclopedic, academic, literature | CC BY-SA 4.0 |
| `crtproduction/name-that-llm-open-pool` (Kaggle) | AI-only 4-lab attribution track (18,000 clean rows) | 16–18 models (2025–26): GPT-5.5/5.6/6, Claude 4.6/4.8/5/Fable, Gemini 3.1/3.6/3.7/3.8, GLM-5.3, Kimi-K3, Qwen3.8-Max | Short prompt responses | CC BY-SA 4.0; all proxy-flagged (`flag_kb_proxy`, `flag_kb_proxy_after_ruling`, `flag_near_train_prompt`) rows excluded. |
| Ghostwriter v1 (`data/matched`, `data/external`) | Train/Val small-model slice (`open_models`) + held-out MAGE/RAID/v1 ID test | 6 small open models + MAGE/RAID | 6 domains + MAGE/RAID | Same as v1 above. |

## Leakage Controls & Normalization

1. **Identical markdown & artifact stripping (`scripts/v2/common_v2.py:normalize_v2`):** In EditLens, `**bold**` appeared in 54.1% of Claude Sonnet 4 rows, 34.3% of GPT-4.1, and 25.6% of Gemini 2.5 Flash vs. 2.3% of humans (headings `# ` in 5.5–10.4% AI vs. 0% human). CoAI had 96 rows beginning with the truncation artifact `hrase.`. `normalize_v2()` strips markdown headings, bold/italic markers, horizontal rules, bullets, code ticks, and `hrase.` identically on every text (human and AI, train and eval) before truncation to 250 words (dropping texts <25 words).
2. **Source-group splitting:** EditLens uses disjoint `source_id` splits; DetectRL-X groups by human source hash; Kaggle NTL splits strictly by `prompt_group`.
3. **Global hash deduplication:** SHA-256 of normalized lowercase alphanumerics is reserved for all external sets before sampling train/val/test. Verified overlaps: `train_val = 0`, `train_test = 0`, `train_ext = 0`, `val_ext = 0`.
<!-- V2_CARD_END -->
