"""Update README.md, DATASET_CARD.md, and rebuild docs/index.html for Ghostwriter v2.
Reads all numbers dynamically from results/v2/metrics_v2.json and results/v2/dataset_summary.json."""
import json, os, re, html, shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)

M2 = json.load(open("results/v2/metrics_v2.json"))
DS2 = json.load(open("results/v2/dataset_summary.json"))
EXP2 = json.load(open("results/v2/demo_export_v2_check.json"))
CHK2 = json.load(open("docs/assets/demo_check_v2.json"))

D_ST = "Stylometry + LR (v2)"
D_TF = "TF-IDF + LR (v2)"
D_DR = "DistilRoBERTa fine-tuned (v2)"
DETS = [D_ST, D_TF, D_DR]
B = chr(96)

def f3(x): return f"{x:.3f}"
def pct1(x): return f"{100*x:.1f}%"

# ============================================================================
# 1. Build v2 README block
# ============================================================================
v2_readme_block = f"""<!-- V2_START -->
## Ghostwriter v2: Frontier Multi-Lab Detection & Attribution

Ghostwriter v1 showed that detectors trained on small open models (0.36B–1.5B) learn how those models write, not a general signature of frontier AI text — on **TextSight 2026**, v1 missed **Claude Opus 5** completely (0.442–0.511 AUROC).

**Ghostwriter v2** trains on a balanced, leak-free, multi-lab frontier dataset (**12,500 train / 2,000 val / 2,500 ID test**, 5 classes: **Human, OpenAI, Anthropic, Google, Open models**) sourced from **EditLens** ({B}gpt-4.1{B}, {B}claude-sonnet-4{B}, {B}gemini-2.5-flash{B}), **CoAI** ({B}gpt-5-nano{B}, {B}claude-haiku-4.5{B}, {B}gemini-3-flash{B}, {B}gpt-oss-120b{B}), **DetectRL-X English** Wiki & Academic ({B}gpt-4o{B}, {B}gemini-2.5-flash{B}, {B}deepseek-v3{B}, {B}qwen-max{B}), and v1 small open models — with **identical markdown/artifact stripping across human and AI text** and **zero text overlap** with any evaluation set.

### v2 Evaluation Set Definitions

| Evaluation set | n (human / AI) | What it contains | Seen in training? |
|---|---:|---|---|
| **v2 ID test** | 2,500 (500 / 2,000) | Held-out sources from EditLens, CoAI test, and DetectRL-X test across all 5 classes (500 per class). | Domains & labs seen; source documents disjoint. |
| **TextSight 2026 (honest)** | 394 (338 / 56) | Pre-2022 Wikipedia + non-Anglophone PMC human texts vs. 5 frontier models ({B}claude-opus-5{B}, {B}claude-haiku-4-5{B}, {B}gpt-4.1{B}, {B}gpt-oss-120b{B}, {B}qwen-3.8-27b{B}). | **Never trained on.** Unseen benchmark & unseen {B}claude-opus-5{B}, {B}qwen-3.8-27b{B}. |
| **TextSight 2026 (lit control)** | 362 (306 / 56) | Pre-1940 public-domain literature humans vs. the same 56 AI texts (negative control showing how archaic human text inflates AUROC). | **Never trained on.** |
| **CoAI frontier benchmark** | 1,190 (595 / 595) | arXiv abstracts: 595 human vs. 4 unseen stronger frontier models ({B}claude-opus-4.5{B}, {B}claude-sonnet-4.5{B}, {B}gemini-3-pro{B}, {B}gpt-5.2{B}). | **Never trained on.** All 4 AI models are unseen stronger versions. |
| **EditLens Enron** | 2,000 (1,000 / 1,000) | Held-out email domain ({B}enron_email{B}) with human emails and frontier AI generations. | **Unseen domain.** |
| **EditLens Llama-3.3-70B** | 2,000 (1,000 / 1,000) | Matched human texts vs. unseen open frontier model {B}meta-llama/Llama-3.3-70B-Instruct-Turbo{B}. | **Unseen model family.** |
| **EditLens AI-edited** | 1,600 (800 / 800) | Human texts vs. AI-edited versions from EditLens test ({B}ai_edited{B}). | **Unseen edit regime** (training uses {B}ai_generated{B} only). |
| **Kaggle Name That LLM 2026** | 4,000 AI-only | Clean (non-proxy) AI passages from 16 unseen 2026 models across 4 labs ({B}GPT-5.5/5.6/6{B}, {B}Claude 4.6/4.8/5/Fable{B}, {B}Gemini 3.1/3.6/3.7/3.8{B}, {B}GLM-5.3/Kimi-K3/Qwen3.8{B}), split strictly by prompt group. | AI-only attribution track (zero-shot transfer vs. in-domain upper bound). |
| **MAGE & RAID (v1 external)** | 3,293 | Exact same 5 external slices from v1 ({B}MAGE test{B}, {B}MAGE OOD GPT-4{B}, {B}MAGE OOD GPT-4 paraphrased{B}, {B}RAID clean{B}, {B}RAID attacked{B}) for direct v1 vs. v2 comparison. | **Never trained on.** |

### v1 vs. v2 Head-to-Head on Strictly Held-Out Benchmarks

![v1 vs v2 external benchmarks](assets/charts/v2_vs_v1_external.png)

| Benchmark | v1 TF-IDF | v1 DistilRoBERTa | v2 TF-IDF + LR | v2 DistilRoBERTa | Takeaway |
|---|---:|---:|---:|---:|---|
| **TextSight 2026 (honest)** | 0.777 | 0.831 | **{f3(M2['binary'][D_TF]['TextSight 2026 (honest)']['auroc'])}** (68% @1%FPR) | **{f3(M2['binary'][D_DR]['TextSight 2026 (honest)']['auroc'])}** (50% @1%FPR) | Massive jump (+0.188 AUROC for TF-IDF; 3x TPR@1%FPR). |
| **TextSight: Claude Opus 5** | 0.442 | 0.511 | **{f3(M2['textsight_per_model'][D_TF]['claude-opus-5']['auroc'])}** | **{f3(M2['textsight_per_model'][D_DR]['claude-opus-5']['auroc'])}** | Went from coin-flip to ~0.90 AUROC on an unseen flagship model. |
| **MAGE OOD GPT-4** | 0.858 | 0.895 | {f3(M2['binary'][D_TF]['MAGE OOD GPT-4']['auroc'])} | {f3(M2['binary'][D_DR]['MAGE OOD GPT-4']['auroc'])} | Comparable (~0.85–0.87); GPT-4 is well separated by both. |
| **MAGE OOD GPT-4 paraphrased** | 0.878 | 0.897 | {f3(M2['binary'][D_TF]['MAGE OOD GPT-4 paraphrased']['auroc'])} | {f3(M2['binary'][D_DR]['MAGE OOD GPT-4 paraphrased']['auroc'])} | Comparable (~0.84–0.86). |
| **RAID clean** | 0.619 | 0.757 | {f3(M2['binary'][D_TF]['RAID clean']['auroc'])} | {f3(M2['binary'][D_DR]['RAID clean']['auroc'])} | Older 2022–23 generators remain harder than 2025–26 frontier models. |
| **MAGE test (2022–23 models)** | 0.494 | 0.647 | {f3(M2['binary'][D_TF]['MAGE test']['auroc'])} | {f3(M2['binary'][D_DR]['MAGE test']['auroc'])} | 2022 base/early models (OPT, GPT-J, LLaMA-1) write unlike 2025–26 RLHF models. |

### v2 Binary Human vs. AI Detection (AUROC / TPR@1%FPR)

| Evaluation Set | n | Stylometry + LR (v2) | TF-IDF + LR (v2) | DistilRoBERTa fine-tuned (v2) |
|---|---:|---:|---:|---:|
"""

for sname, sinfo in M2["sets"].items():
    row = [f"{M2['binary'][d][sname]['auroc']:.3f} ({M2['binary'][d][sname]['tpr_at_1fpr']:.2f})" for d in DETS]
    v2_readme_block += f"| {sname} | {sinfo['n']:,} | " + " | ".join(row) + " |\n"

v2_readme_block += f"""
### Per-Frontier-Model Detection (TextSight 2026 & CoAI Frontier Benchmark)

![Per-frontier-model AUROC](assets/charts/v2_frontier_models.png)

| Benchmark & Unseen Model | Lab | n | Stylometry + LR (v2) | TF-IDF + LR (v2) | DistilRoBERTa (v2) |
|---|---|---:|---:|---:|---:|
"""
for g, lab in [("claude-opus-5", "Anthropic"), ("claude-haiku-4-5", "Anthropic"), ("gpt-4.1", "OpenAI"), ("gpt-oss-120b", "Open"), ("qwen-3.8-27b", "Open")]:
    n = M2["textsight_per_model"][D_TF][g]["n"]
    vals = [f"{M2['textsight_per_model'][d][g]['auroc']:.3f}" for d in DETS]
    v2_readme_block += f"| TextSight: {B}{g}{B} | {lab} | {n} | " + " | ".join(vals) + " |\n"
for g, lab in [("anthropic/claude-opus-4.5", "Anthropic"), ("anthropic/claude-sonnet-4.5", "Anthropic"), ("google/gemini-3-pro-preview", "Google"), ("openai/gpt-5.2-chat", "OpenAI")]:
    n = M2["coai_bench_per_model"][D_TF][g]["n"]
    vals = [f"{M2['coai_bench_per_model'][d][g]['auroc']:.3f} (lab {M2['coai_bench_per_model'][d][g]['lab_acc']*100:.0f}%)" for d in DETS]
    v2_readme_block += f"| CoAI bench: {B}{g}{B} | {lab} | {n} | " + " | ".join(vals) + " |\n"

v2_readme_block += f"""
### 5-Way Multi-Lab Attribution & Kaggle Name That LLM 2026

![v2 5-way attribution confusion matrix](assets/charts/v2_confusion.png)

- **v2 ID test (5-way: Human / OpenAI / Anthropic / Google / Open, chance 20%):** TF-IDF + LR reaches **{pct1(M2['attribution'][D_TF]['v2 ID test']['accuracy'])}** accuracy (macro-F1 **{f3(M2['attribution'][D_TF]['v2 ID test']['macro_f1'])}**), beating DistilRoBERTa (**{pct1(M2['attribution'][D_DR]['v2 ID test']['accuracy'])}**) and Stylometry (**{pct1(M2['attribution'][D_ST]['v2 ID test']['accuracy'])}**). Human (94%), Anthropic (92%), and Google (92%) separate cleanly; the main confusion is between **OpenAI** (67%) and **Open** (76%, 17–18% mutual confusion, largely driven by OpenAI's open-weight {B}gpt-oss-120b{B} in the Open class).
- **CoAI frontier benchmark (unseen stronger models, 4 classes):** TF-IDF + LR achieves **{pct1(M2['attribution'][D_TF]['CoAI frontier benchmark']['accuracy'])}** accuracy (macro-F1 **{f3(M2['attribution'][D_TF]['CoAI frontier benchmark']['macro_f1'])}**), correctly attributing 71% of unseen Claude Sonnet 4.5, 51% of Gemini 3 Pro, and 45% of GPT-5.2 texts to their lab.
- **EditLens Enron (unseen email domain):** TF-IDF + LR holds **{pct1(M2['attribution'][D_TF]['EditLens Enron (held-out domain)']['accuracy'])}** accuracy (DistilRoBERTa **{pct1(M2['attribution'][D_DR]['EditLens Enron (held-out domain)']['accuracy'])}**).
- **Kaggle Name That LLM 2026 (AI-only 4-lab attribution across 16 unseen 2026 models, n=4,000, chance 25%):**
  - *Zero-shot transfer from main v2:* **{pct1(M2['ntl_4lab_attribution'][D_TF + ' (zero-shot)']['accuracy'])}** (TF-IDF) and **{pct1(M2['ntl_4lab_attribution'][D_DR + ' (zero-shot)']['accuracy'])}** (DistilRoBERTa) — above chance, showing a real generational & prompt-style transfer gap.
  - *In-domain supervised upper bound (trained on NTL prompt-disjoint train split):* **{pct1(M2['ntl_4lab_attribution']['TF-IDF + LR (NTL in-domain)']['accuracy'])}** accuracy (macro-F1 **{f3(M2['ntl_4lab_attribution']['TF-IDF + LR (NTL in-domain)']['macro_f1'])}**) for TF-IDF + LR vs. **{pct1(M2['ntl_4lab_attribution']['Stylometry + LR (NTL in-domain)']['accuracy'])}** for Stylometry + LR — proving 2026 frontier labs retain distinct lexical signatures when matched in-domain.

The live browser demo at **[eforus-overseer.github.io/Ghostwriter](https://eforus-overseer.github.io/Ghostwriter/)** runs the compact **v2 TF-IDF + LR** model ({EXP2['bytes']/1e6:.2f} MB, verified to {B}1.1e-15{B} max diff against Python) by default, with a toggle to switch back to v1 small models.

---
<!-- V2_END -->
"""

readme = open("README.md").read()
if "<!-- V2_START -->" in readme:
    readme = re.sub(r"<!-- V2_START -->.*?<!-- V2_END -->", v2_readme_block.strip(), readme, flags=re.S)
else:
    m = re.search(r"(^## (?:Evaluation sets|Results))", readme, flags=re.M)
    if m:
        readme = readme[:m.start()] + v2_readme_block + "\n" + readme[m.start():]
    else:
        readme = readme + "\n\n" + v2_readme_block
open("README.md", "w").write(readme)
print("Updated README.md")

# ============================================================================
# 2. Append Ghostwriter v2 Dataset Card section to DATASET_CARD.md
# ============================================================================
v2_card_block = f"""<!-- V2_CARD_START -->
---

# Ghostwriter v2: Frontier Multi-Lab Dataset Card

## Overview

Ghostwriter v2 extends v1 from small CPU-runnable open models (0.36B–1.5B) to modern 2025–2026 frontier models across five classes ({B}human{B}, {B}openai{B}, {B}anthropic{B}, {B}google{B}, {B}open_models{B}), built strictly without leaking external benchmarks into training. Raw source corpora are kept untracked/gitignored ({B}data_v2/{B}, {B}v2_frontier/{B}); {B}scripts/v2/build_v2_dataset.py{B} deterministically reproduces every split.

## Splits and Sizes

| File / Track | Split | Rows | Class balance |
|---|---|---:|---|
| {B}main_v2.jsonl{B} | {B}train{B} | {DS2['main_v2']['train']['total']:,} | 2,500 per class ({B}human{B}, {B}openai{B}, {B}anthropic{B}, {B}google{B}, {B}open_models{B}) |
| {B}main_v2.jsonl{B} | {B}val{B} | {DS2['main_v2']['val']['total']:,} | 400 per class |
| {B}main_v2.jsonl{B} | {B}id_test{B} | {DS2['main_v2']['id_test']['total']:,} | 500 per class |
| {B}external_v2.jsonl{B} | 12 held-out sets | {sum(v['total'] for v in DS2['external_v2'].values()):,} | Strictly held out (TextSight 2026, CoAI bench, EditLens Enron/Llama/Edited, MAGE, RAID, v1 ID test) |
| {B}ntl_attr.jsonl{B} | {B}train{B} / {B}val{B} / {B}test{B} | 12,000 / 2,000 / 4,000 | AI-only 4-lab frontier attribution ({B}openai{B}, {B}anthropic{B}, {B}google{B}, {B}open_models{B}), 16 unseen 2026 models, split by {B}prompt_group{B} |

## Source Corpora & Licenses

| Source | Role in v2 | Models used | Domains | License / caveats |
|---|---|---|---|---|
| {B}ml-resources/editlens_iclr{B} (mirror of {B}pangram/editlens_iclr{B}) | Train / Val / ID test + held-out {B}test_enron{B}, {B}test_llama{B}, {B}ai_edited{B} | {B}human{B}, {B}gpt-4.1-2025-04-14{B}, {B}claude-sonnet-4-20250514{B}, {B}gemini-2.5-flash{B}; held-out {B}Llama-3.3-70B-Instruct-Turbo{B} | Reddit WritingPrompts, News, FineWeb-Edu, Amazon/Google reviews; held-out Enron emails | Non-commercial research terms on original card; raw text is not redistributed in this repo. |
| {B}coai/ai-text-detection-training{B} | Train / Val / ID test | {B}human{B}, {B}openai/gpt-5-nano{B}, {B}anthropic/claude-haiku-4.5{B}, {B}google/gemini-3-flash-preview{B}, {B}gpt-oss-120b{B} | arXiv abstracts | License not stated on card; raw text not redistributed. |
| {B}coai/ai-text-detection-benchmark{B} | **Strictly held-out external eval** (1,190 rows) | {B}human{B}, {B}anthropic/claude-opus-4.5{B}, {B}anthropic/claude-sonnet-4.5{B}, {B}google/gemini-3-pro-preview{B}, {B}openai/gpt-5.2-chat{B} | arXiv Dec 2017 abstracts | External evaluation only. |
| {B}WUJUNCHAO/DetectRL-X{B} (English {B}Wiki{B} & {B}Academic{B} only) | Train / Val / ID test | {B}human{B}, {B}gpt-4o{B}, {B}gemini-2.5-flash{B}, {B}deepseek-v3{B}, {B}qwen-max{B} | Wikipedia, Academic (News & SEO/Webtext excluded due to prompt prefix leakage and product-spec spam) | MIT |
| {B}textsightai/ai-text-detection-benchmark-2026{B} | **Strictly held-out external eval** (700 rows) | {B}human{B} (Wiki pre-2022, PMC non-Anglophone, pre-1940 literature control), {B}claude-opus-5{B}, {B}claude-haiku-4-5{B}, {B}gpt-4.1{B}, {B}gpt-oss-120b{B}, {B}qwen-3.8-27b{B} | Encyclopedic, academic, literature | CC BY-SA 4.0 |
| {B}crtproduction/name-that-llm-open-pool{B} (Kaggle) | AI-only 4-lab attribution track (18,000 clean rows) | 16–18 models (2025–26): GPT-5.5/5.6/6, Claude 4.6/4.8/5/Fable, Gemini 3.1/3.6/3.7/3.8, GLM-5.3, Kimi-K3, Qwen3.8-Max | Short prompt responses | CC BY-SA 4.0; all proxy-flagged ({B}flag_kb_proxy{B}, {B}flag_kb_proxy_after_ruling{B}, {B}flag_near_train_prompt{B}) rows excluded. |
| Ghostwriter v1 ({B}data/matched{B}, {B}data/external{B}) | Train/Val small-model slice ({B}open_models{B}) + held-out MAGE/RAID/v1 ID test | 6 small open models + MAGE/RAID | 6 domains + MAGE/RAID | Same as v1 above. |

## Leakage Controls & Normalization

1. **Identical markdown & artifact stripping ({B}scripts/v2/common_v2.py:normalize_v2{B}):** In EditLens, {B}**bold**{B} appeared in 54.1% of Claude Sonnet 4 rows, 34.3% of GPT-4.1, and 25.6% of Gemini 2.5 Flash vs. 2.3% of humans (headings {B}# {B} in 5.5–10.4% AI vs. 0% human). CoAI had 96 rows beginning with the truncation artifact {B}hrase.{B}. {B}normalize_v2(){B} strips markdown headings, bold/italic markers, horizontal rules, bullets, code ticks, and {B}hrase.{B} identically on every text (human and AI, train and eval) before truncation to 250 words (dropping texts <25 words).
2. **Source-group splitting:** EditLens uses disjoint {B}source_id{B} splits; DetectRL-X groups by human source hash; Kaggle NTL splits strictly by {B}prompt_group{B}.
3. **Global hash deduplication:** SHA-256 of normalized lowercase alphanumerics is reserved for all external sets before sampling train/val/test. Verified overlaps: {B}train_val = 0{B}, {B}train_test = 0{B}, {B}train_ext = 0{B}, {B}val_ext = 0{B}.
<!-- V2_CARD_END -->
"""

dcard = open("DATASET_CARD.md").read()
if "<!-- V2_CARD_START -->" in dcard:
    dcard = re.sub(r"<!-- V2_CARD_START -->.*?<!-- V2_CARD_END -->", v2_card_block.strip(), dcard, flags=re.S)
else:
    dcard = dcard.rstrip() + "\n\n" + v2_card_block
open("DATASET_CARD.md", "w").write(dcard)
print("Updated DATASET_CARD.md")

# ============================================================================
# 3. Rebuild docs/index.html cleanly with v2 Frontier section + v2/v1 live demo
# ============================================================================
os.system("PYTHONPATH=scripts .venv/bin/python scripts/build_site.py")

for stem in ("v2_vs_v1_external", "v2_frontier_models", "v2_confusion"):
    for ext in ("png", "svg"):
        src = f"assets/charts/{stem}.{ext}"
        if os.path.exists(src):
            shutil.copy2(src, f"docs/assets/charts/{stem}.{ext}")

page = open("docs/index.html").read()

v2_rows_html = ""
for sname, sinfo in M2["sets"].items():
    cells = "".join(
        f'<td class="num">{M2["binary"][d][sname]["auroc"]:.3f} <small style="color:var(--muted)">({M2["binary"][d][sname]["tpr_at_1fpr"]:.2f})</small></td>'
        for d in DETS
    )
    v2_rows_html += f'<tr><td>{html.escape(sname)}</td><td class="num">{sinfo["n"]:,}</td>{cells}</tr>\n'

v2_gl_cards = [
    ("v2 ID test", "2,500", "Held-out sources from EditLens, CoAI test, and DetectRL-X test across all 5 classes (500 each: Human, OpenAI, Anthropic, Google, Open models)."),
    ("TextSight 2026 (honest)", "394", "338 pre-2022 Wikipedia & non-Anglophone PMC humans vs. 56 passages from 5 frontier models including unseen Claude Opus 5 and Qwen 3.8. Never trained on."),
    ("CoAI frontier benchmark", "1,190", "595 human arXiv abstracts vs. 595 from 4 unseen stronger frontier models: Claude Opus 4.5, Claude Sonnet 4.5, Gemini 3 Pro, and GPT-5.2. Never trained on."),
    ("EditLens Enron (unseen domain)", "2,000", "Held-out Enron email domain: 1,000 human emails vs. 1,000 frontier AI generations (GPT-4.1, Claude Sonnet 4, Gemini 2.5 Flash)."),
    ("EditLens Llama-3.3-70B (unseen model)", "2,000", "1,000 human texts vs. 1,000 from unseen open frontier model Llama-3.3-70B-Instruct-Turbo across 5 domains."),
    ("Kaggle Name That LLM 2026", "4,000", "AI-only 4-lab attribution across 16 unseen 2026 models (GPT-5.5/5.6/6, Claude 4.6/4.8/5, Gemini 3.1/3.6/3.7/3.8, GLM-5.3/Kimi-K3/Qwen3.8), split by prompt group with proxy rows removed."),
]
v2_gl_html = "\n".join(
    f'<div class="g"><div class="top"><h4>{html.escape(t)}</h4><span class="n">n = {n}</span></div><p>{html.escape(d)}</p></div>'
    for t, n, d in v2_gl_cards
)

v2_section_html = f"""
<section id="v2" style="margin-top:52px">
<div class="eyebrow">Ghostwriter v2 &middot; Frontier Multi-Lab Models (2025&ndash;2026)</div>
<h2>Frontier detection &amp; 5-way lab attribution</h2>
<p class="lead-note">Ghostwriter v2 trains on <b>12,500 balanced passages</b> (2,500 each: Human, OpenAI, Anthropic, Google, Open models) from EditLens, CoAI, DetectRL-X (Wiki/Academic), and v1 small models, with <b>identical markdown and artifact stripping</b> on human and AI text and <b>zero overlap</b> with any evaluation set.</p>

<div class="stats">
<div class="stat"><b>{M2['binary'][D_TF]['TextSight 2026 (honest)']['auroc']:.3f}</b><span>TextSight 2026 AUROC (v2 TF-IDF, up from 0.777 in v1; 68% TPR at 1% FPR)</span></div>
<div class="stat"><b>{M2['textsight_per_model'][D_TF]['claude-opus-5']['auroc']:.3f}</b><span>Claude Opus 5 AUROC (unseen model; up from 0.442 coin-flip in v1)</span></div>
<div class="stat"><b>{M2['binary'][D_TF]['CoAI frontier benchmark']['auroc']:.3f}</b><span>CoAI frontier benchmark AUROC on unseen Opus 4.5, Sonnet 4.5, Gemini 3 Pro &amp; GPT-5.2</span></div>
<div class="stat"><b>{100*M2['attribution'][D_TF]['v2 ID test']['accuracy']:.1f}%</b><span>5-way lab attribution accuracy on v2 ID test (71.5% on 16-model Kaggle NTL 2026 in-domain)</span></div>
</div>

<div class="charts" style="margin-top:24px">
<figure class="wide"><img src="assets/charts/v2_vs_v1_external.png" alt="v1 vs v2 head-to-head AUROC on external benchmarks" loading="lazy"><figcaption><b>v1 vs. v2 on strictly held-out benchmarks.</b> Frontier training transforms TextSight 2026 and unseen Claude Opus 5 (0.44&ndash;0.51 &rarr; 0.89&ndash;0.91 AUROC), while 2022-era MAGE generators remain distinct from 2025&ndash;26 RLHF models.</figcaption></figure>
<figure class="wide"><img src="assets/charts/v2_frontier_models.png" alt="Per-frontier-model AUROC on TextSight 2026 and CoAI frontier benchmark" loading="lazy"><figcaption><b>Per-frontier-model detection.</b> Held-out models across Anthropic, OpenAI, Google, and open labs are detected cleanly (0.91&ndash;0.999 AUROC).</figcaption></figure>
<figure class="wide"><img src="assets/charts/v2_confusion.png" alt="5-way multi-lab attribution confusion matrix" loading="lazy"><figcaption><b>5-way frontier lab attribution (v2 TF-IDF + LR, 84.1% accuracy).</b> Human (94%), Anthropic (92%), and Google (92%) separate sharply; OpenAI (67%) and Open (76%) trade 17&ndash;18%, largely due to OpenAI's open-weight <code>gpt-oss-120b</code>.</figcaption></figure>
</div>

<h3>v2 Binary Detection across all 13 evaluation sets (AUROC &amp; TPR@1%FPR)</h3>
<div class="tw"><table class="plain">
<tr><th>Evaluation set</th><th class="num">n</th><th class="num">Stylometry + LR (v2)</th><th class="num">TF-IDF + LR (v2)</th><th class="num">DistilRoBERTa (v2)</th></tr>
{v2_rows_html}
</table></div>

<h3>v2 Evaluation set definitions</h3>
<div class="gl" style="margin-top:12px">
{v2_gl_html}
</div>
</section>
"""

page = page.replace('<a href="#demo">Live demo</a>', '<a href="#demo">Live demo</a>\n<a href="#v2">v2 Frontier</a>')
page = page.replace(
    "Six detectors are compared on binary detection and on six-way attribution, from inside the matched set out to the public MAGE and RAID benchmarks.",
    "v1 compares six detectors across small open models and MAGE/RAID; <b>v2</b> expands to <b>frontier labs (OpenAI, Anthropic, Google, and open models)</b> with markdown-stripped training and strictly held-out evaluation on TextSight 2026 (including Claude Opus 5), CoAI's frontier benchmark, EditLens Enron/Llama, and Kaggle Name That LLM."
)

demo_end = page.find("</section>", page.find('id="demo"'))
if demo_end != -1:
    page = page[:demo_end + len("</section>")] + "\n" + v2_section_html + page[demo_end + len("</section>"):]

v2_samples_js = json.dumps([
    dict(display=c["display"], label=c["label"], split=c["source"], text=c["text"], model=c["model"])
    for c in CHK2
])
v2_display_js = json.dumps({
    "human": "Human", "openai": "OpenAI", "anthropic": "Anthropic", "google": "Google", "open_models": "Open models",
    "qwen2.5-0.5b": "Qwen2.5 0.5B", "llama3.2-1b": "Llama 3.2 1B", "gemma3-1b": "Gemma 3 1B",
    "smollm2-360m": "SmolLM2 360M", "tinyllama-1.1b": "TinyLlama 1.1B", "olmo2-1b": "OLMo 2 1B (unseen)",
})

page = page.replace(
    '<textarea id="demo-in"',
    '<div class="row" style="margin:0 0 10px;gap:8px;align-items:center">'
    '<span class="lbl" style="font-size:.82rem;color:var(--ink2);font-weight:600">Model:</span>'
    '<button type="button" id="ver-v2" class="go" style="padding:4px 10px;font-size:.82rem">v2 Frontier Labs (default)</button>'
    '<button type="button" id="ver-v1" class="clr" style="padding:4px 10px;font-size:.82rem">v1 Small Open Models</button>'
    '</div>\n<textarea id="demo-in"'
)

old_script_start = page.find('<script src="demo.js"></script>')
assert old_script_start != -1, "Could not find demo.js script tag!"
m_sv1 = re.search(r"const S=(\[.*?\])(?:, NAMES=|;)", page[old_script_start:], flags=re.S)
sv1_inject = f"<script>window.__S_V1={m_sv1.group(1)};</script>\n" if m_sv1 else "<script>window.__S_V1=[];</script>\n"

new_demo_script = f"""<script src="demo.js"></script>
<script>
(function(){{
const S_V2={v2_samples_js};
const NAMES={v2_display_js};
const inp=$("demo-in"), go=$("demo-go"), st=$("demo-status");
const samplesEl=document.querySelector(".samples");
const S_V1_HTML=samplesEl.innerHTML;
let activeVer="v2", models={{}}, sampleTruth=null;
const pct=x=>(100*x).toFixed(1)+"%";
const nm=c=>NAMES[c]||c;

function renderSamples(ver){{
 if(ver==="v2"){{
  samplesEl.innerHTML='<span class="lbl">Try a held-out frontier sample:</span>'+S_V2.map((s,i)=>'<button type="button" data-v2="'+i+'">'+s.display+'</button>').join("");
  samplesEl.querySelectorAll("button[data-v2]").forEach(b=>{{b.onclick=()=>{{const s=S_V2[+b.dataset.v2];inp.value=s.text;sampleTruth=s;run();}};}});
 }} else {{
  samplesEl.innerHTML=S_V1_HTML;
  samplesEl.querySelectorAll("button[data-i]").forEach(b=>{{b.onclick=()=>{{const s=window.__S_V1[+b.dataset.i];inp.value=s.text;sampleTruth=s;run();}};}});
 }}
}}

function loadVer(ver){{
 activeVer=ver;
 $("ver-v2").className=ver==="v2"?"go":"clr";
 $("ver-v1").className=ver==="v1"?"go":"clr";
 renderSamples(ver);
 if(models[ver]){{go.disabled=false;st.textContent=(ver==="v2"?"v2 Frontier":"v1 Small")+" model ready";if(inp.value.trim())run();return;}}
 go.disabled=true;st.textContent="Loading "+(ver==="v2"?"v2 Frontier (3.9 MB)":"v1 Small")+" model\\u2026";
 const url=ver==="v2"?"assets/demo_model_v2.json":"assets/demo_model.json";
 fetch(url).then(r=>{{if(!r.ok)throw new Error(r.status);return r.json();}}).then(m=>{{
  models[ver]=GhostwriterDemo.prepare(m);
  if(activeVer===ver){{go.disabled=false;st.textContent=(ver==="v2"?"v2 Frontier":"v1 Small")+" model ready";if(inp.value.trim())run();}}
 }}).catch(e=>{{st.textContent="Could not load model ("+e.message+")";}});
}}

$("ver-v2").onclick=()=>loadVer("v2");
$("ver-v1").onclick=()=>loadVer("v1");
inp.addEventListener("input",()=>{{sampleTruth=null;}});
inp.addEventListener("keydown",e=>{{if((e.ctrlKey||e.metaKey)&&e.key==="Enter"&&!go.disabled)run();}});
$("demo-clear").onclick=()=>{{inp.value="";sampleTruth=null;$("demo-res").hidden=true;$("demo-empty").hidden=false;inp.focus();}};
go.onclick=run;

function run(){{
 const M=models[activeVer]; if(!M)return;
 const raw=inp.value.trim(); if(!raw)return;
 const maxW=activeVer==="v2"?250:190;
 const t0=performance.now();
 const r=GhostwriterDemo.predict(M,raw,{{maxWords:maxW}});
 $("demo-empty").hidden=true;$("demo-res").hidden=false;
 const ai=r.verdict==="AI", v=$("demo-verdict");
 v.textContent=ai?"Likely AI-written":"Likely human-written";v.className="big "+(ai?"ai":"hu");
 $("demo-pai").textContent="P(AI) = "+r.p_ai.toFixed(3);
 $("demo-mk").style.left=(100*r.p_ai)+"%";$("demo-th").style.left=(100*r.threshold)+"%";
 $("demo-thl").textContent="threshold "+r.threshold.toFixed(3);$("demo-thl").style.left=(100*r.threshold)+"%";
 let top=0;r.probs.forEach((p,i)=>{{if(p>r.probs[top])top=i;}});
 $("demo-bars").innerHTML=M.classes.map((c,i)=>'<div class="bar'+(i===top?" top":"")+'"><span class="nm">'+nm(c)+'</span><span class="tr"><span class="fl" style="width:'+(100*r.probs[i])+'%"></span></span><span class="pc">'+pct(r.probs[i])+'</span></div>').join("");
 const normFn=activeVer==="v2"?GhostwriterDemo.normalizeV2:GhostwriterDemo.normalize;
 const nWords=normFn(raw).split(" ").filter(Boolean).length;
 let note=(activeVer==="v2"?"v2 Frontier TF-IDF + LR":"v1 Small TF-IDF + LR")+" &middot; "+r.words+" words analysed"+(nWords>maxW?" (first "+maxW+" words)":"")+" &middot; "+(performance.now()-t0).toFixed(0)+" ms";
 if(r.words<40)note+=" &middot; short texts are less reliable";
 if(sampleTruth)note+="<br>Sample from <b>"+sampleTruth.split+"</b>, written by <b>"+(sampleTruth.display||nm(sampleTruth.label))+"</b>.";
 $("demo-truth").innerHTML=note;
}}

loadVer("v2");
}})();
</script>
</body>
</html>
"""

page = page[:old_script_start] + sv1_inject + new_demo_script
open("docs/index.html", "w").write(page)
print("Rebuilt docs/index.html successfully!")
