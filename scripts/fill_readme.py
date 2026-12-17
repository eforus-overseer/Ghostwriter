"""Fill README.template.md with the numbers in results/metrics.json -> README.md."""
import json
M = json.load(open("results/metrics.json"))
B = M["binary"]; SETS = list(M["sets"])
f3 = lambda x: f"{x:.3f}"

def table(metric):
    L = ["| detector | " + " | ".join(SETS) + " |", "|---|" + "---:|" * len(SETS)]
    for d in B:
        L.append(f"| {d} | " + " | ".join(f3(B[d][s][metric]) for s in SETS) + " |")
    return "\n".join(L)


# Evaluation-set definitions. Keep in sync with SET_INFO in scripts/build_site.py.
SET_DEFS = [
    ("ID test", "Matched set", "Held-out sources from the five training domains (news, Wikipedia, arXiv abstracts, reviews, short stories), with their twins from the five generators seen in training (Qwen2.5, Llama 3.2, Gemma 3, SmolLM2, TinyLlama).", "Domains and generators seen; these source texts were not used for training.", "Baseline: detection when domain and generator match training."),
    ("Held-out domain (qa)", "Held-out split", "The Stack Exchange (qa) domain: its 80 human answers and their twins from the five seen generators.", "Domain never seen in training; generators seen.", "Generalisation to a new domain."),
    ("Held-out model (olmo2-1b)", "Held-out split", "Texts written by OLMo 2 for the in-distribution test sources, plus the 160 human texts of the ID test.", "Generator never seen in training; domains seen.", "Generalisation to a new generator."),
    ("Held-out domain + model", "Held-out split", "OLMo 2 texts for the Stack Exchange sources, plus the 80 Stack Exchange human texts.", "Neither the domain nor the generator was seen in training.", "Both shifts at once."),
    ("Adversarial: paraphrase", "Robustness slice", "120 AI texts from the ID test (24 per seen generator) paraphrased by Granite 3.3 2B Instruct, a model outside the generator pool, against the 160 unedited human ID-test texts.", "The paraphraser was never seen.", "Robustness to paraphrase by an outside model."),
    ("Adversarial: typo/drop edits", "Robustness slice", "The same 120 AI texts and all 160 human ID-test texts, each lightly noised: about 2.5% of words get two adjacent letters swapped and about 2.5% are deleted. Both classes are edited.", "Edit type not used in training.", "Robustness to typos and dropped words."),
    ("MAGE test", "Public benchmark", "Sample of the MAGE benchmark test split: human and machine texts across 10 domains and 27 generators, written as continuations, topical or specified generations.", "Evaluation only; never used for training or thresholds.", "Transfer to a public multi-generator benchmark."),
    ("MAGE OOD GPT-4", "Public benchmark", "MAGE out-of-distribution GPT-4 set: GPT-4 texts on CNN, DialogSum, IMDb and PubMed, against human texts from the same sources.", "Evaluation only; GPT-4 is not among the generators.", "Transfer to a frontier model on other domains."),
    ("MAGE OOD GPT-4 paraphrased", "Public benchmark", "The same MAGE GPT-4 set after the GPT-4 texts were paraphrased, against the original human texts.", "Evaluation only.", "Transfer to paraphrased frontier-model text."),
    ("RAID clean", "Public benchmark", "Sample of RAID without attacks: 400 human texts (all abstracts) and 40 texts from each of 11 RAID generators.", "Evaluation only.", "Transfer to RAID's generators without attacks."),
    ("RAID attacked", "Public benchmark", "RAID texts under one of 11 attacks (paraphrase, synonym swap, homoglyphs, misspellings, whitespace and others), 30 human and 30 AI per attack. Attacks hit both classes.", "Evaluation only.", "Transfer under adversarial edits."),
]

def glossary():
    L = ["### Evaluation sets: what each column means", "",
         "Each column of the results tables is one evaluation set. The first six come from the Ghostwriter matched set; the last five are slices of public benchmarks used only for evaluation. Sizes are texts (human / AI), from results/metrics.json. The same glossary is on the [project page](https://eforus-overseer.github.io/Ghostwriter/#sets).", "",
         "| evaluation set | group | texts | human / AI | what is in it | seen during training? | what it tests |",
         "|---|---|---:|---:|---|---|---|"]
    for name, group, what, seen, tests in SET_DEFS:
        c = M["sets"][name]
        L.append(f"| **{name}** | {group} | {c['n']:,} | {c['n_human']:,} / {c['n_ai']:,} | {what} | {seen} | {tests} |")
    return "\n".join(L)

R = ["## Results", "",
     "Every number here comes from results/metrics.json (written by scripts/evaluate.py). The full tables, including accuracy, macro-F1, false-positive rates, bootstrap intervals, per-generator recall, per-domain AUROC, per-attack RAID AUROC and all confusion matrices, are in [results/RESULTS.md](results/RESULTS.md).", "",
     "### Binary detection: AUROC", "",
     glossary(), "",
     "### Binary detection: AUROC", "",
     "![AUROC by evaluation set](assets/charts/auroc_by_set.png)", "",
     table("auroc"), "",
     "### Binary detection: TPR at 1% FPR", "",
     "![TPR at 1% FPR](assets/charts/tpr_low_fpr.png)", "",
     table("tpr_at_1fpr"), "",
     "### Binary macro-F1 at the validation threshold", "",
     table("macro_f1"), "",
     "### Attribution: human + 5 seen generators (chance accuracy 0.167)", "",
     "| detector | ID accuracy | ID macro-F1 | held-out domain accuracy | held-out domain macro-F1 |", "|---|---:|---:|---:|---:|"]
for d, A in M["attribution"].items():
    R.append(f"| {d} | {f3(A['ID test']['accuracy'])} | {f3(A['ID test']['macro_f1'])} | {f3(A['Held-out domain (qa)']['accuracy'])} | {f3(A['Held-out domain (qa)']['macro_f1'])} |")
best = max(M["attribution"], key=lambda d: M["attribution"][d]["ID test"]["macro_f1"])
R += ["", f"![Confusion matrix, in-distribution test](assets/charts/confusion_id.png)", "",
      "![Confusion matrix, held-out domain](assets/charts/confusion_domain.png)", "",
      "![Where the unseen generator is attributed](assets/charts/heldout_assign.png)", "",
      "![Binoculars score distribution](assets/charts/binoculars_dist.png)", "",
      "![Dataset composition](assets/charts/composition.png)", ""]
t = open("README.template.md").read().replace("<!--RESULTS-->", "\n".join(R))
open("README.md", "w").write(t)
print("README written; best attributor:", best)
