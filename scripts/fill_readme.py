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

R = ["## Results", "",
     "Every number here comes from results/metrics.json (written by scripts/evaluate.py). The full tables, including accuracy, macro-F1, false-positive rates, bootstrap intervals, per-generator recall, per-domain AUROC, per-attack RAID AUROC and all confusion matrices, are in [results/RESULTS.md](results/RESULTS.md).", "",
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
