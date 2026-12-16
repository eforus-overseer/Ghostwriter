"""Score every detector on every evaluation set. Writes results/metrics.json and results/RESULTS.md."""
import json, os, collections
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, f1_score, accuracy_score, confusion_matrix
from common import CLASSES, SEEN_MODELS, HELDOUT_MODEL

def load(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
matched = load("data/matched/matched.jsonl"); adv = load("data/matched/adversarial.jsonl"); ext = load("data/external/external_eval.jsonl")
for r in ext: r["is_ai"] = int(r["label"] == "ai")
lm = {} if os.environ.get("NO_LM") else {r["id"]: r for r in load("results/lm_scores.jsonl")}

hum_test = [r for r in matched if r["split"] == "test" and r["label"] == "human"]
hum_dom = [r for r in matched if r["split"] == "test_domain" and r["label"] == "human"]
HO = f"Held-out model ({HELDOUT_MODEL})"
SETS = collections.OrderedDict([
  ("ID test", [r for r in matched if r["split"] == "test"]),
  ("Held-out domain (qa)", [r for r in matched if r["split"] == "test_domain"]),
  (HO, [r for r in matched if r["split"] == "test_model"] + hum_test),
  ("Held-out domain + model", [r for r in matched if r["split"] == "test_domain_model"] + hum_dom),
  ("Adversarial: paraphrase", [r for r in adv if r["split"] == "adv_para"]),
  ("Adversarial: typo/drop edits", [r for r in adv if r["split"] == "adv_edit"]),
  ("MAGE test", [r for r in ext if r["split"] == "mage_test"]),
  ("MAGE OOD GPT-4", [r for r in ext if r["split"] == "mage_ood_gpt4"]),
  ("MAGE OOD GPT-4 paraphrased", [r for r in ext if r["split"] == "mage_ood_gpt4_para"]),
  ("RAID clean", [r for r in ext if r["split"] == "raid_clean"]),
  ("RAID attacked", [r for r in ext if r["split"] == "raid_attacked"]),
])
SETS = collections.OrderedDict((k, v) for k, v in SETS.items() if v)
val = [r for r in matched if r["split"] == "val"]

def method_scores():
    M = collections.OrderedDict()
    if lm:
        M["Log-perplexity (zero-shot)"] = ({k: -v["logppl_obs"] for k, v in lm.items()}, None)
        M["Binoculars (zero-shot)"] = ({k: -v["binoculars"] for k, v in lm.items()}, None)
    for name, label in [("stylo_lr", "Stylometry + LR"), ("tfidf_lr", "TF-IDF + LR"), ("lmfeat_lr", "LM features + LR"), ("distilroberta_ft", "DistilRoBERTa fine-tuned")]:
        P = load(f"results/preds/{name}.jsonl")
        if not P: continue
        M[label] = ({p["id"]: p["p_ai"] for p in P}, {p["id"]: np.array(p["probs"]) for p in P})
    return M

def tpr_at(y, s, fpr_max):
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= fpr_max + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0

def boot_auc(y, s, n=1000, seed=0):
    rng = np.random.default_rng(seed); y, s = np.asarray(y), np.asarray(s); out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        out.append(roc_auc_score(y[i], s[i]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]

def val_threshold(sc):
    y = np.array([r["is_ai"] for r in val]); s = np.array([sc[r["id"]] for r in val])
    best = None
    for t in np.unique(s):
        f = f1_score(y, (s >= t).astype(int), average="macro")
        if best is None or f > best[0]: best = (f, t)
    return float(best[1])

M = method_scores()
metrics = dict(sets={k: dict(n=len(v), n_human=sum(1 - r["is_ai"] for r in v), n_ai=sum(r["is_ai"] for r in v)) for k, v in SETS.items()}, binary={}, attribution={})
for mname, (sc, probs) in M.items():
    thr = val_threshold(sc)
    B = metrics["binary"][mname] = {"val_threshold": thr}
    for sname, rows in SETS.items():
        rows = [r for r in rows if r["id"] in sc]
        y = np.array([r["is_ai"] for r in rows]); s = np.array([sc[r["id"]] for r in rows])
        pred = (s >= thr).astype(int)
        d = dict(n=len(rows), auroc=float(roc_auc_score(y, s)), tpr_at_1fpr=tpr_at(y, s, 0.01), tpr_at_5fpr=tpr_at(y, s, 0.05),
                 accuracy=float(accuracy_score(y, pred)), macro_f1=float(f1_score(y, pred, average="macro")),
                 fpr_at_val_thr=float(pred[y == 0].mean()), tpr_at_val_thr=float(pred[y == 1].mean()))
        if sname in ("ID test", "Held-out domain (qa)", HO, "MAGE OOD GPT-4", "RAID clean"):
            d["auroc_ci95"] = boot_auc(y, s)
        B[sname] = d
    idt = SETS["ID test"]
    B["per_generator_recall_ID"] = {m: float(np.mean([sc[r["id"]] >= thr for r in idt if r["model"] == m])) for m in SEEN_MODELS}
    B["heldout_model_recall"] = float(np.mean([sc[r["id"]] >= thr for r in SETS[HO] if r["is_ai"]]))
    B["per_domain_auroc_ID"] = {}
    for d_ in sorted({r["domain"] for r in idt}):
        rr = [r for r in idt if r["domain"] == d_]
        B["per_domain_auroc_ID"][d_] = float(roc_auc_score([r["is_ai"] for r in rr], [sc[r["id"]] for r in rr]))
    if "RAID clean" in SETS:
        rc_h = [r for r in SETS["RAID clean"] if not r["is_ai"]]
        ra = SETS.get("RAID attacked", [])
        B["raid_attack_auroc_vs_clean_human"] = {}
        for a in sorted({r["attack"] for r in ra}):
            g = [r for r in ra if r["attack"] == a and r["is_ai"]]
            if g: B["raid_attack_auroc_vs_clean_human"][a] = float(roc_auc_score([0] * len(rc_h) + [1] * len(g), [sc[r["id"]] for r in rc_h + g]))
        B["raid_clean_auroc_per_model"] = {}
        for m in sorted({r["model"] for r in SETS["RAID clean"] if r["is_ai"]}):
            g = [r for r in SETS["RAID clean"] if r["model"] == m]
            B["raid_clean_auroc_per_model"][m] = float(roc_auc_score([0] * len(rc_h) + [1] * len(g), [sc[r["id"]] for r in rc_h + g]))
    if probs is not None:
        A = {}
        for sname in ("ID test", "Held-out domain (qa)"):
            rows = SETS[sname]
            y = [CLASSES.index(r["label"]) for r in rows]; p = [int(probs[r["id"]].argmax()) for r in rows]
            A[sname] = dict(n=len(rows), accuracy=float(accuracy_score(y, p)), macro_f1=float(f1_score(y, p, average="macro")),
                            confusion=confusion_matrix(y, p, labels=list(range(len(CLASSES)))).tolist())
        ho = [r for r in SETS[HO] if r["is_ai"]]
        cnt = collections.Counter(CLASSES[int(probs[r["id"]].argmax())] for r in ho)
        A["heldout_model_assigned_to"] = {c: cnt.get(c, 0) / len(ho) for c in CLASSES}
        metrics["attribution"][mname] = A

os.makedirs("results", exist_ok=True)
json.dump(metrics, open("results/metrics.json", "w"), indent=1)

f3 = lambda x: f"{x:.3f}"
L = ["# Results", "", "All numbers below were produced by scripts/evaluate.py from the prediction files in results/preds/ and results/lm_scores.jsonl.", ""]
L += ["## Evaluation sets", "", "| set | n | human | AI |", "|---|---:|---:|---:|"]
for k, v in metrics["sets"].items(): L.append(f"| {k} | {v['n']:,} | {v['n_human']:,} | {v['n_ai']:,} |")
for metric, title in [("auroc", "AUROC"), ("tpr_at_1fpr", "TPR at 1% FPR"), ("tpr_at_5fpr", "TPR at 5% FPR"), ("macro_f1", "binary macro-F1 at the validation threshold"), ("accuracy", "binary accuracy at the validation threshold"), ("fpr_at_val_thr", "false-positive rate on human text at the validation threshold")]:
    L += ["", f"## Binary detection: {title}", "", "| detector | " + " | ".join(SETS) + " |", "|---|" + "---:|" * len(SETS)]
    for m in M: L.append(f"| {m} | " + " | ".join(f3(metrics['binary'][m][s][metric]) for s in SETS) + " |")
L += ["", "## AUROC 95% bootstrap intervals (1,000 resamples)", "", "| detector | set | AUROC | 95% CI |", "|---|---|---:|---|"]
for m in M:
    for s in SETS:
        d = metrics["binary"][m][s]
        if "auroc_ci95" in d: L.append(f"| {m} | {s} | {f3(d['auroc'])} | {f3(d['auroc_ci95'][0])} to {f3(d['auroc_ci95'][1])} |")
L += ["", "## Recall per generator (ID test) and on the unseen generator, at the validation threshold", "", "| detector | " + " | ".join(SEEN_MODELS) + f" | {HELDOUT_MODEL} (unseen) |", "|---|" + "---:|" * (len(SEEN_MODELS) + 1)]
for m in M:
    g = metrics["binary"][m]["per_generator_recall_ID"]
    L.append(f"| {m} | " + " | ".join(f3(g[x]) for x in SEEN_MODELS) + f" | {f3(metrics['binary'][m]['heldout_model_recall'])} |")
first = next(iter(metrics["binary"].values()))
doms = list(first["per_domain_auroc_ID"])
L += ["", "## AUROC per domain (ID test)", "", "| detector | " + " | ".join(doms) + " |", "|---|" + "---:|" * len(doms)]
for m in M: L.append(f"| {m} | " + " | ".join(f3(metrics['binary'][m]['per_domain_auroc_ID'][d]) for d in doms) + " |")
if "raid_attack_auroc_vs_clean_human" in first:
    atk = list(first["raid_attack_auroc_vs_clean_human"])
    L += ["", "## RAID: AUROC of attacked AI text vs. clean RAID human text (30 attacked AI texts per attack)", "", "| detector | " + " | ".join(atk) + " |", "|---|" + "---:|" * len(atk)]
    for m in M: L.append(f"| {m} | " + " | ".join(f3(metrics['binary'][m]['raid_attack_auroc_vs_clean_human'][a]) for a in atk) + " |")
    rm = list(first["raid_clean_auroc_per_model"])
    L += ["", "## RAID clean: AUROC per RAID generator (vs. RAID human)", "", "| detector | " + " | ".join(rm) + " |", "|---|" + "---:|" * len(rm)]
    for m in M: L.append(f"| {m} | " + " | ".join(f3(metrics['binary'][m]['raid_clean_auroc_per_model'][a]) for a in rm) + " |")
L += ["", "## Attribution (human + 5 seen generators, chance = 0.167)", "", "| detector | ID accuracy | ID macro-F1 | held-out domain accuracy | held-out domain macro-F1 |", "|---|---:|---:|---:|---:|"]
for m, A in metrics["attribution"].items():
    L.append(f"| {m} | {f3(A['ID test']['accuracy'])} | {f3(A['ID test']['macro_f1'])} | {f3(A['Held-out domain (qa)']['accuracy'])} | {f3(A['Held-out domain (qa)']['macro_f1'])} |")
L += ["", f"## Where the unseen generator ({HELDOUT_MODEL}) gets attributed (share of its texts)", "", "| detector | " + " | ".join(CLASSES) + " |", "|---|" + "---:|" * len(CLASSES)]
for m, A in metrics["attribution"].items(): L.append(f"| {m} | " + " | ".join(f"{A['heldout_model_assigned_to'][c]:.2f}" for c in CLASSES) + " |")
for m, A in metrics["attribution"].items():
    for sname in ("ID test", "Held-out domain (qa)"):
        L += ["", f"### Confusion matrix, {sname}: {m} (rows = true, columns = predicted)", "", "| | " + " | ".join(CLASSES) + " |", "|---|" + "---:|" * len(CLASSES)]
        for c, row in zip(CLASSES, A[sname]["confusion"]): L.append(f"| {c} | " + " | ".join(str(x) for x in row) + " |")
open("results/RESULTS.md", "w").write("\n".join(L) + "\n")
print("\n".join(L[:40]))
