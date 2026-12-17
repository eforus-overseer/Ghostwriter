"""Evaluate all Ghostwriter v2 detectors across all ID and strictly held-out external sets,
plus direct v1 vs. v2 comparison on TextSight 2026 (including Claude Opus 5), MAGE, and RAID.
Writes results/v2/metrics_v2.json and results/v2/RESULTS_V2.md."""
import json, os, collections
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, f1_score, accuracy_score, confusion_matrix
from common_v2 import V2_CLASSES, NTL_CLASSES

def load(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

main = load("data_v2/built/main_v2.jsonl")
ext = load("data_v2/built/external_v2.jsonl")
ntl = load("data_v2/built/ntl_attr.jsonl")

val = [r for r in main if r["split"] == "val"]
id_test = [r for r in main if r["split"] == "id_test"]
ntl_test = [r for r in ntl if r["split"] == "test"]

ext_by_split = collections.defaultdict(list)
for r in ext:
    ext_by_split[r["split"]].append(r)

# TextSight negative control: pre-1940 literature humans + 56 frontier AI
ts_ai = [r for r in ext_by_split["textsight_honest"] if r["is_ai"] == 1]
ts_wiki_pmc = [r for r in ext_by_split["textsight_honest"] if r["is_ai"] == 0]
ts_lit_vs_ai = ext_by_split["textsight_lit"] + ts_ai

SETS = collections.OrderedDict([
    ("v2 ID test", id_test),
    ("TextSight 2026 (honest)", ext_by_split["textsight_honest"]),
    ("TextSight 2026 (lit control)", ts_lit_vs_ai),
    ("CoAI frontier benchmark", ext_by_split["coai_benchmark"]),
    ("EditLens Enron (held-out domain)", ext_by_split["editlens_enron"]),
    ("EditLens Llama-3.3-70B (unseen model)", ext_by_split["editlens_llama"]),
    ("EditLens AI-edited", ext_by_split["editlens_edited"]),
    ("MAGE test", ext_by_split["mage_test"]),
    ("MAGE OOD GPT-4", ext_by_split["mage_ood_gpt4"]),
    ("MAGE OOD GPT-4 paraphrased", ext_by_split["mage_ood_gpt4_para"]),
    ("RAID clean", ext_by_split["raid_clean"]),
    ("RAID attacked", ext_by_split["raid_attacked"]),
    ("v1 ID test (small open models)", ext_by_split["v1_id_test"]),
])

def tpr_at(y, s, fpr_max):
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= fpr_max + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0

def boot_auc(y, s, n=1000, seed=0):
    rng = np.random.default_rng(seed); y, s = np.asarray(y), np.asarray(s); out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        out.append(roc_auc_score(y[i], s[i]))
    return [round(float(np.percentile(out, 2.5)), 4), round(float(np.percentile(out, 97.5)), 4)]

def val_threshold(sc):
    y = np.array([r["is_ai"] for r in val]); s = np.array([sc[r["id"]] for r in val])
    best = None
    for t in np.unique(s):
        f = f1_score(y, (s >= t).astype(int), average="macro")
        if best is None or f > best[0]:
            best = (f, t)
    return float(best[1])

def load_methods():
    M = collections.OrderedDict()
    for fname, label in [
        ("stylo_lr", "Stylometry + LR (v2)"),
        ("tfidf_lr", "TF-IDF + LR (v2)"),
        ("distilroberta_ft", "DistilRoBERTa fine-tuned (v2)"),
    ]:
        p = f"results/v2/preds/{fname}.jsonl"
        if not os.path.exists(p):
            continue
        rows = load(p)
        M[label] = ({r["id"]: r["p_ai"] for r in rows}, {r["id"]: np.array(r["probs"]) for r in rows})
    return M

M = load_methods()
metrics = {
    "classes": V2_CLASSES,
    "sets": {k: dict(n=len(v), n_human=sum(1 - r["is_ai"] for r in v), n_ai=sum(r["is_ai"] for r in v)) for k, v in SETS.items()},
    "binary": {},
    "attribution": {},
    "textsight_per_model": {},
    "coai_bench_per_model": {},
    "ntl_4lab_attribution": {},
}

CI_SETS = {"v2 ID test", "TextSight 2026 (honest)", "CoAI frontier benchmark",
           "EditLens Enron (held-out domain)", "EditLens Llama-3.3-70B (unseen model)",
           "MAGE OOD GPT-4", "RAID clean"}

for mname, (sc, probs) in M.items():
    thr = val_threshold(sc)
    B = metrics["binary"][mname] = {"val_threshold": thr}
    for sname, rows in SETS.items():
        rows = [r for r in rows if r["id"] in sc]
        if not rows:
            continue
        y = np.array([r["is_ai"] for r in rows]); s = np.array([sc[r["id"]] for r in rows])
        pred = (s >= thr).astype(int)
        d = dict(
            n=len(rows),
            auroc=round(float(roc_auc_score(y, s)), 4),
            tpr_at_1fpr=round(tpr_at(y, s, 0.01), 4),
            tpr_at_5fpr=round(tpr_at(y, s, 0.05), 4),
            accuracy=round(float(accuracy_score(y, pred)), 4),
            macro_f1=round(float(f1_score(y, pred, average="macro")), 4),
            fpr_at_val_thr=round(float(pred[y == 0].mean()), 4),
            tpr_at_val_thr=round(float(pred[y == 1].mean()), 4),
        )
        if sname in CI_SETS:
            d["auroc_ci95"] = boot_auc(y, s)
        B[sname] = d

    # TextSight per-generator AUROC vs Wiki+PMC humans
    ts_per = {}
    hum_s = np.array([sc[r["id"]] for r in ts_wiki_pmc if r["id"] in sc])
    for g in sorted({r["model"] for r in ts_ai}):
        g_rows = [r for r in ts_ai if r["model"] == g and r["id"] in sc]
        gs = np.array([sc[r["id"]] for r in g_rows])
        yg = np.concatenate([np.zeros(len(hum_s)), np.ones(len(gs))])
        sg = np.concatenate([hum_s, gs])
        pred_labs = [V2_CLASSES[int(probs[r["id"]].argmax())] for r in g_rows]
        ts_per[g] = dict(
            n=len(g_rows),
            auroc=round(float(roc_auc_score(yg, sg)), 4),
            recall_at_val_thr=round(float((gs >= thr).mean()), 4),
            median_p_ai=round(float(np.median(gs)), 4),
            attr_counts=dict(collections.Counter(pred_labs)),
        )
    metrics["textsight_per_model"][mname] = ts_per

    # CoAI benchmark per-generator AUROC vs CoAI human abstracts
    co_rows = ext_by_split["coai_benchmark"]
    co_h = np.array([sc[r["id"]] for r in co_rows if r["is_ai"] == 0 and r["id"] in sc])
    co_per = {}
    for g in sorted({r["model"] for r in co_rows if r["is_ai"] == 1}):
        g_rows = [r for r in co_rows if r["model"] == g and r["id"] in sc]
        gs = np.array([sc[r["id"]] for r in g_rows])
        yg = np.concatenate([np.zeros(len(co_h)), np.ones(len(gs))])
        sg = np.concatenate([co_h, gs])
        pred_labs = [V2_CLASSES[int(probs[r["id"]].argmax())] for r in g_rows]
        true_lab = g_rows[0]["label"]
        co_per[g] = dict(
            n=len(g_rows),
            true_lab=true_lab,
            auroc=round(float(roc_auc_score(yg, sg)), 4),
            recall_at_val_thr=round(float((gs >= thr).mean()), 4),
            lab_acc=round(float(np.mean([p == true_lab for p in pred_labs])), 4),
            attr_counts=dict(collections.Counter(pred_labs)),
        )
    metrics["coai_bench_per_model"][mname] = co_per

    # 5-way Lab Attribution on ID test, CoAI benchmark, EditLens Enron
    A = metrics["attribution"][mname] = {}
    for sname, rows, present_labs in [
        ("v2 ID test", id_test, V2_CLASSES),
        ("CoAI frontier benchmark", ext_by_split["coai_benchmark"], ["human", "openai", "anthropic", "google"]),
        ("EditLens Enron (held-out domain)", ext_by_split["editlens_enron"], V2_CLASSES),
    ]:
        rows = [r for r in rows if r["id"] in probs and r["label"] in V2_CLASSES]
        yt = np.array([V2_CLASSES.index(r["label"]) for r in rows])
        yp = np.array([int(probs[r["id"]].argmax()) for r in rows])
        cm = confusion_matrix(yt, yp, labels=list(range(len(V2_CLASSES))))
        # Also evaluate AI-only 4-lab argmax on AI rows
        ai_rows = [r for r in rows if r["is_ai"] == 1]
        yt_ai = np.array([V2_CLASSES.index(r["label"]) - 1 for r in ai_rows])
        yp_ai = np.array([int(probs[r["id"]][1:].argmax()) for r in ai_rows])
        A[sname] = dict(
            n=len(rows),
            accuracy=round(float(accuracy_score(yt, yp)), 4),
            macro_f1=round(float(f1_score(yt, yp, average="macro", labels=[V2_CLASSES.index(l) for l in present_labs])), 4),
            ai_only_4lab_acc=round(float(accuracy_score(yt_ai, yp_ai)), 4),
            confusion=cm.tolist(),
        )

    # Zero-shot transfer to Kaggle NTL 2026 4-lab AI-only test set (4,000 rows, 16 unseen 2026 models!)
    ntl_valid = [r for r in ntl_test if r["id"] in probs]
    if ntl_valid:
        yt_n = np.array([NTL_CLASSES.index(r["label"]) for r in ntl_valid])
        yp_n = np.array([int(probs[r["id"]][1:].argmax()) for r in ntl_valid])
        cm_n = confusion_matrix(yt_n, yp_n, labels=[0, 1, 2, 3])
        metrics["ntl_4lab_attribution"][f"{mname} (zero-shot)"] = dict(
            n=len(ntl_valid),
            accuracy=round(float(accuracy_score(yt_n, yp_n)), 4),
            macro_f1=round(float(f1_score(yt_n, yp_n, average="macro")), 4),
            confusion=cm_n.tolist(),
        )

# Add NTL in-domain supervised models if available
if os.path.exists("results/v2/preds/ntl_indomain.jsonl"):
    nr = load("results/v2/preds/ntl_indomain.jsonl")
    yt_n = np.array([NTL_CLASSES.index(r["label"]) for r in nr])
    for key, label in [("stylo_probs", "Stylometry + LR (NTL in-domain)"), ("tfidf_probs", "TF-IDF + LR (NTL in-domain)")]:
        yp_n = np.array([int(np.argmax(r[key])) for r in nr])
        cm_n = confusion_matrix(yt_n, yp_n, labels=[0, 1, 2, 3])
        metrics["ntl_4lab_attribution"][label] = dict(
            n=len(nr),
            accuracy=round(float(accuracy_score(yt_n, yp_n)), 4),
            macro_f1=round(float(f1_score(yt_n, yp_n, average="macro")), 4),
            confusion=cm_n.tolist(),
        )

# Add v1 comparison snapshot (from results/metrics.json and v2_frontier/textsight_v1_eval.json)
v1_comp = {}
if os.path.exists("results/metrics.json"):
    v1m = json.load(open("results/metrics.json"))
    for det in ["Stylometry + LR", "TF-IDF + LR", "DistilRoBERTa fine-tuned"]:
        if det in v1m["binary"]:
            v1_comp[det] = {
                s: {k: v1m["binary"][det][s][k] for k in ("auroc", "tpr_at_1fpr", "tpr_at_5fpr", "macro_f1") if k in v1m["binary"][det][s]}
                for s in ("MAGE test", "MAGE OOD GPT-4", "MAGE OOD GPT-4 paraphrased", "RAID clean", "RAID attacked")
                if s in v1m["binary"][det]
            }
if os.path.exists("v2_frontier/textsight_v1_eval.json"):
    tsv1 = json.load(open("v2_frontier/textsight_v1_eval.json"))["variants"]["full_text"]
    for det in ["TF-IDF + LR", "DistilRoBERTa fine-tuned"]:
        if det in tsv1:
            v1_comp.setdefault(det, {})["TextSight 2026 (honest)"] = {
                "auroc": tsv1[det]["honest: wiki+PMC humans vs 5 frontier models"]["auroc"],
                "tpr_at_1fpr": tsv1[det]["honest: wiki+PMC humans vs 5 frontier models"]["tpr_at_1fpr"],
                "tpr_at_5fpr": tsv1[det]["honest: wiki+PMC humans vs 5 frontier models"]["tpr_at_5fpr"],
                "per_generator": {g: d["auroc_vs_wiki_pmc"] for g, d in tsv1[det]["per_generator"].items()},
            }
metrics["v1_comparison"] = v1_comp

json.dump(metrics, open("results/v2/metrics_v2.json", "w"), indent=2)

# Print compact markdown summary
lines = ["# Ghostwriter v2 Evaluation Results\n"]
lines.append("## Binary Human vs. AI Detection (AUROC / TPR@1%FPR)\n")
mnames = list(M.keys())
lines.append("| Evaluation Set | n | " + " | ".join(mnames) + " |")
lines.append("|---|---:|" + "|".join("---:" for _ in mnames) + "|")
for sname in SETS:
    n = metrics["sets"][sname]["n"]
    cells = []
    for mn in mnames:
        d = metrics["binary"][mn].get(sname)
        cells.append(f"{d['auroc']:.3f} ({d['tpr_at_1fpr']:.2f})" if d else "-")
    lines.append(f"| {sname} | {n} | " + " | ".join(cells) + " |")

lines.append("\n## TextSight 2026 Per-Model AUROC (vs Wiki+PMC humans)\n")
ts_models = sorted({g for mn in mnames for g in metrics["textsight_per_model"].get(mn, {})})
lines.append("| Frontier Model | v1 TF-IDF | v1 DistilRoBERTa | " + " | ".join(mnames) + " |")
lines.append("|---|---:|---:|" + "|".join("---:" for _ in mnames) + "|")
for g in ts_models:
    v1t = v1_comp.get("TF-IDF + LR", {}).get("TextSight 2026 (honest)", {}).get("per_generator", {}).get(g, None)
    v1d = v1_comp.get("DistilRoBERTa fine-tuned", {}).get("TextSight 2026 (honest)", {}).get("per_generator", {}).get(g, None)
    row = [f"{v1t:.3f}" if v1t is not None else "-", f"{v1d:.3f}" if v1d is not None else "-"]
    for mn in mnames:
        d = metrics["textsight_per_model"][mn].get(g)
        row.append(f"{d['auroc']:.3f}" if d else "-")
    lines.append(f"| {g} | " + " | ".join(row) + " |")

lines.append("\n## CoAI Frontier Benchmark Per-Model AUROC & Lab Attribution\n")
co_models = sorted({g for mn in mnames for g in metrics["coai_bench_per_model"].get(mn, {})})
lines.append("| Unseen Frontier Model | " + " | ".join(mnames) + " |")
lines.append("|---|" + "|".join("---:" for _ in mnames) + "|")
for g in co_models:
    row = []
    for mn in mnames:
        d = metrics["coai_bench_per_model"][mn].get(g)
        row.append(f"AUC {d['auroc']:.3f} / Lab {d['lab_acc']:.2f}" if d else "-")
    lines.append(f"| {g} | " + " | ".join(row) + " |")

lines.append("\n## 5-Way Multi-Lab Attribution (Accuracy / Macro-F1)\n")
for sname in ["v2 ID test", "CoAI frontier benchmark", "EditLens Enron (held-out domain)"]:
    row = [f"{mn}: {metrics['attribution'][mn][sname]['accuracy']:.3f} / {metrics['attribution'][mn][sname]['macro_f1']:.3f}" for mn in mnames]
    lines.append(f"- **{sname}:** " + " | ".join(row))

lines.append("\n## Kaggle Name That LLM 2026 (4-Lab AI-Only Attribution, n=4,000)\n")
for k, d in metrics["ntl_4lab_attribution"].items():
    lines.append(f"- **{k}:** Acc {d['accuracy']:.3f}, Macro-F1 {d['macro_f1']:.3f}")

md = "\n".join(lines) + "\n"
open("results/v2/RESULTS_V2.md", "w").write(md)
print(md)
