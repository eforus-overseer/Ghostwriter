"""Charts for the README, drawn in the visual-vocabulary house style (charts/_style.py).
Chart choice follows the visual-vocabulary taxonomy:
  auroc_by_set      Magnitude/Ranking -> dot plot: one row per evaluation set, one dot per detector
  tpr_low_fpr       Magnitude -> dot plot of TPR at 1% FPR (the operating point that matters for accusations)
  confusion         Correlation -> XY heatmap, row-normalised, single-hue sequential ramp
  heldout_assign    Part-to-whole -> 100% stacked bar: where the unseen generator's texts are attributed
  binoculars_dist   Distribution -> overlaid histograms of the Binoculars score, human vs AI vs unseen model
  composition       Part-to-whole -> stacked bar of samples per split and class"""
import json, os, sys, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _style import *
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from common import CLASSES, SEEN_MODELS, HELDOUT_MODEL

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "assets", "charts"); os.makedirs(OUT, exist_ok=True)
M = json.load(open(os.path.join(ROOT, "results", "metrics.json")))
SRC = "Ghostwriter runs (results/metrics.json)"

def save(fig, name, title, subtitle):
    fig.text(0.02, 0.985, title, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.935, subtitle, fontsize=9.5, color=INK_SECONDARY, va="top")
    fig.text(0.02, -0.035, f"Source: {SRC}", fontsize=8, color=MUTED, va="bottom")
    for ext in ("svg", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), format=ext, bbox_inches="tight", pad_inches=0.25, dpi=160)
    plt.close(fig); print("wrote", name)

dets = list(M["binary"])
sets = list(M["sets"])

def dotplot(metric, name, title, subtitle, xlabel):
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(sets) + 1.9))
    fig.subplots_adjust(top=0.84, bottom=0.20, left=0.30)
    ys = np.arange(len(sets))[::-1]
    for i, d in enumerate(dets):
        xs = [M["binary"][d][s][metric] for s in sets]
        ax.scatter(xs, ys + (i - (len(dets) - 1) / 2) * 0.09, s=34, color=CATEGORICAL[i], label=d, zorder=3, edgecolor=SURFACE, linewidth=0.6)
    ax.set_yticks(ys); ax.set_yticklabels(sets)
    ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
    ax.set_xlim(0 if metric != "auroc" else 0.3, 1.0); ax.set_xlabel(xlabel)
    if metric == "auroc": ax.axvline(0.5, color=BASELINE, lw=1, ls="--"); ax.text(0.5, ys.max() + 0.6, "chance", color=MUTED, fontsize=8, ha="center")
    ax.legend(loc="upper center", bbox_to_anchor=(0.35, -0.09), ncol=3, fontsize=8.5)
    save(fig, name, title, subtitle)

dotplot("auroc", "auroc_by_set", "Detection holds in-distribution and falls apart out of it",
        "AUROC per evaluation set and detector (1.0 = perfect ranking, 0.5 = coin flip)", "AUROC")
dotplot("tpr_at_1fpr", "tpr_low_fpr", "At a 1% false-accusation rate, most detectors catch little",
        "True-positive rate when the threshold is set so 1% of human texts in that set are flagged", "TPR at 1% FPR")

# confusion heatmap for the best attributor on ID test
att = M["attribution"]
best = max(att, key=lambda d: att[d]["ID test"]["macro_f1"])
for which, tag in (("ID test", "confusion_id"), ("Held-out domain (qa)", "confusion_domain")):
    C = np.array(att[best][which]["confusion"], float); R = C / C.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.6, 5.6)); fig.subplots_adjust(top=0.80, bottom=0.2)
    ax.imshow(R, cmap=SEQ_CMAP, vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=8.5, color=SURFACE if R[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(CLASSES))); ax.set_xticklabels(CLASSES, rotation=35, ha="right")
    ax.set_yticks(range(len(CLASSES))); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    acc = att[best][which]["accuracy"]; f1 = att[best][which]["macro_f1"]
    save(fig, tag, f"Who wrote it? {best}, {which}", f"Row-normalised confusion matrix. Accuracy {acc:.3f}, macro-F1 {f1:.3f}, chance 0.167")

# where the unseen generator lands
fig, ax = plt.subplots(figsize=(8.0, 0.5 * len(att) + 1.8)); fig.subplots_adjust(top=0.80, left=0.28)
names = list(att)
left = np.zeros(len(names))
for k, c in enumerate(CLASSES):
    v = np.array([att[n]["heldout_model_assigned_to"][c] for n in names])
    ax.barh(names, v, left=left, color=CATEGORICAL[k], label=c, edgecolor=SURFACE, linewidth=0.8)
    for i, (l, w) in enumerate(zip(left, v)):
        if w >= 0.08: ax.text(l + w / 2, i, f"{w:.0%}", ha="center", va="center", fontsize=8, color=SURFACE)
    left += v
ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.grid(False); ax.invert_yaxis()
ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.12), ncol=6, fontsize=8)
save(fig, "heldout_assign", f"An unseen generator ({HELDOUT_MODEL}) gets pinned on someone else",
     "Share of its texts each attributor assigns to each known class (it has no class of its own)")

# Binoculars score distribution (ID test human vs seen AI vs unseen model)
lm = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ROOT, "results", "lm_scores.jsonl"))}
mt = [json.loads(l) for l in open(os.path.join(ROOT, "data", "matched", "matched.jsonl"))]
groups = [("human (ID test)", [r for r in mt if r["split"] == "test" and r["label"] == "human"], C1),
          ("seen generators (ID test)", [r for r in mt if r["split"] == "test" and r["is_ai"]], C2),
          (f"{HELDOUT_MODEL} (unseen)", [r for r in mt if r["split"] == "test_model"], C3)]
fig, ax = plt.subplots(figsize=(7.6, 4.2)); fig.subplots_adjust(top=0.80, bottom=0.16)
allv = [lm[r["id"]]["binoculars"] for g in groups for r in g[1] if r["id"] in lm]
bins = np.linspace(np.percentile(allv, 0.5), np.percentile(allv, 99.5), 40)
for lab, rows, col in groups:
    v = [lm[r["id"]]["binoculars"] for r in rows if r["id"] in lm]
    ax.hist(v, bins=bins, density=True, histtype="stepfilled", alpha=0.35, color=col, label=f"{lab}, n={len(v)}")
    ax.hist(v, bins=bins, density=True, histtype="step", color=col, lw=1.4)
ax.set_xlabel("Binoculars score (lower = more machine-like)"); ax.set_ylabel("density"); ax.legend(fontsize=8.5)
save(fig, "binoculars_dist", "Machine text sits lower on the Binoculars scale, with overlap",
     "Binoculars score with the Falcon3-1B base/instruct pair, matched set")

# composition
order = ["train", "val", "test", "test_model", "test_domain", "test_domain_model"]
cnt = collections.Counter((r["split"], r["label"]) for r in mt)
labs = ["human"] + [m for m in ["qwen2.5-0.5b", "llama3.2-1b", "gemma3-1b", "smollm2-360m", "tinyllama-1.1b", "olmo2-1b"]]
fig, ax = plt.subplots(figsize=(8.0, 4.0)); fig.subplots_adjust(top=0.80, bottom=0.18)
bottom = np.zeros(len(order))
for k, c in enumerate(labs):
    v = np.array([cnt.get((s, c), 0) for s in order])
    ax.bar(order, v, bottom=bottom, color=CATEGORICAL[k], label=c, edgecolor=SURFACE, linewidth=0.6)
    bottom += v
for i, t in enumerate(bottom): ax.text(i, t + 8, f"{int(t):,}", ha="center", fontsize=8.5, color=INK_SECONDARY)
ax.set_xticks(range(len(order))); ax.set_xticklabels(["train", "val", "test", "held-out\nmodel", "held-out\ndomain", "held-out\ndomain + model"])
ax.set_ylabel("samples"); ax.legend(ncol=7, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.0))
ax.set_ylim(0, max(bottom) * 1.2)
save(fig, "composition", "The matched set: every human source has a twin from each generator",
     "Samples per split and class (held-out domain = qa, held-out model = olmo2-1b)")
