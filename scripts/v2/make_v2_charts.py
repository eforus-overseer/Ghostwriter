"""Generate Ghostwriter v2 charts in visual-vocabulary house style (charts/_style.py).
Writes SVG + PNG to assets/charts/ and copies to docs/assets/charts/:
  1. v2_vs_v1_external    : Head-to-head v1 vs v2 AUROC across TextSight 2026, Claude Opus 5, MAGE, and RAID
  2. v2_frontier_models   : Per-frontier-model AUROC on TextSight 2026 & CoAI frontier benchmark (unseen models)
  3. v2_confusion         : 5-way multi-lab attribution confusion matrix (Human / OpenAI / Anthropic / Google / Open)
"""
import json, os, sys, shutil
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../charts"))
from _style import *

M = json.load(open("results/v2/metrics_v2.json"))
OUT = "assets/charts"
DOCS = "docs/assets/charts"
os.makedirs(OUT, exist_ok=True)
os.makedirs(DOCS, exist_ok=True)

def save(fig, stem, title, subtitle, source):
    fig.text(0.02, 0.97, title, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.905, subtitle, fontsize=9.3, color=INK_SECONDARY, va="top")
    fig.text(0.02, 0.015, f"Source: {source}", fontsize=8, color=MUTED, va="bottom")
    for ext in ("svg", "png"):
        p = os.path.join(OUT, f"{stem}.{ext}")
        fig.savefig(p, format=ext, dpi=180 if ext == "png" else None, bbox_inches="tight", pad_inches=0.2)
        shutil.copy2(p, os.path.join(DOCS, f"{stem}.{ext}"))
    plt.close(fig)
    print(f"wrote {stem}.svg/.png", flush=True)

# Pick best v2 detector (DistilRoBERTa if present, else TF-IDF)
has_dr = "DistilRoBERTa fine-tuned (v2)" in M["binary"]
best_v2 = max(M["attribution"], key=lambda k: M["attribution"][k]["v2 ID test"]["macro_f1"])

# ---------------------------------------------------------------------------
# Chart 1: v1 vs v2 head-to-head across external benchmarks
# ---------------------------------------------------------------------------
fig, ax = new_figure(figsize=(8.2, 4.6))
v1c = M["v1_comparison"]
cats = [
    ("TextSight 2026\n(honest)", "TextSight 2026 (honest)", None),
    ("TextSight:\nClaude Opus 5", "TextSight 2026 (honest)", "claude-opus-5"),
    ("MAGE OOD\nGPT-4", "MAGE OOD GPT-4", None),
    ("MAGE GPT-4\nparaphrased", "MAGE OOD GPT-4 paraphrased", None),
    ("RAID clean", "RAID clean", None),
    ("MAGE test\n(2022–23)", "MAGE test", None),
]
def get_v1(det, key, gen):
    if gen:
        return v1c[det][key]["per_generator"][gen]
    return v1c[det][key]["auroc"]

def get_v2(det, key, gen):
    if gen:
        return M["textsight_per_model"][det][gen]["auroc"]
    return M["binary"][det][key]["auroc"]

y = np.arange(len(cats))
h = 0.19
v1_tf = [get_v1("TF-IDF + LR", k, g) for _, k, g in cats]
v1_dr = [get_v1("DistilRoBERTa fine-tuned", k, g) for _, k, g in cats]
v2_tf = [get_v2("TF-IDF + LR (v2)", k, g) for _, k, g in cats]
v2_dr = [get_v2("DistilRoBERTa fine-tuned (v2)", k, g) for _, k, g in cats] if has_dr else None

ax.axvline(0.5, color=BASELINE, linestyle="--", linewidth=1.0, zorder=1)
ax.barh(y + 1.5*h, v1_tf, height=h, color="#c3c2b7", label="v1 TF-IDF + LR (small open models)")
ax.barh(y + 0.5*h, v1_dr, height=h, color="#898781", label="v1 DistilRoBERTa (small open models)")
ax.barh(y - 0.5*h, v2_tf, height=h, color=C1, label="v2 TF-IDF + LR (frontier multi-lab)")
if has_dr:
    ax.barh(y - 1.5*h, v2_dr, height=h, color=C2, label="v2 DistilRoBERTa (frontier multi-lab)")

for i in range(len(cats)):
    ax.text(v2_tf[i] + 0.012, y[i] - 0.5*h, f"{v2_tf[i]:.2f}", va="center", fontsize=8, color=C1, fontweight="bold")
    if has_dr:
        ax.text(v2_dr[i] + 0.012, y[i] - 1.5*h, f"{v2_dr[i]:.2f}", va="center", fontsize=8, color=C2, fontweight="bold")

ax.set_yticks(y)
ax.set_yticklabels([c[0] for c in cats], fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0.35, 1.08)
ax.set_xlabel("AUROC (0.50 = chance, 1.00 = perfect)", fontsize=9)
ax.grid(axis="x", color=GRID, linewidth=0.6)
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor=SURFACE, edgecolor=GRID)
fig.subplots_adjust(top=0.82, bottom=0.14, left=0.20, right=0.96)
save(fig, "v2_vs_v1_external",
     "Frontier training transforms TextSight 2026 & Claude Opus 5 — while 2022-era MAGE stays hard",
     "Head-to-head AUROC on strictly held-out benchmarks: v1 (trained on small open models) vs. v2 (trained on frontier labs)",
     "Ghostwriter v1 & v2 evaluations on TextSight 2026, MAGE, and RAID")

# ---------------------------------------------------------------------------
# Chart 2: Per-frontier-model AUROC on TextSight 2026 + CoAI Frontier Benchmark
# ---------------------------------------------------------------------------
fig, ax = new_figure(figsize=(8.2, 4.8))
items = []
for g, disp in [
    ("claude-opus-5", "Claude Opus 5 (TextSight)"),
    ("claude-haiku-4-5", "Claude Haiku 4.5 (TextSight)"),
    ("gpt-4.1", "GPT-4.1 (TextSight)"),
    ("gpt-oss-120b", "gpt-oss-120b (TextSight)"),
    ("qwen-3.8-27b", "Qwen 3.8 27B (TextSight)"),
]:
    if g in M["textsight_per_model"]["TF-IDF + LR (v2)"]:
        items.append((disp,
                      M["textsight_per_model"]["TF-IDF + LR (v2)"][g]["auroc"],
                      M["textsight_per_model"]["DistilRoBERTa fine-tuned (v2)"][g]["auroc"] if has_dr else None,
                      M["textsight_per_model"]["Stylometry + LR (v2)"][g]["auroc"]))

for g, disp in [
    ("anthropic/claude-opus-4.5", "Claude Opus 4.5 (CoAI bench)"),
    ("anthropic/claude-sonnet-4.5", "Claude Sonnet 4.5 (CoAI bench)"),
    ("google/gemini-3-pro-preview", "Gemini 3 Pro (CoAI bench)"),
    ("openai/gpt-5.2-chat", "GPT-5.2 (CoAI bench)"),
]:
    if g in M["coai_bench_per_model"]["TF-IDF + LR (v2)"]:
        items.append((disp,
                      M["coai_bench_per_model"]["TF-IDF + LR (v2)"][g]["auroc"],
                      M["coai_bench_per_model"]["DistilRoBERTa fine-tuned (v2)"][g]["auroc"] if has_dr else None,
                      M["coai_bench_per_model"]["Stylometry + LR (v2)"][g]["auroc"]))

y = np.arange(len(items))
ax.axvline(0.5, color=BASELINE, linestyle="--", linewidth=1.0, zorder=1)
for i, (disp, tf, dr, st) in enumerate(items):
    vals = [v for v in (st, tf, dr) if v is not None]
    ax.plot([min(vals), max(vals)], [i, i], color=GRID, linewidth=2.0, zorder=2)
ax.scatter([x[3] for x in items], y, color=C3, s=48, zorder=3, label="Stylometry + LR (v2)")
ax.scatter([x[1] for x in items], y, color=C1, s=58, zorder=4, label="TF-IDF + LR (v2)")
if has_dr:
    ax.scatter([x[2] for x in items], y, color=C2, s=64, zorder=5, label="DistilRoBERTa fine-tuned (v2)")
for i, (disp, tf, dr, st) in enumerate(items):
    hi = max(v for v in (st, tf, dr) if v is not None)
    ax.text(hi + 0.012, i, f"{hi:.3f}", va="center", fontsize=8.3, color=INK)

ax.set_yticks(y)
ax.set_yticklabels([x[0] for x in items], fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0.45, 1.07)
ax.set_xlabel("AUROC against matched human texts in each benchmark", fontsize=9)
ax.grid(axis="x", color=GRID, linewidth=0.6)
ax.grid(axis="y", visible=False)
ax.legend(loc="lower left", fontsize=8.4, frameon=True, facecolor=SURFACE, edgecolor=GRID)
fig.subplots_adjust(top=0.82, bottom=0.14, left=0.31, right=0.96)
save(fig, "v2_frontier_models",
     "Held-out frontier models are caught cleanly across Anthropic, OpenAI, Google, and open labs",
     "Per-model AUROC on TextSight 2026 (vs. Wiki+PMC humans) and CoAI frontier benchmark (unseen stronger models)",
     "Ghostwriter v2 evaluation on strictly held-out frontier benchmarks")

# ---------------------------------------------------------------------------
# Chart 3: 5-way multi-lab attribution confusion matrix (v2 ID test)
# ---------------------------------------------------------------------------
fig, ax = new_figure(figsize=(6.4, 5.2))
cm = np.array(M["attribution"][best_v2]["v2 ID test"]["confusion"], dtype=float)
row_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
labs = ["Human", "OpenAI", "Anthropic", "Google", "Open"]
im = ax.imshow(row_norm, cmap=SEQ_CMAP, vmin=0, vmax=1)
for i in range(len(labs)):
    for j in range(len(labs)):
        val = row_norm[i, j]
        txt_col = "#ffffff" if val >= 0.55 else INK
        ax.text(j, i, f"{val*100:.0f}%\n({int(cm[i,j])})", ha="center", va="center", fontsize=8.3, color=txt_col)
ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, fontsize=9)
ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=9)
ax.set_xlabel("Predicted lab", fontsize=9.5, labelpad=8)
ax.set_ylabel("True lab", fontsize=9.5, labelpad=8)
ax.grid(False)
acc = M["attribution"][best_v2]["v2 ID test"]["accuracy"]
f1 = M["attribution"][best_v2]["v2 ID test"]["macro_f1"]
fig.subplots_adjust(top=0.82, bottom=0.14, left=0.18, right=0.95)
save(fig, "v2_confusion",
     f"5-way frontier lab attribution reaches {acc*100:.1f}% accuracy on held-out sources",
     f"Row-normalised confusion matrix for {best_v2} on v2 ID test (n=2,500; macro-F1 {f1:.3f}, chance 20%)",
     "Ghostwriter v2 ID test (EditLens + CoAI + DetectRL-X)")
