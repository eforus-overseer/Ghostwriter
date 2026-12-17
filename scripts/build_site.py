"""Build docs/index.html (GitHub Pages) from docs/template.html, results/metrics.json and the held-out quiz pool.

Writes: headline stats, the evaluation-set glossary, tabbed result tables (AUROC, TPR at 1% FPR,
binary macro-F1, attribution) and the findings, all read from results/metrics.json.
Also copies assets/hero.png and assets/charts/* into docs/assets/ so every image is served from /docs.
"""
import json, random, os, html, shutil
from common import CLASSES, HELDOUT_MODEL

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.dirname(HERE))

# ---- evaluation-set definitions (sizes are filled in from metrics.json) ----
GROUPS = {
    "matched": ("Matched set", "k-matched"),
    "heldout": ("Held-out splits", "k-heldout"),
    "robust": ("Robustness slice", "k-robust"),
    "external": ("Public benchmarks", "k-external"),
}
SET_INFO = {
    "ID test": dict(group="matched", anchor="set-id-test",
        what="Held-out sources from the five training domains (news, Wikipedia, arXiv abstracts, reviews, short stories), with their twins from the five generators seen in training (Qwen2.5, Llama 3.2, Gemma 3, SmolLM2, TinyLlama).",
        seen="Domains and generators seen; these source texts were not used for training.",
        tests="Baseline: detection when domain and generator match training."),
    "Held-out domain (qa)": dict(group="heldout", anchor="set-heldout-domain",
        what="The Stack Exchange (qa) domain: its 80 human answers and their twins from the five seen generators.",
        seen="Domain never seen in training; generators seen.",
        tests="Generalisation to a new domain."),
    "Held-out model (olmo2-1b)": dict(group="heldout", anchor="set-heldout-model",
        what="Texts written by OLMo 2 for the in-distribution test sources, plus the 160 human texts of the ID test.",
        seen="Generator never seen in training; domains seen.",
        tests="Generalisation to a new generator."),
    "Held-out domain + model": dict(group="heldout", anchor="set-heldout-both",
        what="OLMo 2 texts for the Stack Exchange sources, plus the 80 Stack Exchange human texts.",
        seen="Neither the domain nor the generator was seen in training.",
        tests="Both shifts at once."),
    "Adversarial: paraphrase": dict(group="robust", anchor="set-adv-paraphrase",
        what="120 AI texts from the ID test (24 per seen generator) paraphrased by Granite 3.3 2B Instruct, a model outside the generator pool, against the 160 unedited human ID-test texts.",
        seen="The paraphraser was never seen.",
        tests="Robustness to paraphrase by an outside model."),
    "Adversarial: typo/drop edits": dict(group="robust", anchor="set-adv-edits",
        what="The same 120 AI texts and all 160 human ID-test texts, each lightly noised: about 2.5% of words get two adjacent letters swapped and about 2.5% are deleted. Both classes are edited.",
        seen="Edit type not used in training.",
        tests="Robustness to typos and dropped words."),
    "MAGE test": dict(group="external", anchor="set-mage-test",
        what="Sample of the MAGE benchmark test split: human and machine texts across 10 domains and 27 generators, written as continuations, topical or specified generations.",
        seen="Evaluation only; never used for training or thresholds.",
        tests="Transfer to a public multi-generator benchmark."),
    "MAGE OOD GPT-4": dict(group="external", anchor="set-mage-gpt4",
        what="MAGE out-of-distribution GPT-4 set: GPT-4 texts on CNN, DialogSum, IMDb and PubMed, against human texts from the same sources.",
        seen="Evaluation only; GPT-4 is not among the generators.",
        tests="Transfer to a frontier model on other domains."),
    "MAGE OOD GPT-4 paraphrased": dict(group="external", anchor="set-mage-gpt4-para",
        what="The same MAGE GPT-4 set after the GPT-4 texts were paraphrased, against the original human texts.",
        seen="Evaluation only.",
        tests="Transfer to paraphrased frontier-model text."),
    "RAID clean": dict(group="external", anchor="set-raid-clean",
        what="Sample of RAID without attacks: 400 human texts (all abstracts) and 40 texts from each of 11 RAID generators.",
        seen="Evaluation only.",
        tests="Transfer to RAID's generators without attacks."),
    "RAID attacked": dict(group="external", anchor="set-raid-attacked",
        what="RAID texts under one of 11 attacks (paraphrase, synonym swap, homoglyphs, misspellings, whitespace and others), 30 human and 30 AI per attack. Attacks hit both classes.",
        seen="Evaluation only.",
        tests="Transfer under adversarial edits."),
}

random.seed(11)
mt = [json.loads(l) for l in open("data/matched/matched.jsonl")]
M = json.load(open("results/metrics.json"))
S = M["sets"]; B = M["binary"]; A = M["attribution"]
SETS = list(S)
missing = [s for s in SETS if s not in SET_INFO]
assert not missing, missing
f3 = lambda x: "%.3f" % x
e = html.escape
fmt = lambda n: "{:,}".format(n)

# ---- quiz ----
preds = {}
for name, label in [("tfidf_lr", "TF-IDF + LR"), ("distilroberta_ft", "DistilRoBERTa"), ("stylo_lr", "Stylometry + LR")]:
    p = "results/preds/%s.jsonl" % name
    if os.path.exists(p):
        preds[label] = {r["id"]: r for r in map(json.loads, open(p)) if r["part"] == "eval"}
lm = {}
if os.path.exists("results/lm_scores.jsonl"):
    lm = {r["id"]: r for r in map(json.loads, open("results/lm_scores.jsonl"))}
binth = B.get("Binoculars (zero-shot)", {}).get("val_threshold")
pool = [r for r in mt if r["split"] in ("test", "test_model")]
items = []
for lab in CLASSES + [HELDOUT_MODEL]:
    c = [r for r in pool if r["label"] == lab]
    random.shuffle(c)
    items += c[:6]
random.shuffle(items)
quiz = []
for r in items:
    d = dict(text=r["text"], truth=r["label"], domain=r["domain"], decoding=r["decoding"], det={})
    for k, P in preds.items():
        if r["id"] in P:
            pr = P[r["id"]]
            d["det"][k] = dict(p_ai=round(pr["p_ai"], 3), guess=CLASSES[max(range(len(CLASSES)), key=lambda i: pr["probs"][i])])
    if r["id"] in lm and binth is not None:
        d["det"]["Binoculars"] = dict(score=round(lm[r["id"]]["binoculars"], 3), ai=(-lm[r["id"]]["binoculars"] >= binth))
    quiz.append(d)


# ---- live demo samples: real held-out texts, one per source ----
DISPLAY = {"human": "Human", "qwen2.5-0.5b": "Qwen2.5 0.5B", "llama3.2-1b": "Llama 3.2 1B", "gemma3-1b": "Gemma 3 1B",
           "smollm2-360m": "SmolLM2 360M", "tinyllama-1.1b": "TinyLlama 1.1B", "olmo2-1b": "OLMo 2 1B (unseen)"}
tp = {}
if os.path.exists("results/preds/tfidf_lr.jsonl"):
    tp = {r["id"]: r for r in map(json.loads, open("results/preds/tfidf_lr.jsonl")) if r["part"] == "eval"}
rng = random.Random(3)
samples = []
for lab in CLASSES + [HELDOUT_MODEL]:
    split = "test_model" if lab == HELDOUT_MODEL else "test"
    cand = [r for r in mt if r["split"] == split and r["label"] == lab and len(r["text"].split()) >= 80]
    rng.shuffle(cand)
    if lab != HELDOUT_MODEL and lab in CLASSES and tp:
        k = CLASSES.index(lab)
        good = [r for r in cand if r["id"] in tp and max(range(len(CLASSES)), key=lambda i: tp[r["id"]]["probs"][i]) == k]
        cand = good or cand
    r = cand[0]
    samples.append(dict(text=r["text"], label=lab, split="held-out generator split" if split == "test_model" else "in-distribution test split", domain=r["domain"]))
samples_html = "".join('<button type="button" data-i="%d">%s</button>' % (i, html.escape(DISPLAY.get(s["label"], s["label"]))) for i, s in enumerate(samples))
mb = os.path.getsize("docs/assets/demo_model.json") / 1e6 if os.path.exists("docs/assets/demo_model.json") else 0

# ---- headline stats ----
DR = "DistilRoBERTa fine-tuned"
mage_lo = min(B[d]["MAGE test"]["auroc"] for d in B); mage_hi = max(B[d]["MAGE test"]["auroc"] for d in B)
raid_best = max(B, key=lambda d: B[d]["RAID clean"]["auroc"])
attr_best = max(A, key=lambda d: A[d]["ID test"]["accuracy"])
stats = [
    (f3(B[DR]["ID test"]["auroc"]), "AUROC", "DistilRoBERTa, human vs AI on the in-distribution test"),
    ("%s&ndash;%s" % (f3(mage_lo), f3(mage_hi)), "AUROC", "range of all six detectors on the MAGE test slice"),
    (f3(B[raid_best]["RAID clean"]["auroc"]), "AUROC", "best detector on RAID clean (%s)" % e(raid_best)),
    (f3(A[attr_best]["ID test"]["accuracy"]), "accuracy", "best six-way attribution on the ID test (%s); chance is %.3f" % (e(attr_best), 1 / len(CLASSES))),
]
stats_html = "\n".join('<div class="stat"><b>%s</b><span>%s &middot; %s</span></div>' % s for s in stats)

# ---- glossary ----
gl, last = [], None
for s in SETS:
    info = SET_INFO[s]; g = info["group"]
    if g != last:
        gl.append('<div class="grouplab">%s</div>' % GROUPS[g][0]); last = g
    gl.append(
        '<article class="g" id="%s"><div class="top"><h4>%s</h4><span class="n">%s texts &middot; %s human / %s AI</span></div>'
        '<p>%s</p><div class="foot"><span class="pill %s">%s</span><span class="tests">%s</span></div>'
        '<p style="margin-bottom:0"><b>What it tests:</b> %s</p></article>'
        % (info["anchor"], e(s), fmt(S[s]["n"]), fmt(S[s]["n_human"]), fmt(S[s]["n_ai"]), e(info["what"]),
           GROUPS[g][1], GROUPS[g][0], e(info["seen"]), e(info["tests"])))
sets_html = "\n".join(gl)

# ---- result tables ----
def shade(v, lo, hi):
    t = max(0.0, min(1.0, (v - lo) / (hi - lo)))
    return "background:rgba(42,120,214,%.3f)" % (0.04 + 0.46 * t)

def header_cells(cols):
    out, last = [], None
    for s in cols:
        g = SET_INFO[s]["group"]
        cls = "grp" if last is not None and g != last else ""
        last = g
        tip = "%s %s" % (SET_INFO[s]["what"], SET_INFO[s]["seen"])
        out.append('<th class="%s" title="%s"><a href="#%s">%s</a><span class="cnt">n = %s</span></th>'
                   % (cls, e(tip, quote=True), SET_INFO[s]["anchor"], e(s), fmt(S[s]["n"])))
    return "".join(out), [SET_INFO[s]["group"] for s in cols]

def binary_table(metric, lo, hi):
    head, groups = header_cells(SETS)
    best = {s: max(B[d][s][metric] for d in B) for s in SETS}
    rows = []
    for d in B:
        cells = []
        for j, s in enumerate(SETS):
            v = B[d][s][metric]
            cls = "v" + (" grp" if j and groups[j] != groups[j - 1] else "") + (" best" if abs(v - best[s]) < 1e-12 else "")
            cells.append('<td class="%s" style="%s">%s</td>' % (cls, shade(v, lo, hi), f3(v)))
        rows.append("<tr><td>%s</td>%s</tr>" % (e(d), "".join(cells)))
    return '<div class="tw"><table><thead><tr><th>detector</th>%s</tr></thead><tbody>%s</tbody></table></div>' % (head, "".join(rows))

def attribution_table():
    cols = [("ID test", "accuracy", "ID accuracy"), ("ID test", "macro_f1", "ID macro-F1"),
            ("Held-out domain (qa)", "accuracy", "held-out domain accuracy"), ("Held-out domain (qa)", "macro_f1", "held-out domain macro-F1")]
    head = "".join('<th%s title="%s"><a href="#%s">%s</a><span class="cnt">n = %s</span></th>'
                   % (' class="grp"' if k == 2 else "", e(SET_INFO[s]["what"], quote=True), SET_INFO[s]["anchor"], lab, fmt(A[next(iter(A))][s]["n"]))
                   for k, (s, m, lab) in enumerate(cols))
    best = {(s, m): max(A[d][s][m] for d in A) for s, m, _ in cols}
    rows = []
    for d in A:
        cells = []
        for k, (s, m, _) in enumerate(cols):
            v = A[d][s][m]
            cls = "v" + (" grp" if k == 2 else "") + (" best" if abs(v - best[(s, m)]) < 1e-12 else "")
            cells.append('<td class="%s" style="%s">%s</td>' % (cls, shade(v, 1 / len(CLASSES), 1.0), f3(v)))
        rows.append("<tr><td>%s</td>%s</tr>" % (e(d), "".join(cells)))
    return '<div class="tw"><table><thead><tr><th>detector</th>%s</tr></thead><tbody>%s</tbody></table></div>' % (head, "".join(rows))

TABS = [
    ("auroc", "AUROC", "Binary detection: AUROC",
     "How well a detector ranks AI texts above human texts, independent of any threshold. 1.0 is perfect, 0.5 is a coin flip.",
     binary_table("auroc", 0.5, 1.0), "Shading: 0.5 (chance) to 1.0"),
    ("tpr", "TPR at 1% FPR", "Binary detection: TPR at 1% FPR",
     "The share of AI texts caught when the threshold is set so that at most 1% of human texts are flagged.",
     binary_table("tpr_at_1fpr", 0.0, 1.0), "Shading: 0 to 1"),
    ("f1", "Macro-F1", "Binary macro-F1 at the validation threshold",
     "Macro-averaged F1 over the human and AI classes, using the threshold chosen on the validation split.",
     binary_table("macro_f1", 0.0, 1.0), "Shading: 0 to 1"),
    ("attr", "Attribution", "Attribution: human + 5 seen generators",
     "Six-way classification of who wrote a text (human or one of the five seen generators). Chance accuracy is %.3f. The unseen OLMo 2 has no class of its own." % (1 / len(CLASSES)),
     attribution_table(), "Shading: %.3f (chance) to 1.0" % (1 / len(CLASSES))),
]
tabs_html = "\n".join('<button role="tab" id="tab-%s" aria-controls="panel-%s" aria-selected="false" data-scale="%s">%s</button>' % (k, k, e(sc), lab)
                      for k, lab, _, _, _, sc in TABS)
panels_html = "\n".join('<div class="panel" role="tabpanel" id="panel-%s" aria-labelledby="tab-%s" hidden><h3>%s</h3><p class="metric-note">%s</p>%s</div>'
                        % (k, k, e(title), note, tbl) for k, _, title, note, tbl, _ in TABS)

# ---- findings (numbers from metrics.json) ----
TF = "TF-IDF + LR"; LP = "Log-perplexity (zero-shot)"; BI = "Binoculars (zero-shot)"; LMF = "LM features + LR"
ci = B[DR]["ID test"]["auroc_ci95"]
mage_tpr = max(B[d]["MAGE test"]["tpr_at_1fpr"] for d in B)
ho_lo = min(A[d]["Held-out domain (qa)"]["accuracy"] for d in A); ho_hi = max(A[d]["Held-out domain (qa)"]["accuracy"] for d in A)
olmo_h_lo = min(A[d]["heldout_model_assigned_to"]["human"] for d in A); olmo_h_hi = max(A[d]["heldout_model_assigned_to"]["human"] for d in A)
F = [
    ("Strong inside the matched set", False,
     "On the in-distribution test, %s reaches AUROC %s (95%% CI %s&ndash;%s) and %s %s; the zero-shot scores reach %s (log-perplexity) and %s (Binoculars)."
     % (DR, f3(B[DR]["ID test"]["auroc"]), f3(ci[0]), f3(ci[1]), TF, f3(B[TF]["ID test"]["auroc"]), f3(B[LP]["ID test"]["auroc"]), f3(B[BI]["ID test"]["auroc"]))),
    ("Held-out domain or generator barely hurts", False,
     "On the unseen Stack Exchange domain %s gets %s and %s %s; on the unseen OLMo 2 generator, %s and %s. Small open models leave similar traces."
     % (DR, f3(B[DR]["Held-out domain (qa)"]["auroc"]), TF, f3(B[TF]["Held-out domain (qa)"]["auroc"]), f3(B[DR]["Held-out model (olmo2-1b)"]["auroc"]), f3(B[TF]["Held-out model (olmo2-1b)"]["auroc"]))),
    ("Public benchmarks are a different story", True,
     "On MAGE test, AUROC drops to %s&ndash;%s for every detector, at or near chance. On RAID clean the best is %s (%s). Detectors trained on six small generators learn those generators' style, not machine-ness in general."
     % (f3(mage_lo), f3(mage_hi), f3(B[raid_best]["RAID clean"]["auroc"]), e(raid_best))),
    ("At 1% false positives it is harsher", True,
     "In-distribution, %s catches %s of AI texts and %s %s; on MAGE test every detector is at or below %s."
     % (TF, f3(B[TF]["ID test"]["tpr_at_1fpr"]), DR, f3(B[DR]["ID test"]["tpr_at_1fpr"]), f3(mage_tpr))),
    ("Paraphrase breaks the zero-shot scores", False,
     "Paraphrase by Granite 3.3 2B drops log-perplexity from %s to %s and Binoculars from %s to %s, but not the trained classifiers (%s %s, %s %s)."
     % (f3(B[LP]["ID test"]["auroc"]), f3(B[LP]["Adversarial: paraphrase"]["auroc"]), f3(B[BI]["ID test"]["auroc"]), f3(B[BI]["Adversarial: paraphrase"]["auroc"]),
        TF, f3(B[TF]["Adversarial: paraphrase"]["auroc"]), DR, f3(B[DR]["Adversarial: paraphrase"]["auroc"]))),
    ("Attribution is much harder than detection", True,
     "Best six-way accuracy on the ID test is %s (%s), against %.3f chance; on the held-out domain all attributors fall to %s&ndash;%s. Only %s&ndash;%s of unseen OLMo 2 texts are called human, so it is recognised as AI but misattributed."
     % (f3(A[attr_best]["ID test"]["accuracy"]), e(attr_best), 1 / len(CLASSES), f3(ho_lo), f3(ho_hi), f3(olmo_h_lo), f3(olmo_h_hi))),
]
findings_html = "\n".join('<div class="f%s"><h4>%s</h4><p>%s</p></div>' % (" warn" if w else "", t, p) for t, w, p in F)

page = (open("docs/template.html").read()
        .replace("/*QUIZ*/", json.dumps(quiz)).replace("/*CLASSES*/", json.dumps(CLASSES + [HELDOUT_MODEL]))
        .replace("<!--STATS-->", stats_html).replace("<!--SETS-->", sets_html)
        .replace("<!--TABS-->", tabs_html).replace("<!--PANELS-->", panels_html)
        .replace("<!--FINDINGS-->", findings_html)
        .replace("<!--SAMPLES-->", samples_html).replace("/*SAMPLES*/", json.dumps(samples)).replace("/*DISPLAY*/", json.dumps(DISPLAY))
        .replace("<!--DEMOACC-->", f3(A["TF-IDF + LR"]["ID test"]["accuracy"])).replace("<!--DEMAUC-->", f3(B["TF-IDF + LR"]["ID test"]["auroc"]))
        .replace("<!--DEMOMB-->", "%.1f" % mb))
open("docs/index.html", "w").write(page)

# ---- images served from /docs ----
os.makedirs("docs/assets/charts", exist_ok=True)
shutil.copy2("assets/hero.png", "docs/assets/hero.png")
for fn in sorted(os.listdir("assets/charts")):
    if fn.endswith(".png"):
        shutil.copy2(os.path.join("assets/charts", fn), os.path.join("docs/assets/charts", fn))
print("quiz items", len(quiz), "| sets", len(SETS), "| demo samples", [(s["label"], s["domain"]) for s in samples])
