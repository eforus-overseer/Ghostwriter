"""Build docs/index.html (GitHub Pages): a 'who wrote it?' quiz on held-out test texts plus the headline numbers."""
import json, random, os, html
from common import CLASSES, HELDOUT_MODEL

random.seed(11)
mt = [json.loads(l) for l in open("data/matched/matched.jsonl")]
M = json.load(open("results/metrics.json"))
preds = {}
for name, label in [("tfidf_lr", "TF-IDF + LR"), ("distilroberta_ft", "DistilRoBERTa"), ("stylo_lr", "Stylometry + LR")]:
    p = "results/preds/%s.jsonl" % name
    if os.path.exists(p):
        preds[label] = {r["id"]: r for r in map(json.loads, open(p)) if r["part"] == "eval"}
lm = {}
if os.path.exists("results/lm_scores.jsonl"):
    lm = {r["id"]: r for r in map(json.loads, open("results/lm_scores.jsonl"))}
binth = M["binary"].get("Binoculars (zero-shot)", {}).get("val_threshold")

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

rows = []
for det, B in M["binary"].items():
    rows.append("<tr><td>%s</td>%s</tr>" % (html.escape(det), "".join("<td>%.3f</td>" % B[s]["auroc"] for s in M["sets"])))
table = "<table><tr><th>detector</th>%s</tr>%s</table>" % ("".join("<th>%s</th>" % html.escape(s) for s in M["sets"]), "".join(rows))

page = open("docs/template.html").read().replace("/*QUIZ*/", json.dumps(quiz)).replace("<!--TABLE-->", table).replace("/*CLASSES*/", json.dumps(CLASSES + [HELDOUT_MODEL]))
open("docs/index.html", "w").write(page)
print("quiz items", len(quiz))
