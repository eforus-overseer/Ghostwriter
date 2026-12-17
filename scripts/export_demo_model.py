"""Export the TF-IDF + LR detectors (scripts/classic.py) for in-browser inference.

Refits the char_wb 2-5 + word 1-2 TF-IDF vectorisers and both logistic regressions (binary and
6-way attribution) on the train split with the C values in results/preds/tfidf_lr.params.json,
checks that the refit reproduces results/preds/tfidf_lr.jsonl, and writes docs/assets/demo_model.json
(full vocabulary, weights rounded) plus docs/assets/demo_check.json (reference outputs for a JS check).
"""
import base64, json, os, sys
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from common import CLASSES, normalize

DEC = 4
load = lambda p: [json.loads(l) for l in open(p)]
mt = load("data/matched/matched.jsonl")
train = [r for r in mt if r["split"] == "train"]
P = json.load(open("results/preds/tfidf_lr.params.json"))
M = json.load(open("results/metrics.json"))
thr = M["binary"]["TF-IDF + LR"]["val_threshold"]

cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, max_features=200000, sublinear_tf=True)
wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True, lowercase=True)
T = lambda rs: [r["text"] for r in rs]
X = hstack([cv.fit_transform(T(train)), wv.fit_transform(T(train))]).tocsr()
cb = LogisticRegression(C=P["C_binary"], max_iter=3000, class_weight="balanced").fit(X, [r["is_ai"] for r in train])
cm = LogisticRegression(C=P["C_attr"], max_iter=3000).fit(X, [CLASSES.index(r["label"]) for r in train])
assert list(cm.classes_) == list(range(len(CLASSES))) and list(cb.classes_) == [0, 1]
NC = len(cv.vocabulary_)

names = list(cv.get_feature_names_out()) + list(wv.get_feature_names_out())
idf = np.concatenate([cv.idf_, wv.idf_])
wb, ib = cb.coef_[0], float(cb.intercept_[0])
wm, im = cm.coef_, cm.intercept_
def cols_b64(mat):
    a = np.asarray(mat, dtype="<f4")
    return base64.b64encode(a.tobytes()).decode("ascii")
# vocabulary as one string per block (features never contain a newline); values as base64 float32,
# one column each: idf, binary weight, then one attribution weight per class
model = dict(
    format="ghostwriter-tfidf-lr-v1",
    classes=CLASSES, dtype="float32-le-base64",
    char=dict(min_n=2, max_n=5, lowercase=True, sublinear_tf=True, norm="l2", vocab="\n".join(names[:NC]), n=NC),
    word=dict(min_n=1, max_n=2, sublinear_tf=True, norm="l2", lowercase=True, token_pattern=wv.token_pattern,
              vocab="\n".join(names[NC:]), n=len(names) - NC),
    idf=cols_b64(idf),
    binary=dict(intercept=ib, threshold=thr, C=P["C_binary"], weights=cols_b64(wb)),
    attribution=dict(intercept=[float(x) for x in im], C=P["C_attr"], weights=[cols_b64(wm[k]) for k in range(len(CLASSES))]),
)
assert not any("\n" in n for n in names)
os.makedirs("docs/assets", exist_ok=True)
json.dump(model, open("docs/assets/demo_model.json", "w"), ensure_ascii=False, separators=(",", ":"))

# ---- reference: what the JS does, in Python, from the exported (float32) values ----
def dec_col(b64):
    return np.frombuffer(base64.b64decode(b64), dtype="<f4").astype(np.float64)
IDF = dec_col(model["idf"]); WB = dec_col(model["binary"]["weights"])
WM = np.array([dec_col(c) for c in model["attribution"]["weights"]])
IDX_C = {g: i for i, g in enumerate(names[:NC])}
IDX_W = {g: NC + i for i, g in enumerate(names[NC:])}
import re
def score_export(text):
    t = text  # dataset texts are already normalised; the page normalises raw user input first
    def tf(counts, idx):
        v = {idx[g]: (1 + np.log(c)) * IDF[idx[g]] for g, c in counts.items() if g in idx}
        nrm = np.sqrt(sum(x * x for x in v.values())) or 1.0
        return {j: x / nrm for j, x in v.items()}
    cc = {}
    for w in re.sub(r"\s\s+", " ", t.lower()).split():  # char_wb lowercases by default
        w = " " + w + " "
        for n in range(2, 6):
            off = 0
            g = w[off:off + n]; cc[g] = cc.get(g, 0) + 1
            while off + n < len(w):
                off += 1; g = w[off:off + n]; cc[g] = cc.get(g, 0) + 1
            if off == 0:
                break
    toks = re.findall(wv.token_pattern, t.lower())
    wc = {}
    for g in toks + [toks[i] + " " + toks[i + 1] for i in range(len(toks) - 1)]:
        wc[g] = wc.get(g, 0) + 1
    vec = list(tf(cc, IDX_C).items()) + list(tf(wc, IDX_W).items())
    zb = ib + sum(x * WB[j] for j, x in vec)
    zm = np.array([im[k] + sum(x * WM[k][j] for j, x in vec) for k in range(len(CLASSES))])
    e = np.exp(zm - zm.max())
    return 1 / (1 + np.exp(-zb)), e / e.sum()

stored = {r["id"]: r for r in load("results/preds/tfidf_lr.jsonl")}
report = {}
for sname, rows in [("ID test", [r for r in mt if r["split"] == "test"]),
                    ("Held-out domain (qa)", [r for r in mt if r["split"] == "test_domain"])]:
    Xe = hstack([cv.transform(T(rows)), wv.transform(T(rows))]).tocsr()
    pb = cb.predict_proba(Xe)[:, 1]; pm = cm.predict_proba(Xe)
    y = np.array([r["is_ai"] for r in rows]); ym = np.array([CLASSES.index(r["label"]) for r in rows])
    d_st = max(abs(pb[i] - stored[r["id"]]["p_ai"]) for i, r in enumerate(rows))
    ex = [score_export(r["text"]) for r in rows]
    eb = np.array([a for a, _ in ex]); em = np.array([b for _, b in ex])
    report[sname] = dict(
        n=len(rows),
        refit_vs_stored_max_abs_diff=float(d_st),
        auroc_sklearn=float(roc_auc_score(y, pb)), auroc_export=float(roc_auc_score(y, eb)),
        binary_acc_at_thr_sklearn=float(np.mean((pb >= thr) == y)), binary_acc_at_thr_export=float(np.mean((eb >= thr) == y)),
        attr_acc_sklearn=float(accuracy_score(ym, pm.argmax(1))), attr_acc_export=float(accuracy_score(ym, em.argmax(1))),
        export_vs_sklearn_max_abs_p_ai=float(np.max(np.abs(eb - pb))),
        export_vs_sklearn_max_abs_attr_prob=float(np.max(np.abs(em - pm))),
        binary_label_flips=int(np.sum((pb >= thr) != (eb >= thr))), attr_label_flips=int(np.sum(pm.argmax(1) != em.argmax(1))),
    )
print(json.dumps(report, indent=1))
print("demo_model.json bytes:", os.path.getsize("docs/assets/demo_model.json"), "features:", len(names))

# JS check samples: one per class from the ID test + one unseen OLMo 2 text
rng = np.random.RandomState(5)
checks = []
test = [r for r in mt if r["split"] == "test"]
for c in CLASSES:
    cand = [r for r in test if r["label"] == c]
    checks.append(cand[rng.randint(len(cand))])
ho = [r for r in mt if r["split"] == "test_model"]
checks.append(ho[rng.randint(len(ho))])
out = []
for r in checks:
    pb_, pm_ = score_export(r["text"])
    out.append(dict(id=r["id"], label=r["label"], text=r["text"], p_ai=float(pb_), probs=[float(x) for x in pm_],
                    stored_p_ai=stored[r["id"]]["p_ai"], stored_probs=stored[r["id"]]["probs"]))
json.dump(out, open("docs/assets/demo_check.json", "w"), ensure_ascii=False, indent=1)
json.dump(report, open("results/demo_export_check.json", "w"), indent=1)
