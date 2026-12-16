"""Feature-based detectors trained on the TRAIN split only (C picked on VAL):
  tfidf_lr  : char 2-5 (word-boundary) + word 1-2 TF-IDF -> logistic regression
  stylo_lr  : 18 hand-crafted stylometric features -> logistic regression
  lmfeat_lr : the 6 zero-shot LM scores (Falcon3-1B pair) -> logistic regression
Each method is fit twice: binary (human vs AI, class-balanced) and attribution (human + 5 seen generators)."""
import json, re, os, sys, string
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score
from common import CLASSES

def load(p): return [json.loads(l) for l in open(p)]
matched = load("data/matched/matched.jsonl")
adv = load("data/matched/adversarial.jsonl") if os.path.exists("data/matched/adversarial.jsonl") else []
ext = load("data/external/external_eval.jsonl")
for r in ext: r["is_ai"] = int(r["label"] == "ai")
train = [r for r in matched if r["split"] == "train"]
val = [r for r in matched if r["split"] == "val"]
evalset = [r for r in matched if r["split"] not in ("train",)] + adv + ext
lm = {}
if os.path.exists("results/lm_scores.jsonl"):
    for l in open("results/lm_scores.jsonl"):
        r = json.loads(l); lm[r["id"]] = r

STOP = set("the a an and or but of to in on at for with is are was were be been it this that as by from not".split())
def stylo(r):
    t = r["text"]
    words = t.split(); n = max(len(words), 1)
    sents = [s for s in re.split(r"(?<=[.!?])\s+", t) if s]
    sl = np.array([len(s.split()) for s in sents]) if sents else np.array([n])
    lw = [w.lower().strip(string.punctuation) for w in words]
    uniq = set(lw); cnt = {}
    for w in lw: cnt[w] = cnt.get(w, 0) + 1
    f = [np.log(n), sl.mean(), sl.std(), np.mean([len(w) for w in words]) if words else 0, len(uniq) / n,
         sum(1 for v in cnt.values() if v == 1) / n, sum(w in STOP for w in lw) / n,
         sum(c.isupper() for c in t) / max(len(t), 1), sum(c.isdigit() for c in t) / max(len(t), 1)]
    for p in [",", ";", ":", "!", "?", '"', "'", "(", "-"]:
        f.append(t.count(p) / n)
    return f

LMKEYS = ["logppl_obs", "logppl_perf", "xppl", "binoculars", "logrank_obs", "entropy_obs"]
def lmf(r): s = lm[r["id"]]; return [s[k] for k in LMKEYS]

def fit_lr(Xtr, ytr, Xva, yva, binary):
    best = None
    for C in [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]:
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced" if binary else None)
        clf.fit(Xtr, ytr)
        if binary:
            s = roc_auc_score(yva, clf.predict_proba(Xva)[:, 1])
        else:
            s = f1_score(yva, clf.predict(Xva), average="macro")
        if best is None or s > best[0]: best = (s, C, clf)
    print(f"  best C={best[1]} val={'AUROC' if binary else 'macroF1'} {best[0]:.4f}", flush=True)
    return best[2], best[1]

def run(name, featurize):
    print(name, flush=True)
    Xtr, Xva, Xev = featurize(train, val, evalset)
    ytr_b = np.array([r["is_ai"] for r in train]); yva_b = np.array([r["is_ai"] for r in val])
    ytr_m = np.array([CLASSES.index(r["label"]) for r in train]); yva_m = np.array([CLASSES.index(r["label"]) for r in val])
    cb, Cb = fit_lr(Xtr, ytr_b, Xva, yva_b, True)
    cm, Cm = fit_lr(Xtr, ytr_m, Xva, yva_m, False)
    os.makedirs("results/preds", exist_ok=True)
    with open(f"results/preds/{name}.jsonl", "w") as f:
        for part, X in (("val", Xva), ("eval", Xev)):
            rows = val if part == "val" else evalset
            pb = cb.predict_proba(X)[:, 1]; pm = cm.predict_proba(X)
            for r, a, b in zip(rows, pb, pm):
                f.write(json.dumps(dict(id=r["id"], part=part, p_ai=float(a), probs=[float(x) for x in b])) + "\n")
    json.dump(dict(C_binary=Cb, C_attr=Cm), open(f"results/preds/{name}.params.json", "w"))

def tfidf_feats(tr, va, ev):
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, max_features=200000, sublinear_tf=True)
    wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True, lowercase=True)
    T = lambda rs: [r["text"] for r in rs]
    Xtr = hstack([cv.fit_transform(T(tr)), wv.fit_transform(T(tr))]).tocsr()
    f = lambda rs: hstack([cv.transform(T(rs)), wv.transform(T(rs))]).tocsr()
    return Xtr, f(va), f(ev)

def dense_feats(fn):
    def g(tr, va, ev):
        sc = StandardScaler(); Xtr = sc.fit_transform(np.array([fn(r) for r in tr]))
        return Xtr, sc.transform(np.array([fn(r) for r in va])), sc.transform(np.array([fn(r) for r in ev]))
    return g

methods = sys.argv[1:] or ["tfidf_lr", "stylo_lr", "lmfeat_lr"]
if "tfidf_lr" in methods: run("tfidf_lr", tfidf_feats)
if "stylo_lr" in methods: run("stylo_lr", dense_feats(stylo))
if "lmfeat_lr" in methods and lm: run("lmfeat_lr", dense_feats(lmf))
