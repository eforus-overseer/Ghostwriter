"""Fast in-domain AI-only 4-lab attribution on Kaggle Name That LLM 2026 (12k train / 2k val / 4k test)."""
import json, os, re, string, time
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score
from common_v2 import NTL_CLASSES

t0 = time.time()
ntl = [json.loads(l) for l in open("data_v2/built/ntl_attr.jsonl")]
tr = [r for r in ntl if r["split"] == "train"]
va = [r for r in ntl if r["split"] == "val"]
te = [r for r in ntl if r["split"] == "test"]
ytr = np.array([NTL_CLASSES.index(r["label"]) for r in tr])
yva = np.array([NTL_CLASSES.index(r["label"]) for r in va])
yte = np.array([NTL_CLASSES.index(r["label"]) for r in te])

STOP = set("the a an and or but of to in on at for with is are was were be been it this that as by from not".split())
def stylo(r):
    t = r["text"]; words = t.split(); n = max(len(words), 1)
    sents = [s for s in re.split(r"(?<=[.!?])\s+", t) if s]
    sl = np.array([len(s.split()) for s in sents]) if sents else np.array([n])
    lw = [w.lower().strip(string.punctuation) for w in words]
    uniq = set(lw); cnt = {}
    for w in lw: cnt[w] = cnt.get(w, 0) + 1
    f = [np.log(n), sl.mean(), sl.std(), np.mean([len(w) for w in words]) if words else 0, len(uniq) / n,
         sum(1 for v in cnt.values() if v == 1) / n, sum(w in STOP for w in lw) / n,
         sum(c.isupper() for c in t) / max(len(t), 1), sum(c.isdigit() for c in t) / max(len(t), 1)]
    for p in [",", ";", ":", "!", "?", '"', "'", "(", "-"]: f.append(t.count(p) / n)
    return f

sc = StandardScaler()
Xtr_s = sc.fit_transform(np.array([stylo(r) for r in tr]))
Xva_s = sc.transform(np.array([stylo(r) for r in va]))
Xte_s = sc.transform(np.array([stylo(r) for r in te]))
best_s = max(((f1_score(yva, clf.fit(Xtr_s, ytr).predict(Xva_s), average="macro"), C, clf)
              for C in (0.1, 1.0, 10.0) for clf in [LogisticRegression(C=C, max_iter=500)]), key=lambda x: x[0])
p_ns = best_s[2].predict_proba(Xte_s)

cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=4, max_features=55000, sublinear_tf=True)
wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=4, max_features=35000, sublinear_tf=True, lowercase=True)
T = lambda rs: [r["text"] for r in rs]
Xtr_t = hstack([cv.fit_transform(T(tr)), wv.fit_transform(T(tr))]).tocsr()
Xva_t = hstack([cv.transform(T(va)), wv.transform(T(va))]).tocsr()
Xte_t = hstack([cv.transform(T(te)), wv.transform(T(te))]).tocsr()
best_t = None
for C in (0.3, 1.0, 3.0, 10.0):
    clf = LogisticRegression(C=C, max_iter=400, solver="lbfgs")
    clf.fit(Xtr_t, ytr)
    s = f1_score(yva, clf.predict(Xva_t), average="macro")
    if best_t is None or s > best_t[0]: best_t = (s, C, clf)
p_nt = best_t[2].predict_proba(Xte_t)

with open("results/v2/preds/ntl_indomain.jsonl", "w") as f:
    for r, ps, pt in zip(te, p_ns, p_nt):
        f.write(json.dumps(dict(id=r["id"], label=r["label"], model=r["model"],
                                stylo_probs=[float(x) for x in ps],
                                tfidf_probs=[float(x) for x in pt])) + "\n")
print(f"NTL Stylo: C={best_s[1]} test acc={accuracy_score(yte, p_ns.argmax(1)):.4f} macroF1={f1_score(yte, p_ns.argmax(1), average='macro'):.4f}")
print(f"NTL TF-IDF: C={best_t[1]} test acc={accuracy_score(yte, p_nt.argmax(1)):.4f} macroF1={f1_score(yte, p_nt.argmax(1), average='macro'):.4f}")
print(f"Done in {time.time()-t0:.1f}s")
