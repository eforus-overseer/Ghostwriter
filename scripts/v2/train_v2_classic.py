"""Train Stylometry + LR and TF-IDF + LR on Ghostwriter v2 main_v2 (5-way lab + binary),
and also train the AI-only 4-lab Name That LLM attribution models.
Saves predictions to results/v2/preds/ and TF-IDF pipeline params for demo export."""
import json, os, re, string, time, pickle
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from common_v2 import V2_CLASSES, NTL_CLASSES

def load(p): return [json.loads(l) for l in open(p)]

t0 = time.time()
main = load("data_v2/built/main_v2.jsonl")
ext = load("data_v2/built/external_v2.jsonl")
ntl = load("data_v2/built/ntl_attr.jsonl")

train = [r for r in main if r["split"] == "train"]
val = [r for r in main if r["split"] == "val"]
id_test = [r for r in main if r["split"] == "id_test"]
ntl_test = [r for r in ntl if r["split"] == "test"]
evalset = id_test + ext + ntl_test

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

def fit_lr(Xtr, ytr, Xva, yva, binary, c_grid=(0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)):
    best = None
    for C in c_grid:
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced" if binary else None)
        clf.fit(Xtr, ytr)
        if binary:
            s = roc_auc_score(yva, clf.predict_proba(Xva)[:, 1])
        else:
            s = f1_score(yva, clf.predict(Xva), average="macro")
        if best is None or s > best[0]:
            best = (s, C, clf)
    print(f"  best C={best[1]} val={'AUROC' if binary else 'macroF1'}={best[0]:.4f}", flush=True)
    return best[2], best[1], best[0]

os.makedirs("results/v2/preds", exist_ok=True)
os.makedirs("models/v2", exist_ok=True)

ytr_b = np.array([r["is_ai"] for r in train])
yva_b = np.array([r["is_ai"] for r in val])
ytr_m = np.array([V2_CLASSES.index(r["label"]) for r in train])
yva_m = np.array([V2_CLASSES.index(r["label"]) for r in val])

# 1. Stylometry + LR
print("=== Stylometry + LR ===", flush=True)
sc = StandardScaler()
Xtr_s = sc.fit_transform(np.array([stylo(r) for r in train]))
Xva_s = sc.transform(np.array([stylo(r) for r in val]))
Xev_s = sc.transform(np.array([stylo(r) for r in evalset]))
cb_s, Cb_s, sb_s = fit_lr(Xtr_s, ytr_b, Xva_s, yva_b, True)
cm_s, Cm_s, sm_s = fit_lr(Xtr_s, ytr_m, Xva_s, yva_m, False)
with open("results/v2/preds/stylo_lr.jsonl", "w") as f:
    for part, rows, X in (("val", val, Xva_s), ("eval", evalset, Xev_s)):
        pb = cb_s.predict_proba(X)[:, 1]; pm = cm_s.predict_proba(X)
        for r, a, b in zip(rows, pb, pm):
            f.write(json.dumps(dict(id=r["id"], part=part, p_ai=float(a), probs=[float(x) for x in b])) + "\n")
json.dump(dict(C_binary=Cb_s, val_auroc=sb_s, C_attr=Cm_s, val_macro_f1=sm_s),
          open("results/v2/preds/stylo_lr.params.json", "w"), indent=2)

# 2. TF-IDF + LR (char_wb 2-5 + word 1-2)
print("\n=== TF-IDF + LR ===", flush=True)
cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=120000, sublinear_tf=True)
wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, max_features=80000, sublinear_tf=True, lowercase=True)
T = lambda rs: [r["text"] for r in rs]
Xtr_t = hstack([cv.fit_transform(T(train)), wv.fit_transform(T(train))]).tocsr()
Xva_t = hstack([cv.transform(T(val)), wv.transform(T(val))]).tocsr()
Xev_t = hstack([cv.transform(T(evalset)), wv.transform(T(evalset))]).tocsr()
print(f"  TF-IDF shape: train={Xtr_t.shape}", flush=True)

cb_t, Cb_t, sb_t = fit_lr(Xtr_t, ytr_b, Xva_t, yva_b, True)
cm_t, Cm_t, sm_t = fit_lr(Xtr_t, ytr_m, Xva_t, yva_m, False)
with open("results/v2/preds/tfidf_lr.jsonl", "w") as f:
    for part, rows, X in (("val", val, Xva_t), ("eval", evalset, Xev_t)):
        pb = cb_t.predict_proba(X)[:, 1]; pm = cm_t.predict_proba(X)
        for r, a, b in zip(rows, pb, pm):
            f.write(json.dumps(dict(id=r["id"], part=part, p_ai=float(a), probs=[float(x) for x in b])) + "\n")
json.dump(dict(C_binary=Cb_t, val_auroc=sb_t, C_attr=Cm_t, val_macro_f1=sm_t,
               n_char_feats=len(cv.vocabulary_), n_word_feats=len(wv.vocabulary_)),
          open("results/v2/preds/tfidf_lr.params.json", "w"), indent=2)
with open("models/v2/tfidf_lr.pkl", "wb") as f:
    pickle.dump(dict(cv=cv, wv=wv, cb=cb_t, cm=cm_t, classes=V2_CLASSES), f)

# 3. Kaggle Name That LLM AI-only 4-lab attribution track (in-domain supervised upper bound)
print("\n=== NTL AI-only 4-lab Attribution (TF-IDF + LR & Stylo + LR) ===", flush=True)
ntl_tr = [r for r in ntl if r["split"] == "train"]
ntl_va = [r for r in ntl if r["split"] == "val"]
ntl_te = [r for r in ntl if r["split"] == "test"]
yn_tr = np.array([NTL_CLASSES.index(r["label"]) for r in ntl_tr])
yn_va = np.array([NTL_CLASSES.index(r["label"]) for r in ntl_va])
yn_te = np.array([NTL_CLASSES.index(r["label"]) for r in ntl_te])

# Stylo on NTL
sc_n = StandardScaler()
Xn_tr_s = sc_n.fit_transform(np.array([stylo(r) for r in ntl_tr]))
Xn_va_s = sc_n.transform(np.array([stylo(r) for r in ntl_va]))
Xn_te_s = sc_n.transform(np.array([stylo(r) for r in ntl_te]))
clf_ns, C_ns, _ = fit_lr(Xn_tr_s, yn_tr, Xn_va_s, yn_va, False)
p_ns = clf_ns.predict_proba(Xn_te_s)

# TF-IDF on NTL
cv_n = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=120000, sublinear_tf=True)
wv_n = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, max_features=80000, sublinear_tf=True, lowercase=True)
Xn_tr_t = hstack([cv_n.fit_transform(T(ntl_tr)), wv_n.fit_transform(T(ntl_tr))]).tocsr()
Xn_va_t = hstack([cv_n.transform(T(ntl_va)), wv_n.transform(T(ntl_va))]).tocsr()
Xn_te_t = hstack([cv_n.transform(T(ntl_te)), wv_n.transform(T(ntl_te))]).tocsr()
clf_nt, C_nt, _ = fit_lr(Xn_tr_t, yn_tr, Xn_va_t, yn_va, False)
p_nt = clf_nt.predict_proba(Xn_te_t)

with open("results/v2/preds/ntl_indomain.jsonl", "w") as f:
    for r, ps, pt in zip(ntl_te, p_ns, p_nt):
        f.write(json.dumps(dict(id=r["id"], label=r["label"], model=r["model"],
                                stylo_probs=[float(x) for x in ps],
                                tfidf_probs=[float(x) for x in pt])) + "\n")

print(f"  NTL in-domain Stylo acc={accuracy_score(yn_te, p_ns.argmax(1)):.4f} macroF1={f1_score(yn_te, p_ns.argmax(1), average='macro'):.4f}")
print(f"  NTL in-domain TF-IDF acc={accuracy_score(yn_te, p_nt.argmax(1)):.4f} macroF1={f1_score(yn_te, p_nt.argmax(1), average='macro'):.4f}")
print(f"Done classic models in {time.time() - t0:.1f}s", flush=True)
