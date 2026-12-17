"""Export a compact Ghostwriter v2 TF-IDF + LR model (<= 4.5 MB) for in-browser inference.
Writes:
  docs/assets/demo_model_v2.json
  docs/assets/demo_check_v2.json  (held-out frontier samples + exact Python reference outputs)
  results/v2/demo_export_v2_check.json
"""
import base64, json, os, re
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from common_v2 import V2_CLASSES

load = lambda p: [json.loads(l) for l in open(p)]
main = load("data_v2/built/main_v2.jsonl")
ext = load("data_v2/built/external_v2.jsonl")
train = [r for r in main if r["split"] == "train"]
val = [r for r in main if r["split"] == "val"]
id_test = [r for r in main if r["split"] == "id_test"]

# Compact vocabulary: 55k char_wb (2-5) + 30k word (1-2) = 85k features -> ~3.8 MB JSON!
cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=4, max_features=55000, sublinear_tf=True)
wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=4, max_features=30000, sublinear_tf=True, lowercase=True)
T = lambda rs: [r["text"] for r in rs]
Xtr = hstack([cv.fit_transform(T(train)), wv.fit_transform(T(train))]).tocsr()
Xva = hstack([cv.transform(T(val)), wv.transform(T(val))]).tocsr()
Xte = hstack([cv.transform(T(id_test)), wv.transform(T(id_test))]).tocsr()

P = json.load(open("results/v2/preds/tfidf_lr.params.json"))
cb = LogisticRegression(C=P["C_binary"], max_iter=1500, class_weight="balanced").fit(Xtr, [r["is_ai"] for r in train])
cm = LogisticRegression(C=P["C_attr"], max_iter=1500).fit(Xtr, [V2_CLASSES.index(r["label"]) for r in train])

# Pick binary threshold on val (macro-F1)
pva = cb.predict_proba(Xva)[:, 1]
yva = np.array([r["is_ai"] for r in val])
thr = float(max(((f1_score(yva, (pva >= t).astype(int), average="macro"), t) for t in np.unique(pva)), key=lambda x: x[0])[1])

NC = len(cv.vocabulary_)
names = list(cv.get_feature_names_out()) + list(wv.get_feature_names_out())
assert not any("\n" in n for n in names)
idf = np.concatenate([cv.idf_, wv.idf_])
wb, ib = cb.coef_[0], float(cb.intercept_[0])
wm, im = cm.coef_, cm.intercept_

def cols_b64(mat):
    return base64.b64encode(np.asarray(mat, dtype="<f4").tobytes()).decode("ascii")

model = dict(
    format="ghostwriter-tfidf-lr-v2",
    classes=V2_CLASSES,
    dtype="float32-le-base64",
    char=dict(min_n=2, max_n=5, lowercase=True, sublinear_tf=True, norm="l2", vocab="\n".join(names[:NC]), n=NC),
    word=dict(min_n=1, max_n=2, sublinear_tf=True, norm="l2", lowercase=True, token_pattern=wv.token_pattern,
              vocab="\n".join(names[NC:]), n=len(names) - NC),
    idf=cols_b64(idf),
    binary=dict(intercept=ib, threshold=thr, C=P["C_binary"], weights=cols_b64(wb)),
    attribution=dict(intercept=[float(x) for x in im], C=P["C_attr"], weights=[cols_b64(wm[k]) for k in range(len(V2_CLASSES))]),
)
os.makedirs("docs/assets", exist_ok=True)
json.dump(model, open("docs/assets/demo_model_v2.json", "w"), ensure_ascii=False, separators=(",", ":"))

# Verify export parity in Python
def dec_col(b64): return np.frombuffer(base64.b64decode(b64), dtype="<f4").astype(np.float64)
IDF = dec_col(model["idf"]); WB = dec_col(model["binary"]["weights"])
WM = np.array([dec_col(c) for c in model["attribution"]["weights"]])
IDX_C = {g: i for i, g in enumerate(names[:NC])}
IDX_W = {g: NC + i for i, g in enumerate(names[NC:])}

def score_export(text):
    def tf(counts, idx):
        v = {idx[g]: (1 + np.log(c)) * IDF[idx[g]] for g, c in counts.items() if g in idx}
        nrm = np.sqrt(sum(x * x for x in v.values())) or 1.0
        return {j: x / nrm for j, x in v.items()}
    cc = {}
    for w in re.sub(r"\s\s+", " ", text.lower()).split():
        w = " " + w + " "
        for n in range(2, 6):
            off = 0
            g = w[off:off + n]; cc[g] = cc.get(g, 0) + 1
            while off + n < len(w):
                off += 1; g = w[off:off + n]; cc[g] = cc.get(g, 0) + 1
            if off == 0: break
    toks = re.findall(wv.token_pattern, text.lower())
    wc = {}
    for g in toks + [toks[i] + " " + toks[i + 1] for i in range(len(toks) - 1)]:
        wc[g] = wc.get(g, 0) + 1
    vec = list(tf(cc, IDX_C).items()) + list(tf(wc, IDX_W).items())
    zb = ib + sum(x * WB[j] for j, x in vec)
    zm = np.array([im[k] + sum(x * WM[k][j] for j, x in vec) for k in range(len(V2_CLASSES))])
    e = np.exp(zm - zm.max())
    return float(1 / (1 + np.exp(-zb))), (e / e.sum()).tolist()

pb = cb.predict_proba(Xte)[:, 1]; pm = cm.predict_proba(Xte)
ex = [score_export(r["text"]) for r in id_test]
eb = np.array([a for a, _ in ex]); em = np.array([b for _, b in ex])
yte = np.array([r["is_ai"] for r in id_test])
ym = np.array([V2_CLASSES.index(r["label"]) for r in id_test])

report = dict(
    n_features=len(names),
    bytes=os.path.getsize("docs/assets/demo_model_v2.json"),
    id_test_n=len(id_test),
    auroc_compact_sklearn=round(float(roc_auc_score(yte, pb)), 4),
    auroc_compact_export=round(float(roc_auc_score(yte, eb)), 4),
    attr_acc_compact_sklearn=round(float(accuracy_score(ym, pm.argmax(1))), 4),
    attr_acc_compact_export=round(float(accuracy_score(ym, em.argmax(1))), 4),
    max_abs_p_ai_diff=float(np.max(np.abs(eb - pb))),
    max_abs_prob_diff=float(np.max(np.abs(em - pm))),
    binary_flips=int(np.sum((pb >= thr) != (eb >= thr))),
    attr_flips=int(np.sum(pm.argmax(1) != em.argmax(1))),
)
json.dump(report, open("results/v2/demo_export_v2_check.json", "w"), indent=2)
print(json.dumps(report, indent=2))

# Build held-out frontier demo samples for the interactive browser demo!
# 7 real held-out samples: Human, OpenAI (GPT-5.2), Anthropic (Claude Opus 5), Anthropic (Claude Sonnet 4.5),
# Google (Gemini 3 Pro), Open (Llama-3.3-70B), Open (gpt-oss-120b)
def pick_sample(split_name, model_substr, idx=0):
    cands = [r for r in ext if r["split"] == split_name and model_substr in r["model"]]
    return cands[min(idx, len(cands) - 1)]

picks = [
    ("Human (Wikipedia)", "human", pick_sample("textsight_honest", "human", 3)),
    ("OpenAI (GPT-5.2)", "openai", pick_sample("coai_benchmark", "gpt-5.2", 5)),
    ("Anthropic (Claude Opus 5)", "anthropic", pick_sample("textsight_honest", "claude-opus-5", 2)),
    ("Anthropic (Claude Sonnet 4.5)", "anthropic", pick_sample("coai_benchmark", "claude-sonnet-4.5", 4)),
    ("Google (Gemini 3 Pro)", "google", pick_sample("coai_benchmark", "gemini-3-pro", 3)),
    ("Open (Llama-3.3-70B)", "open_models", pick_sample("editlens_llama", "Llama-3.3-70B", 7)),
    ("Open (gpt-oss-120b)", "open_models", pick_sample("textsight_honest", "gpt-oss-120b", 1)),
]
checks = []
for display, lab, r in picks:
    pb_, pm_ = score_export(r["text"])
    checks.append(dict(
        id=r["id"], display=display, label=lab, model=r["model"], source=r["split"],
        text=r["text"], p_ai=pb_, probs=pm_
    ))
json.dump(checks, open("docs/assets/demo_check_v2.json", "w"), ensure_ascii=False, indent=1)
print("Wrote docs/assets/demo_check_v2.json with", len(checks), "frontier samples")
