"""Build clean, balanced, leak-free Ghostwriter v2 datasets.
Writes:
  data_v2/built/main_v2.jsonl       (train, val, id_test — 5 classes: human, openai, anthropic, google, open_models)
  data_v2/built/external_v2.jsonl   (strictly held-out external sets: TextSight 2026, CoAI bench, EditLens Enron/Llama/Edited, MAGE, RAID, v1 ID test)
  data_v2/built/ntl_attr.jsonl      (AI-only 2026 frontier 4-lab attribution track from Kaggle Name That LLM open pool)
  results/v2/dataset_summary.json   (exact counts, domain x class matrix, dedup stats)
"""
import json, os, random, collections
import numpy as np
import pandas as pd
from common_v2 import V2_CLASSES, NTL_CLASSES, normalize_v2, truncate_words, text_hash

SEED = 42
MAX_WORDS = 250
MIN_WORDS = 25
rng = random.Random(SEED)

def clean(t):
    t = truncate_words(normalize_v2(t), MAX_WORDS)
    return t if len(t.split()) >= MIN_WORDS else ""

def sample_balanced(df, col, n, rng_obj):
    """Stratified sample up to n rows balanced across df[col]."""
    groups = [g for _, g in df.groupby(col)]
    rng_obj.shuffle(groups)
    per = max(1, n // max(len(groups), 1))
    picked = []
    rem = []
    for g in groups:
        idxs = list(g.index)
        rng_obj.shuffle(idxs)
        picked.extend(idxs[:per])
        rem.extend(idxs[per:])
    if len(picked) < n and rem:
        rng_obj.shuffle(rem)
        picked.extend(rem[: n - len(picked)])
    return df.loc[picked[:n]]

def dedup_rows(rows, seen_hashes):
    out = []
    for r in rows:
        h = text_hash(r["text"])
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        r["hash"] = h
        out.append(r)
    return out

# ---------------------------------------------------------------------------
# 1. Load STRICTLY HELD-OUT external sets FIRST so we reserve their hashes!
#    (Guarantees zero text overlap between any external test and train/val!)
# ---------------------------------------------------------------------------
ext_rows = []
reserved_ext_hashes = set()

def add_ext(rows, split_name):
    added = 0
    for i, r in enumerate(rows):
        t = clean(r["text"])
        if not t:
            continue
        h = text_hash(t)
        reserved_ext_hashes.add(h)
        rec = dict(r)
        rec["text"] = t
        rec["split"] = split_name
        rec["hash"] = h
        if "id" not in rec:
            rec["id"] = f"{split_name}_{i}"
        ext_rows.append(rec)
        added += 1
    print(f"  ext [{split_name}]: {added} rows", flush=True)

# 1a. TextSight 2026
ts_wiki = [json.loads(l) for l in open("data_v2/textsight/human_wikipedia_pre2022.jsonl")]
ts_pmc = [json.loads(l) for l in open("data_v2/textsight/human_pmc_ccby_nonanglophone.jsonl")]
ts_lit = [json.loads(l) for l in open("data_v2/textsight/human_literature_publicdomain.jsonl")]
ts_ai = [json.loads(l) for l in open("data_v2/textsight/ai_generated_2026-09-29.jsonl")]

TS_LAB = {
    "claude-opus-5": "anthropic",
    "claude-haiku-4-5": "anthropic",
    "gpt-4.1": "openai",
    "gpt-oss-120b": "open_models",
    "qwen-3.8-27b": "open_models",
}
ts_honest = []
for r in ts_wiki:
    ts_honest.append(dict(id=f"ts_{r['id']}", text=r["text"], is_ai=0, label="human", model="human", domain="wikipedia", source="textsight"))
for r in ts_pmc:
    ts_honest.append(dict(id=f"ts_{r['id']}", text=r["text"], is_ai=0, label="human", model="human", domain="pmc", source="textsight"))
for r in ts_ai:
    m = r["source"]
    ts_honest.append(dict(id=f"ts_{r['id']}", text=r["text"], is_ai=1, label=TS_LAB.get(m, "open_models"), model=m, domain=r.get("genre", "ai"), source="textsight"))
add_ext(ts_honest, "textsight_honest")

ts_lit_rows = [dict(id=f"ts_{r['id']}", text=r["text"], is_ai=0, label="human", model="human", domain="literature", source="textsight") for r in ts_lit]
add_ext(ts_lit_rows, "textsight_lit")

# 1b. CoAI Frontier Benchmark (1,190 rows: Claude Opus 4.5, Sonnet 4.5, Gemini 3 Pro, GPT-5.2)
COAI_BENCH_LAB = {
    "human": "human",
    "anthropic/claude-opus-4.5": "anthropic",
    "anthropic/claude-sonnet-4.5": "anthropic",
    "google/gemini-3-pro-preview": "google",
    "openai/gpt-5.2-chat": "openai",
}
cb = pd.read_parquet("v2_frontier/misc/coai_bench.parquet")
cb_rows = [
    dict(id=f"coai_bench_{i}", text=r["text"], is_ai=int(r["label"]), label=COAI_BENCH_LAB[r["model"]],
         model=r["model"], domain="arxiv", source="coai_bench")
    for i, r in cb.iterrows()
]
add_ext(cb_rows, "coai_benchmark")

# 1c. EditLens held-out Enron email domain (human_written + ai_generated, excluding Llama so lab attribution is clean 4-way)
EL_LAB = {
    "human": "human",
    "gpt-4.1-2025-04-14": "openai",
    "claude-sonnet-4-20250514": "anthropic",
    "gemini-2.5-flash": "google",
    "meta-llama/Llama-3.3-70B-Instruct-Turbo": "open_models",
}
enron = pd.read_parquet("v2_frontier/misc/editlens_test_enron.parquet")
enron = enron[enron["text_type"].isin(["human_written", "ai_generated"])]
enron_h = enron[enron["model"] == "human"].sample(n=min(1000, (enron["model"] == "human").sum()), random_state=SEED)
enron_a = enron[enron["model"] != "human"].sample(n=min(1000, (enron["model"] != "human").sum()), random_state=SEED)
enron_df = pd.concat([enron_h, enron_a])
add_ext([
    dict(id=f"el_enron_{r['text_id']}", text=r["text"], is_ai=int(r["model"] != "human"),
         label=EL_LAB[r["model"]], model=r["model"], domain="enron_email", source="editlens_enron")
    for _, r in enron_df.iterrows()
], "editlens_enron")

# 1d. EditLens held-out unseen model family: Llama-3.3-70B
ell = pd.read_parquet("v2_frontier/misc/editlens_test_llama.parquet")
ell = ell[ell["text_type"].isin(["human_written", "ai_generated"])]
ell_h = sample_balanced(ell[ell["model"] == "human"], "source", 1000, random.Random(SEED))
ell_a = sample_balanced(ell[ell["model"] != "human"], "source", 1000, random.Random(SEED + 1))
add_ext([
    dict(id=f"el_llama_{r['text_id']}", text=r["text"], is_ai=int(r["model"] != "human"),
         label=EL_LAB[r["model"]], model=r["model"], domain=r["source"], source="editlens_llama")
    for _, r in pd.concat([ell_h, ell_a]).iterrows()
], "editlens_llama")

# 1e. EditLens AI-edited robustness panel (from editlens_test ai_edited + human_written)
elt_raw = pd.read_parquet("v2_frontier/misc/editlens_test.parquet")
elt_ed_h = sample_balanced(elt_raw[elt_raw["text_type"] == "human_written"], "source", 800, random.Random(SEED + 2))
elt_ed_a = sample_balanced(elt_raw[elt_raw["text_type"] == "ai_edited"], "model", 800, random.Random(SEED + 3))
add_ext([
    dict(id=f"el_edited_{r['text_id']}", text=r["text"], is_ai=int(r["model"] != "human"),
         label=EL_LAB[r["model"]], model=r["model"], domain=r["source"], source="editlens_edited")
    for _, r in pd.concat([elt_ed_h, elt_ed_a]).iterrows()
], "editlens_edited")

# 1f. v1 External Benchmarks (MAGE + RAID — all 3,293 rows!)
v1_ext = [json.loads(l) for l in open("data/external/external_eval.jsonl")]
by_sp = collections.defaultdict(list)
for r in v1_ext:
    by_sp[r["split"]].append(dict(
        id=r["id"], text=r["text"], is_ai=int(r["label"] == "ai"),
        label="human" if r["label"] == "human" else "ai",
        model=r.get("model", r["label"]), domain=r.get("domain", "ext"), source=r["split"]
    ))
for sp, rs in by_sp.items():
    add_ext(rs, sp)

# 1g. v1 ID Test (small open models)
v1_matched = [json.loads(l) for l in open("data/matched/matched.jsonl")]
v1_id_test = [
    dict(id=f"v1test_{r['id']}", text=r["text"], is_ai=int(r["is_ai"]),
         label="human" if r["label"] == "human" else "open_models",
         model=r["model"], domain=r["domain"], source="v1_matched")
    for r in v1_matched if r["split"] == "test"
]
add_ext(v1_id_test, "v1_id_test")

# ---------------------------------------------------------------------------
# 2. Build Main v2 Matched Multi-Lab Dataset (train / val / id_test)
#    Strictly disjoint from external sets and split by source document!
# ---------------------------------------------------------------------------
print("\nBuilding main_v2 (train / val / id_test)...", flush=True)
main_seen = set(reserved_ext_hashes)

def prep_editlens(path, split_name, quotas, seed_off):
    df = pd.read_parquet(path)
    df = df[df["text_type"].isin(["human_written", "ai_generated"])].copy()
    df = df[df["model"].isin(["human", "gpt-4.1-2025-04-14", "claude-sonnet-4-20250514", "gemini-2.5-flash"])].copy()
    df["clean_text"] = df["text"].map(clean)
    df = df[df["clean_text"] != ""].copy()
    df["h"] = df["clean_text"].map(text_hash)
    df = df[~df["h"].isin(main_seen)].drop_duplicates("h")
    rows = []
    for idx_m, (m, q) in enumerate(quotas.items()):
        sub = df[df["model"] == m]
        samp = sample_balanced(sub, "source", min(q, len(sub)), random.Random(SEED + seed_off + idx_m))
        for _, r in samp.iterrows():
            rows.append(dict(
                id=f"el_{split_name}_{r['text_id']}", text=r["clean_text"],
                is_ai=int(m != "human"), label=EL_LAB[m], model=m,
                domain=r["source"], source="editlens", split=split_name
            ))
    return dedup_rows(rows, main_seen)

COAI_LAB = {
    "human": "human",
    "openai/gpt-5-nano": "openai",
    "anthropic/claude-haiku-4.5": "anthropic",
    "google/gemini-3-flash-preview": "google",
    "gpt-oss-120b": "open_models",
}
co_tr_all = pd.read_parquet("v2_frontier/misc/coai_train.parquet")
co_tr_all = co_tr_all[co_tr_all["model"].isin(COAI_LAB.keys())].copy()
co_tr_all["clean_text"] = co_tr_all["text"].map(clean)
co_tr_all = co_tr_all[co_tr_all["clean_text"] != ""].copy()
co_tr_all["h"] = co_tr_all["clean_text"].map(text_hash)
co_tr_all = co_tr_all[~co_tr_all["h"].isin(main_seen)].drop_duplicates("h")

co_te_all = pd.read_parquet("v2_frontier/misc/coai_test.parquet")
co_te_all = co_te_all[co_te_all["model"].isin(COAI_LAB.keys())].copy()
co_te_all["clean_text"] = co_te_all["text"].map(clean)
co_te_all = co_te_all[co_te_all["clean_text"] != ""].copy()
co_te_all["h"] = co_te_all["clean_text"].map(text_hash)
co_te_all = co_te_all[~co_te_all["h"].isin(main_seen)].drop_duplicates("h")

def sample_coai(df, split_name, quotas, seed_off):
    rows = []
    for idx_m, (m, q) in enumerate(quotas.items()):
        sub = df[(df["model"] == m) & (~df["h"].isin(main_seen))]
        samp = sub.sample(n=min(q, len(sub)), random_state=SEED + seed_off + idx_m)
        for i, r in samp.iterrows():
            rows.append(dict(
                id=f"coai_{split_name}_{i}", text=r["clean_text"],
                is_ai=int(m != "human"), label=COAI_LAB[m], model=m,
                domain="arxiv", source="coai", split=split_name
            ))
    return dedup_rows(rows, main_seen)

# DetectRL-X English (clean domains: Wiki + Academic only — no News prompt leak or SEO spam)
print("  loading DetectRL-X English (Wiki + Academic)...", flush=True)
drx_raw = json.load(open("v2_frontier/misc/detectrlx_general.json"))
DRX_LAB = {
    "gpt-4o": "openai",
    "gemini-2.5-flash": "google",
    "deepseek-v3": "open_models",
    "qwen-max": "open_models",
}
drx_tr_pairs = [r for r in drx_raw if r.get("lang") == "english" and r.get("domain") in ("Wiki", "Academic") and r.get("split") == "train"]
drx_te_pairs = [r for r in drx_raw if r.get("lang") == "english" and r.get("domain") in ("Wiki", "Academic") and r.get("split") == "test"]
del drx_raw

# Group DetectRL-X train pairs by human text hash so train & val never share a source document!
drx_by_h = collections.defaultdict(list)
for r in drx_tr_pairs:
    drx_by_h[text_hash(normalize_v2(r["human_written_text"]))].append(r)
h_keys = list(drx_by_h.keys())
random.Random(SEED + 77).shuffle(h_keys)
val_cut = int(0.18 * len(h_keys))
drx_val_pairs = [r for k in h_keys[:val_cut] for r in drx_by_h[k]]
drx_trn_pairs = [r for k in h_keys[val_cut:] for r in drx_by_h[k]]

def sample_drx(pairs, split_name, q_human, q_models, seed_off):
    rows = []
    # Humans (balanced Wiki / Academic)
    h_df = pd.DataFrame([
        dict(text=clean(r["human_written_text"]), domain=r["domain"].lower(), idx=i)
        for i, r in enumerate(pairs)
    ])
    h_df = h_df[h_df["text"] != ""].copy()
    h_df["h"] = h_df["text"].map(text_hash)
    h_df = h_df[~h_df["h"].isin(main_seen)].drop_duplicates("h")
    hs = sample_balanced(h_df, "domain", min(q_human, len(h_df)), random.Random(SEED + seed_off))
    for _, r in hs.iterrows():
        rows.append(dict(
            id=f"drx_{split_name}_h_{r['idx']}", text=r["text"],
            is_ai=0, label="human", model="human",
            domain=r["domain"], source="detectrlx", split=split_name
        ))
    # AI models
    a_df = pd.DataFrame([
        dict(text=clean(r["llm_generated_text"]), domain=r["domain"].lower(), model=r["model"], idx=i)
        for i, r in enumerate(pairs)
    ])
    a_df = a_df[a_df["text"] != ""].copy()
    a_df["h"] = a_df["text"].map(text_hash)
    a_df = a_df[~a_df["h"].isin(main_seen)].drop_duplicates("h")
    for idx_m, (m, q) in enumerate(q_models.items()):
        sub = a_df[a_df["model"] == m]
        samp = sample_balanced(sub, "domain", min(q, len(sub)), random.Random(SEED + seed_off + 10 + idx_m))
        for _, r in samp.iterrows():
            rows.append(dict(
                id=f"drx_{split_name}_{m}_{r['idx']}", text=r["text"],
                is_ai=1, label=DRX_LAB[m], model=m,
                domain=r["domain"], source="detectrlx", split=split_name
            ))
    return dedup_rows(rows, main_seen)

# v1 Matched Small Open Models (train -> train, val -> val only; v1 test is in external_v2!)
def sample_v1(v1_split, out_split, q_human, q_open, seed_off):
    rs = [r for r in v1_matched if r["split"] == v1_split]
    h_rs = [r for r in rs if r["label"] == "human"]
    a_rs = [r for r in rs if r["label"] != "human"]
    random.Random(SEED + seed_off).shuffle(h_rs)
    random.Random(SEED + seed_off + 1).shuffle(a_rs)
    rows = []
    for r in h_rs[:q_human]:
        t = clean(r["text"])
        if t:
            rows.append(dict(id=f"v1_{out_split}_{r['id']}", text=t, is_ai=0, label="human",
                             model="human", domain=r["domain"], source="v1_matched", split=out_split))
    for r in a_rs[:q_open]:
        t = clean(r["text"])
        if t:
            rows.append(dict(id=f"v1_{out_split}_{r['id']}", text=t, is_ai=1, label="open_models",
                             model=r["model"], domain=r["domain"], source="v1_matched", split=out_split))
    return dedup_rows(rows, main_seen)

# Assemble TRAIN (2,500 per class = 12,500 total)
train_rows = []
train_rows += prep_editlens("v2_frontier/misc/editlens_train.parquet", "train", {
    "human": 1000, "gpt-4.1-2025-04-14": 1100, "claude-sonnet-4-20250514": 1500, "gemini-2.5-flash": 1100
}, seed_off=100)
train_rows += sample_coai(co_tr_all, "train", {
    "human": 750, "openai/gpt-5-nano": 800, "anthropic/claude-haiku-4.5": 1000,
    "google/gemini-3-flash-preview": 800, "gpt-oss-120b": 900
}, seed_off=200)
train_rows += sample_drx(drx_trn_pairs, "train", 550, {
    "gpt-4o": 600, "gemini-2.5-flash": 600, "deepseek-v3": 500, "qwen-max": 500
}, seed_off=300)
train_rows += sample_v1("train", "train", 200, 600, seed_off=400)

# Assemble VAL (~400 per class = ~2,000 total)
val_rows = []
val_rows += prep_editlens("v2_frontier/misc/editlens_val.parquet", "val", {
    "human": 160, "gpt-4.1-2025-04-14": 180, "claude-sonnet-4-20250514": 240, "gemini-2.5-flash": 180
}, seed_off=500)
val_rows += sample_coai(co_tr_all, "val", {
    "human": 120, "openai/gpt-5-nano": 130, "anthropic/claude-haiku-4.5": 160,
    "google/gemini-3-flash-preview": 130, "gpt-oss-120b": 150
}, seed_off=600)
val_rows += sample_drx(drx_val_pairs, "val", 80, {
    "gpt-4o": 90, "gemini-2.5-flash": 90, "deepseek-v3": 85, "qwen-max": 85
}, seed_off=700)
val_rows += sample_v1("val", "val", 40, 80, seed_off=800)

# Assemble ID TEST (~500 per class = ~2,500 total)
test_rows = []
test_rows += prep_editlens("v2_frontier/misc/editlens_test.parquet", "id_test", {
    "human": 220, "gpt-4.1-2025-04-14": 220, "claude-sonnet-4-20250514": 300, "gemini-2.5-flash": 220
}, seed_off=900)
test_rows += sample_coai(co_te_all, "id_test", {
    "human": 160, "openai/gpt-5-nano": 160, "anthropic/claude-haiku-4.5": 200,
    "google/gemini-3-flash-preview": 160, "gpt-oss-120b": 220
}, seed_off=1000)
test_rows += sample_drx(drx_te_pairs, "id_test", 120, {
    "gpt-4o": 120, "gemini-2.5-flash": 120, "deepseek-v3": 140, "qwen-max": 140
}, seed_off=1100)

main_rows = train_rows + val_rows + test_rows

# ---------------------------------------------------------------------------
# 3. Build AI-Only 2026 Frontier Attribution Track (Kaggle Name That LLM)
#    Strictly drop proxy-flagged rows & split strictly by prompt_group!
# ---------------------------------------------------------------------------
print("\nBuilding ntl_attr (Kaggle Name That LLM 2026 frontier AI-only 4-lab track)...", flush=True)
ntl = pd.read_parquet("v2_frontier/kaggle/out_name-that-llm-open-pool/ntl_open_pool.parquet",
                      columns=["id", "text", "model", "lab", "prompt_group", "flag_kb_proxy",
                               "flag_kb_proxy_after_ruling", "flag_near_train_prompt"])
ntl = ntl[(~ntl["flag_kb_proxy"]) & (~ntl["flag_kb_proxy_after_ruling"]) & (~ntl["flag_near_train_prompt"])].copy()
NTL_LAB_MAP = {"openai": "openai", "anthropic": "anthropic", "google": "google",
               "zai": "open_models", "moonshot": "open_models", "qwen": "open_models"}
ntl["v2_lab"] = ntl["lab"].map(NTL_LAB_MAP)
ntl = ntl[ntl["v2_lab"].notna()].copy()

# Split by prompt_group (70% train / 10% val / 20% test)
pgs = ntl["prompt_group"].unique().tolist()
random.Random(SEED + 2026).shuffle(pgs)
n_pg = len(pgs)
pg_tr = set(pgs[: int(0.70 * n_pg)])
pg_va = set(pgs[int(0.70 * n_pg) : int(0.80 * n_pg)])
pg_te = set(pgs[int(0.80 * n_pg) :])

ntl_rows = []
ntl_seen = set(main_seen)
for sp_name, pg_set, per_lab in [("train", pg_tr, 3000), ("val", pg_va, 500), ("test", pg_te, 1000)]:
    sub_sp = ntl[ntl["prompt_group"].isin(pg_set)]
    for lab_idx, lab in enumerate(NTL_CLASSES):
        sub_l = sub_sp[sub_sp["v2_lab"] == lab]
        # sample slightly more then clean & dedup to hit exact quota
        cand = sample_balanced(sub_l, "model", min(int(per_lab * 1.25), len(sub_l)), random.Random(SEED + 3000 + lab_idx + len(sp_name)))
        added = 0
        for _, r in cand.iterrows():
            if added >= per_lab:
                break
            t = clean(r["text"])
            if not t:
                continue
            h = text_hash(t)
            if h in ntl_seen:
                continue
            ntl_seen.add(h)
            ntl_rows.append(dict(
                id=f"ntl_{sp_name}_{r['id']}", text=t, is_ai=1, label=lab,
                model=r["model"], domain="ntl_prompt", source="kaggle_ntl", split=sp_name, hash=h
            ))
            added += 1

# ---------------------------------------------------------------------------
# 4. Write files & summary
# ---------------------------------------------------------------------------
os.makedirs("data_v2/built", exist_ok=True)
os.makedirs("results/v2", exist_ok=True)

def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

write_jsonl("data_v2/built/main_v2.jsonl", main_rows)
write_jsonl("data_v2/built/external_v2.jsonl", ext_rows)
write_jsonl("data_v2/built/ntl_attr.jsonl", ntl_rows)

# Verify zero hash overlap across main splits & external
h_tr = {r["hash"] for r in train_rows}
h_va = {r["hash"] for r in val_rows}
h_te = {r["hash"] for r in test_rows}
h_ex = {r["hash"] for r in ext_rows}
assert not (h_tr & h_va), "Leak train/val!"
assert not (h_tr & h_te), "Leak train/test!"
assert not (h_tr & h_ex), "Leak train/ext!"
assert not (h_va & h_te), "Leak val/test!"
assert not (h_va & h_ex), "Leak val/ext!"

summary = {
    "main_v2": {
        sp: {
            "total": sum(1 for r in main_rows if r["split"] == sp),
            "by_label": dict(collections.Counter(r["label"] for r in main_rows if r["split"] == sp)),
            "by_source": dict(collections.Counter(r["source"] for r in main_rows if r["split"] == sp)),
            "by_domain": dict(collections.Counter(r["domain"] for r in main_rows if r["split"] == sp)),
            "by_model": dict(collections.Counter(r["model"] for r in main_rows if r["split"] == sp)),
        }
        for sp in ("train", "val", "id_test")
    },
    "external_v2": {
        sp: {
            "total": sum(1 for r in ext_rows if r["split"] == sp),
            "n_human": sum(1 for r in ext_rows if r["split"] == sp and r["is_ai"] == 0),
            "n_ai": sum(1 for r in ext_rows if r["split"] == sp and r["is_ai"] == 1),
            "by_label": dict(collections.Counter(r["label"] for r in ext_rows if r["split"] == sp)),
        }
        for sp in collections.OrderedDict.fromkeys(r["split"] for r in ext_rows)
    },
    "ntl_attr": {
        sp: {
            "total": sum(1 for r in ntl_rows if r["split"] == sp),
            "by_label": dict(collections.Counter(r["label"] for r in ntl_rows if r["split"] == sp)),
            "n_models": len({r["model"] for r in ntl_rows if r["split"] == sp}),
        }
        for sp in ("train", "val", "test")
    },
    "leakage_checks": {
        "train_val_overlap": len(h_tr & h_va),
        "train_test_overlap": len(h_tr & h_te),
        "train_ext_overlap": len(h_tr & h_ex),
        "val_ext_overlap": len(h_va & h_ex),
    },
}
json.dump(summary, open("results/v2/dataset_summary.json", "w"), indent=2)
print("\n=== DATASET SUMMARY ===")
for sp in ("train", "val", "id_test"):
    s = summary["main_v2"][sp]
    print(f"main_v2 [{sp}]: {s['total']} | labels={s['by_label']} | sources={s['by_source']}")
print("\nntl_attr:")
for sp in ("train", "val", "test"):
    s = summary["ntl_attr"][sp]
    print(f"  [{sp}]: {s['total']} | labels={s['by_label']} | models={s['n_models']}")
print("\nleakage_checks:", summary["leakage_checks"])
