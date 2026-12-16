"""Assemble the matched set: normalise, assign generalisation splits, write data/matched/*.jsonl."""
import json, random, collections, os, glob
from common import normalize, GEN_MODELS, HELDOUT_MODEL, HELDOUT_DOMAIN

PER = 80
MIN_AI_WORDS = 40
random.seed(2026)
srcs = [json.loads(l) for l in open("data/sources/human_sources.jsonl")]
per, keep = collections.Counter(), {}
for s in srcs:
    per[s["domain"]] += 1
    if per[s["domain"]] <= PER: keep[s["source_id"]] = s

# group split by source, stratified by domain: 50% train / 10% val / 40% test
src_split = {}
for d in sorted({s["domain"] for s in keep.values()}):
    ids = sorted(k for k, s in keep.items() if s["domain"] == d)
    random.shuffle(ids)
    for i, k in enumerate(ids):
        src_split[k] = "train" if i < 0.5 * len(ids) else ("val" if i < 0.6 * len(ids) else "test")

def split_for(domain, model, sid):
    if domain == HELDOUT_DOMAIN:
        return "test_domain_model" if model == HELDOUT_MODEL else "test_domain"
    if model == HELDOUT_MODEL:
        return "test_model"
    return src_split[sid]

rows, dropped = [], collections.Counter()
for sid, s in keep.items():
    rows.append(dict(id=f"{sid}-human", source_id=sid, domain=s["domain"], template=s["template"], label="human", is_ai=0,
                     model=None, decoding=None, split=split_for(s["domain"], None, sid), text=normalize(s["human_text"])))
gens = [json.loads(l) for f in sorted(glob.glob("data/generated/gen_*.jsonl")) for l in open(f)]
seen = set()
for g in gens:
    if g["source_id"] not in keep or (g["source_id"], g["model"]) in seen: continue
    seen.add((g["source_id"], g["model"]))
    t = normalize(g["text"])
    if len(t.split()) < MIN_AI_WORDS:
        dropped[g["model"]] += 1; continue
    rows.append(dict(id=f"{g['source_id']}-{g['model']}", source_id=g["source_id"], domain=g["domain"], template=g["template"],
                     label=g["model"], is_ai=1, model=g["model"], decoding=g["decoding"],
                     split=split_for(g["domain"], g["model"], g["source_id"]), text=t))
os.makedirs("data/matched", exist_ok=True)
with open("data/matched/matched.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print("rows", len(rows), "dropped(<40 words)", dict(dropped))
c = collections.Counter((r["split"], r["label"]) for r in rows)
for sp in ["train", "val", "test", "test_model", "test_domain", "test_domain_model"]:
    print(sp, {k[1]: v for k, v in sorted(c.items()) if k[0] == sp})
json.dump(dict(dropped=dict(dropped), counts={f"{a}|{b}": v for (a, b), v in c.items()}), open("data/matched/build_stats.json", "w"), indent=1)
