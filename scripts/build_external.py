"""Build the external benchmark slices (evaluation only, never used for training)."""
import json, random
import pandas as pd
from common import normalize, truncate_words

random.seed(7)
rows = []
def add(df, bench, split, label_fn, src_fn, attack_fn=lambda r: "none", model_fn=lambda r: None, domain_fn=lambda r: None):
    for _, r in df.iterrows():
        t = normalize(truncate_words(str(r["text"] if "text" in r else r["generation"])))
        if len(t.split()) < 40: continue
        rows.append(dict(id=f"{bench}-{split}-{len(rows):05d}", benchmark=bench, split=split, label=label_fn(r),
                         src=src_fn(r), attack=attack_fn(r), model=model_fn(r), domain=domain_fn(r), text=t))

# ---- MAGE (yaful/MAGE @342663f, Apache-2.0). label 1 = human, 0 = machine (verified against the src column).
mt = pd.read_csv("raw/mage/test.csv")
mt = mt[mt.text.str.split().str.len() >= 40]
hum = mt[mt.label == 1].sample(300, random_state=1); mac = mt[mt.label == 0].sample(300, random_state=1)
add(pd.concat([hum, mac]), "mage", "mage_test", lambda r: "human" if r.label == 1 else "ai", lambda r: r.src)
og = pd.read_csv("raw/mage/test_ood_set_gpt.csv")
og = pd.concat([og[og.label == 1].sample(300, random_state=1), og[og.label == 0].sample(300, random_state=1)])
add(og, "mage", "mage_ood_gpt4", lambda r: "human" if r.label == 1 else "ai", lambda r: r.src)
op = pd.read_csv("raw/mage/test_ood_set_gpt_para.csv")
op = op[op.src.str.endswith("gpt4_para") | (~op.src.str.endswith("_para") & (op.label == 1))]
op = pd.concat([op[op.label == 1].sample(300, random_state=1), op[op.label == 0].sample(300, random_state=1)])
add(op, "mage", "mage_ood_gpt4_para", lambda r: "human" if r.label == 1 else "ai", lambda r: r.src)

# ---- RAID (liamdugan/raid @865cac7, MIT): evenly spaced byte-range sample of train.csv
rd = pd.concat([pd.read_json("raw/raid_slice.jsonl", lines=True), pd.read_json("raw/raid_slice_b.jsonl", lines=True)]).drop_duplicates("id")
rd = rd[rd.generation.str.split().str.len() >= 40]
clean = rd[rd.attack == "none"]
h = clean[clean.model == "human"].sample(min(400, (clean.model == "human").sum()), random_state=1)
ai = clean[clean.model != "human"].sample(frac=1, random_state=1).groupby("model").head(40)
add(pd.concat([h, ai]).rename(columns={"generation": "text"}), "raid", "raid_clean", lambda r: "human" if r.model == "human" else "ai",
    lambda r: f"{r.domain}/{r.model}", model_fn=lambda r: r.model, domain_fn=lambda r: r.domain)
att = rd[rd.attack != "none"]
parts = []
for a, g in att.groupby("attack"):
    gh, ga = g[g.model == "human"], g[g.model != "human"]
    parts += [gh.sample(min(len(gh), 30), random_state=1), ga.sample(min(len(ga), 30), random_state=1)]
add(pd.concat(parts).rename(columns={"generation": "text"}), "raid", "raid_attacked", lambda r: "human" if r.model == "human" else "ai",
    lambda r: f"{r.domain}/{r.model}", attack_fn=lambda r: r.attack, model_fn=lambda r: r.model, domain_fn=lambda r: r.domain)

with open("data/external/external_eval.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
d = pd.DataFrame(rows)
print(d.groupby(["split", "label"]).size().to_string())
print(d[d.split == "raid_attacked"].groupby(["attack", "label"]).size().unstack().to_string())
print(d[d.split == "raid_clean"].model.value_counts().to_dict())
