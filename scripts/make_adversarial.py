"""Robustness slice from the in-distribution TEST split only:
  adv_para : AI texts paraphrased by a model outside the generator pool (IBM Granite 3.3 2B), vs. unedited human test texts
  adv_edit : light character/word noise applied to BOTH AI and human test texts (typos, dropped words)"""
import json, random, re, os, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from common import normalize, SEEN_MODELS

random.seed(99)
rows = [json.loads(l) for l in open("data/matched/matched.jsonl")]
test = [r for r in rows if r["split"] == "test"]
N_PER_MODEL = int(os.environ.get("N_PER_MODEL", "24"))
ai_pick = []
for m in SEEN_MODELS:
    pool = [r for r in test if r["model"] == m]
    random.shuffle(pool)
    # stratify across domains
    by_d = {}
    for r in pool: by_d.setdefault(r["domain"], []).append(r)
    i = 0
    while len([x for x in ai_pick if x["model"] == m]) < N_PER_MODEL:
        d = sorted(by_d)[i % len(by_d)]
        if by_d[d]: ai_pick.append(by_d[d].pop())
        i += 1
hum = [r for r in test if r["label"] == "human"]

def typo_edit(t, rate=0.05, rng=random.Random(5)):
    out = []
    for w in t.split():
        x = rng.random()
        if x < rate / 2 and len(w) > 3:           # swap two adjacent inner letters
            j = rng.randrange(1, len(w) - 2); w = w[:j] + w[j+1] + w[j] + w[j+2:]
        elif x < rate:                             # drop the word
            continue
        out.append(w)
    return " ".join(out)

out = []
for r in ai_pick + hum:
    out.append({**r, "id": r["id"] + "-edit", "split": "adv_edit", "attack": "typo+drop 5%", "text": typo_edit(r["text"])})

HF, REV = "ibm-granite/granite-3.3-2b-instruct", "707f574c62054322f6b5b04b6d075f0a8f05e0f0"
torch.set_num_threads(8)
tok = AutoTokenizer.from_pretrained(HF, revision=REV); tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(HF, revision=REV, torch_dtype=torch.bfloat16).eval()
PROMPT = "Paraphrase the following text so it reads naturally. Keep the meaning and roughly the same length. Output only the paraphrased text.\n\n{t}"
t0 = time.time()
ai_pick.sort(key=lambda r: len(r["text"]))
for b in range(0, len(ai_pick), 8):
    batch = ai_pick[b:b+8]
    prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(t=r["text"])}], tokenize=False, add_generation_prompt=True) for r in batch]
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    mnt = int(max(len(r["text"].split()) for r in batch) * 1.5) + 24
    torch.manual_seed(b)
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=mnt, do_sample=True, temperature=0.7, top_p=0.95, pad_token_id=tok.pad_token_id)
    for r, s in zip(batch, g[:, enc["input_ids"].shape[1]:]):
        txt = tok.decode(s, skip_special_tokens=True).strip()
        txt = re.sub(r"^(sure|here('s| is)|certainly)[^\n]*?:\s*", "", txt, flags=re.I)
        out.append({**r, "id": r["id"] + "-para", "split": "adv_para", "attack": "paraphrase (granite-3.3-2b)", "text": normalize(txt)})
    print(b + len(batch), len(ai_pick), f"{time.time()-t0:.0f}s", flush=True)
for r in hum:
    out.append({**r, "id": r["id"] + "-orig", "split": "adv_para", "attack": "none"})
with open("data/matched/adversarial.jsonl", "w") as f:
    for r in out: f.write(json.dumps(r) + "\n")
print("adv rows", len(out))
