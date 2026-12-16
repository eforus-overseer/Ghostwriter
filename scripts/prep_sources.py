"""Collect human-written source texts across six domains (license-clean HF datasets)."""
import json, re, random, html
from datasets import load_dataset

random.seed(13)
N = 110  # per domain (a few spare; 100 kept after filtering)
MINW, MAXW = 90, 190
OUT = "data/sources/human_sources.jsonl"

SOURCES = {
  "news":     dict(id="abisee/cnn_dailymail", config="3.0.0", split="test", rev="96df5e686bee6baa90b8bee7c28b81fa3fa6223d", license="apache-2.0"),
  "wiki":     dict(id="wikimedia/wikipedia", config="20231101.en", split="train", rev="b04c8d1ceb2f5cd4588862100d08de323dccfbaa", license="cc-by-sa-3.0 / gfdl"),
  "abstract": dict(id="gfissore/arxiv-abstracts-2021", config=None, split="train", rev="e4c5fbd4dec8e46a5dc869216fe1c94cc585757a", license="cc0-1.0"),
  "review":   dict(id="fancyzhx/amazon_polarity", config="amazon_polarity", split="test", rev="9d9c45c18f8c3cf1b23a3c27917b60cbf28f3289", license="apache-2.0"),
  "creative": dict(id="euclaise/writingprompts", config=None, split="test", rev="35f0aa359452ba8147b34d925684fccee26679cc", license="mit"),
  "qa":       dict(id="HuggingFaceH4/stack-exchange-preferences", config=None, split="train", rev="c7bda74048748f55749cd663c3d8d1025a841fd9", license="cc-by-sa-4.0"),
}

def clean(t):
    t = html.unescape(t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def sentences(t):
    return re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", t)

def trim(t, maxw=MAXW):
    out, n = [], 0
    for s in sentences(t):
        w = len(s.split())
        if n + w > maxw and n >= MINW: break
        out.append(s); n += w
        if n >= maxw: break
    return " ".join(out)

def split_prefix(t):
    ss = sentences(t)
    pre, n = [], 0
    while ss and n < 15:
        s = ss.pop(0); pre.append(s); n += len(s.split())
    return " ".join(pre), " ".join(ss)

def records(domain, cfg):
    ds = load_dataset(cfg["id"], cfg["config"], split=cfg["split"], revision=cfg["rev"], streaming=True)
    ds = ds.shuffle(seed=13, buffer_size=5000)
    for ex in ds:
        if domain == "news":
            text, header = clean(ex["article"]), None
            text = re.sub(r"^.*?\(CNN\)\s*--\s*|^By \. .*? \. ", "", text)
        elif domain == "wiki":
            text, header = clean(ex["text"].split("\n\n")[0] + " " + " ".join(ex["text"].split("\n\n")[1:3])), ex["title"]
        elif domain == "abstract":
            text, header = clean(ex["abstract"]), clean(ex["title"])
        elif domain == "review":
            text, header = clean(ex["content"]), clean(ex["title"]) + (" (positive)" if ex["label"] == 1 else " (negative)")
        elif domain == "creative":
            text, header = clean(ex["story"]), clean(re.sub(r"^\[\s*\w+\s*\]\s*", "", ex["prompt"]))
        elif domain == "qa":
            ans = [a for a in ex["answers"] if a.get("selected")] or sorted(ex["answers"], key=lambda a: -a["pm_score"])
            if not ans: continue
            if "<code>" in ans[0]["text"] or "<pre>" in ans[0]["text"]: continue
            text, header = clean(ans[0]["text"]), clean(ex["question"])[:600]
        yield text, header

rows = []
for domain, cfg in SOURCES.items():
    kept = 0
    for i, (text, header) in enumerate(records(domain, cfg)):
        if kept >= N or i > 200000: break
        if not text or "http" in text: continue
        if domain == "review":
            MIN = 60
        else:
            MIN = MINW
        # template: half 'continue' (prefix given), half 'write' (header given); news has no header -> continue
        template = "continue" if (header is None or kept % 2 == 0) else "write"
        if template == "continue":
            prefix, body = split_prefix(text)
            body = trim(body)
        else:
            prefix, body = None, trim(text)
        if len(body.split()) < (MIN if domain=="review" else MINW): continue
        rows.append(dict(source_id=f"{domain}-{kept:03d}", domain=domain, template=template, header=header, prefix=prefix,
                         human_text=body, n_words=len(body.split()), dataset=cfg["id"], revision=cfg["rev"], license=cfg["license"]))
        kept += 1
    print(domain, kept, flush=True)

import os; os.makedirs("data/sources", exist_ok=True)
with open(OUT, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print("total", len(rows))
