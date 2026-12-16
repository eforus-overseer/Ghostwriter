"""Generate matched AI texts for each human source with several small open models (CPU).
Same prompt templates for every model; decoding config rotates per (source, model)."""
import json, os, re, sys, time, argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

GENERATORS = {
  "qwen2.5-0.5b":  ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
  "llama3.2-1b":   ("unsloth/Llama-3.2-1B-Instruct", "5a8abab4a5d6f164389b1079fb721cfab8d7126c"),
  "gemma3-1b":     ("unsloth/gemma-3-1b-it", "5b11413a10db4e486ef16a20101fd028f8f2499c"),
  "smollm2-360m":  ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951"),
  "olmo2-1b":      ("allenai/OLMo-2-0425-1B-Instruct", "48d788eca847d4d7548f375ad03d3c9312f6139e"),
  "tinyllama-1.1b":("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "fe8a4ea1ffedaf415f4da2f062534de366a451e6"),
}
DECODING = [
  ("greedy_rp1.15", dict(do_sample=False, repetition_penalty=1.15)),
  ("sample_t0.7",   dict(do_sample=True, temperature=0.7, top_p=0.95)),
  ("sample_t1.0",   dict(do_sample=True, temperature=1.0, top_p=0.95)),
]
NOUN = dict(news="news article", wiki="encyclopedia article", abstract="scientific paper abstract",
            review="customer product review", creative="short story", qa="answer on a Q&A forum")

def build_prompt(src):
    n = src["n_words"]
    if src["template"] == "continue":
        return (f"Continue the following {NOUN[src['domain']]}. Write about {n} more words. "
                f"Output only the continuation, without repeating the given text.\n\n{src['prefix']}")
    d, h = src["domain"], src["header"]
    if d == "wiki":     return f'Write the opening of an encyclopedia article titled "{h}". Write about {n} words. Output only the article text.'
    if d == "abstract": return f'Write the abstract of a scientific paper titled "{h}". Write about {n} words. Output only the abstract.'
    if d == "review":
        title, pol = h.rsplit(" (", 1)
        return f'Write a {pol.rstrip(")")} customer product review titled "{title}". Write about {n} words. Output only the review text.'
    if d == "creative": return f"Write a short story based on this prompt: {h}\nWrite about {n} words. Output only the story."
    if d == "qa":       return f"Write an answer to this question as you would post it on a Q&A forum. Write about {n} words. Output only the answer.\n\nQuestion: {h}"
    raise ValueError(d)

PREAMBLE = re.compile(r"^(sure|certainly|here('s| is| are)|of course|okay|absolutely)[^\n]*?:\s*\n?", re.I)
def postprocess(text, n_target):
    t = text.strip()
    t = PREAMBLE.sub("", t, count=1).strip()
    t = re.sub(r"^#+ .*\n", "", t)            # leading markdown heading
    t = t.replace("**", "").replace("__", "")
    t = re.sub(r"^(title|abstract|answer|review|story)\s*:\s*", "", t, flags=re.I)
    t = re.sub(r"\s+", " ", t).strip()
    # trim to matched length at a sentence boundary
    sents = re.split(r"(?<=[.!?])\s+", t)
    out, n = [], 0
    for s in sents:
        w = len(s.split())
        if n + w > n_target * 1.1 and n >= min(60, n_target * 0.6): break
        out.append(s); n += w
    return " ".join(out).strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(GENERATORS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--out", default="data/generated/generations.jsonl")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", "8")))
    srcs = [json.loads(l) for l in open("data/sources/human_sources.jsonl")]
    per = {}
    keep = []
    for s in srcs:
        per[s["domain"]] = per.get(s["domain"], 0) + 1
        if per[s["domain"]] <= int(os.environ.get("PER", "80")): keep.append(s)
    if a.limit: keep = keep[:a.limit]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            r = json.loads(l); done.add((r["source_id"], r["model"]))
    names = list(GENERATORS)
    for mname in a.models.split(","):
        mi = names.index(mname)
        hf_id, rev = GENERATORS[mname]
        todo = [(i, s) for i, s in enumerate(keep) if (s["source_id"], mname) not in done]
        if not todo: continue
        tok = AutoTokenizer.from_pretrained(hf_id, revision=rev)
        tok.padding_side = "left"
        if tok.pad_token is None: tok.pad_token = tok.eos_token
        DT = os.environ.get("DTYPE", "float32")
        model = AutoModelForCausalLM.from_pretrained(hf_id, revision=rev, torch_dtype=getattr(torch, DT)).eval()
        t0, ntok = time.time(), 0
        groups = {}
        for i, s in todo:
            groups.setdefault((i + mi) % 3, []).append(s)
        for di, items in groups.items():
            dname, dkw = DECODING[di]
            items.sort(key=lambda s: s["n_words"])
            for b in range(0, len(items), a.bs):
                batch = items[b:b + a.bs]
                prompts = [tok.apply_chat_template([{"role": "user", "content": build_prompt(s)}], tokenize=False, add_generation_prompt=True) for s in batch]
                enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
                mnt = min(320, int(max(s["n_words"] for s in batch) * 1.5) + 24)
                torch.manual_seed(1000 * mi + b + di)
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=mnt, pad_token_id=tok.pad_token_id, **dkw)
                gen = out[:, enc["input_ids"].shape[1]:]
                with open(a.out, "a") as f:
                    for s, g in zip(batch, gen):
                        raw = tok.decode(g, skip_special_tokens=True)
                        ntok += int((g != tok.pad_token_id).sum())
                        f.write(json.dumps(dict(source_id=s["source_id"], domain=s["domain"], template=s["template"], model=mname,
                                                hf_id=hf_id, revision=rev, dtype=DT, decoding=dname, prompt=build_prompt(s), raw=raw,
                                                text=postprocess(raw, s["n_words"]))) + "\n")
                el = time.time() - t0
                print(f"{mname} {dname} {b+len(batch)}/{len(items)} tok={ntok} {ntok/el:.1f} tok/s elapsed={el:.0f}s", flush=True)
        del model

if __name__ == "__main__":
    main()
