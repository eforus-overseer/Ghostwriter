"""Zero-shot scores with a scorer pair that is NOT in the generator pool:
observer = tiiuae/Falcon3-1B-Base, performer = tiiuae/Falcon3-1B-Instruct (shared tokenizer).
Per text: log-perplexity under each model, Binoculars score (Hans et al., 2024: log-ppl(performer) / cross-ppl(observer||performer)),
mean log-rank and mean predictive entropy under the observer."""
import json, sys, time, os
import torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

OBS = ("tiiuae/Falcon3-1B-Base", "cb37ef3559b157b5c9d9226296ba01a5162da1f7")
PERF = ("tiiuae/Falcon3-1B-Instruct", "28ba2251970a01dd1edc7ba7dad2eb71216ccfdf")
MAXTOK, BS = 256, 4
torch.set_num_threads(int(os.environ.get("THREADS", "8")))

def load(m):
    return AutoModelForCausalLM.from_pretrained(m[0], revision=m[1], torch_dtype=torch.bfloat16).eval()

def main(inputs, out):
    texts = {}
    for p in inputs:
        for l in open(p):
            r = json.loads(l); texts[r["id"]] = r["text"]
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["id"] for l in open(out)}
    items = sorted([(k, v) for k, v in texts.items() if k not in done], key=lambda kv: len(kv[1]))
    print("to score", len(items), flush=True)
    tok = AutoTokenizer.from_pretrained(OBS[0], revision=OBS[1])
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    obs, perf = load(OBS), load(PERF)
    t0 = time.time()
    for b in range(0, len(items), BS):
        batch = items[b:b+BS]
        enc = tok([t for _, t in batch], return_tensors="pt", padding=True, truncation=True, max_length=MAXTOK)
        with torch.no_grad():
            lo = obs(**enc).logits[:, :-1].float()
            lp = perf(**enc).logits[:, :-1].float()
        tgt = enc["input_ids"][:, 1:]
        mask = enc["attention_mask"][:, 1:].float()
        n = mask.sum(1)
        nll_o = F.cross_entropy(lo.transpose(1, 2), tgt, reduction="none")
        nll_p = F.cross_entropy(lp.transpose(1, 2), tgt, reduction="none")
        logp_o = F.log_softmax(lo, -1); logp_p = F.log_softmax(lp, -1)
        xent = -(logp_o.exp() * logp_p).sum(-1)               # cross-perplexity term (observer probs, performer log-probs)
        ent_o = -(logp_o.exp() * logp_o).sum(-1)
        tgt_lp = logp_o.gather(-1, tgt[..., None]).squeeze(-1)
        rank = (logp_o > tgt_lp[..., None]).sum(-1).float() + 1
        rows = []
        for i, (k, _) in enumerate(batch):
            m = mask[i]; ni = n[i]
            lppl_o = float((nll_o[i] * m).sum() / ni); lppl_p = float((nll_p[i] * m).sum() / ni)
            x = float((xent[i] * m).sum() / ni)
            rows.append(dict(id=k, n_tok=int(ni), logppl_obs=lppl_o, logppl_perf=lppl_p, xppl=x, binoculars=lppl_p / x,
                             logrank_obs=float((torch.log(rank[i]) * m).sum() / ni), entropy_obs=float((ent_o[i] * m).sum() / ni)))
        with open(out, "a") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        if (b // BS) % 50 == 0:
            print(f"{b+len(batch)}/{len(items)} {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main(sys.argv[2:], sys.argv[1])
