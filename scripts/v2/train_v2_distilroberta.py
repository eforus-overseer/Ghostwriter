"""Fine-tune distilroberta-base on CPU for Ghostwriter v2 (5-way lab attribution: human, openai, anthropic, google, open_models).
Uses a balanced 6,000-row stratified subset (1,200 per class) of main_v2 train so 3 epochs finish cleanly in ~20 min on 8-core CPU.
Binary detection score is 1 - P(human). Saves best checkpoint after each epoch for resumability."""
import json, os, time, random, collections
import numpy as np, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, roc_auc_score
from common_v2 import V2_CLASSES

HF, REV = "distilbert/distilroberta-base", "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b"
EPOCHS, BS, LR, MAXLEN, SEED = 3, 32, 4e-5, 224, 42
PER_CLASS = 1200  # 6,000 balanced training rows (1,200 per class)
CKPT_DIR = "models/v2/distilroberta"

torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
torch.set_num_threads(int(os.environ.get("THREADS", "8")))

def load(p): return [json.loads(l) for l in open(p)]
main = load("data_v2/built/main_v2.jsonl")
ext = load("data_v2/built/external_v2.jsonl")
ntl = load("data_v2/built/ntl_attr.jsonl")

all_train = [r for r in main if r["split"] == "train"]
# Stratified sample PER_CLASS per label, balanced across sources
rng = random.Random(SEED)
train = []
for lab in V2_CLASSES:
    sub = [r for r in all_train if r["label"] == lab]
    rng.shuffle(sub)
    train.extend(sub[:PER_CLASS])
rng.shuffle(train)

val = [r for r in main if r["split"] == "val"]
id_test = [r for r in main if r["split"] == "id_test"]
ntl_test = [r for r in ntl if r["split"] == "test"]
evalset = id_test + ext + ntl_test

tok = AutoTokenizer.from_pretrained(HF, revision=REV)
model = AutoModelForSequenceClassification.from_pretrained(HF, revision=REV, num_labels=len(V2_CLASSES))

def collate(rows):
    enc = tok([r["text"] for r in rows], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
    enc["labels"] = torch.tensor([V2_CLASSES.index(r["label"]) for r in rows])
    return enc

def predict(rows):
    model.eval(); out = []
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        for b in range(0, len(rows), 64):
            enc = tok([r["text"] for r in rows[b:b+64]], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
            out.append(torch.softmax(model(**enc).logits.float(), -1).numpy())
    return np.concatenate(out)

dl = DataLoader(train, batch_size=BS, shuffle=True, collate_fn=collate)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps = EPOCHS * len(dl)
sch = get_linear_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)
yva_m = np.array([V2_CLASSES.index(r["label"]) for r in val])
yva_b = np.array([r["is_ai"] for r in val])

best, log = None, []
t0 = time.time()
print(f"Training DistilRoBERTa v2: {len(train)} rows ({PER_CLASS}/class), {EPOCHS} epochs, {len(dl)} steps/epoch, maxlen={MAXLEN}, threads={torch.get_num_threads()}", flush=True)

for ep in range(EPOCHS):
    model.train(); tot = 0.0
    ep_t0 = time.time()
    for i, batch in enumerate(dl):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = model(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step(); opt.zero_grad()
        tot += float(loss.detach())
        if (i + 1) % 50 == 0 or (i + 1) == len(dl):
            print(f"  ep {ep+1} step {i+1}/{len(dl)} loss={tot/(i+1):.4f} elapsed={time.time()-t0:.0f}s", flush=True)
    pv = predict(val)
    f1 = float(f1_score(yva_m, pv.argmax(1), average="macro"))
    auc = float(roc_auc_score(yva_b, 1.0 - pv[:, 0]))
    rec = dict(epoch=ep + 1, train_loss=round(tot / len(dl), 4), val_macro_f1=round(f1, 4),
               val_auroc=round(auc, 4), ep_s=round(time.time() - ep_t0), elapsed_s=round(time.time() - t0))
    log.append(rec)
    print("  VAL:", rec, flush=True)
    if best is None or f1 > best[0]:
        best = (f1, ep + 1)
        os.makedirs(CKPT_DIR, exist_ok=True)
        model.save_pretrained(CKPT_DIR)
        tok.save_pretrained(CKPT_DIR)

print(f"Reloading best checkpoint (epoch {best[1]}) and predicting val ({len(val)}) + eval ({len(evalset)})...", flush=True)
model = AutoModelForSequenceClassification.from_pretrained(CKPT_DIR)
pv = predict(val)
pe = predict(evalset)

os.makedirs("results/v2/preds", exist_ok=True)
with open("results/v2/preds/distilroberta_ft.jsonl", "w") as f:
    for part, rows, P in (("val", val, pv), ("eval", evalset, pe)):
        for r, p in zip(rows, P):
            f.write(json.dumps(dict(id=r["id"], part=part, p_ai=float(1.0 - p[0]), probs=[float(x) for x in p])) + "\n")

json.dump(dict(model=HF, revision=REV, epochs=EPOCHS, batch_size=BS, lr=LR, max_len=MAXLEN,
               per_class=PER_CLASS, best_epoch=best[1], log=log, train_rows=len(train), total_s=round(time.time() - t0)),
          open("results/v2/preds/distilroberta_ft.params.json", "w"), indent=2)
print(f"DONE DistilRoBERTa v2 in {time.time()-t0:.1f}s", flush=True)
