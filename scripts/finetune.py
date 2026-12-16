"""Fine-tune distilroberta-base on CPU as a 6-way attributor (human + 5 seen generators).
The binary detection score is 1 - P(human). Best epoch picked on VAL macro-F1."""
import json, os, time, random
import numpy as np, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score
from common import CLASSES

HF, REV = "distilbert/distilroberta-base", "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b"
EPOCHS, BS, LR, MAXLEN, SEED = 4, 16, 5e-5, 256, 0
torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
def load(p): return [json.loads(l) for l in open(p)]
matched = load("data/matched/matched.jsonl")
adv = load("data/matched/adversarial.jsonl") if os.path.exists("data/matched/adversarial.jsonl") else []
ext = load("data/external/external_eval.jsonl")
train = [r for r in matched if r["split"] == "train"]
val = [r for r in matched if r["split"] == "val"]
evalset = [r for r in matched if r["split"] != "train"] + adv + ext

tok = AutoTokenizer.from_pretrained(HF, revision=REV)
model = AutoModelForSequenceClassification.from_pretrained(HF, revision=REV, num_labels=len(CLASSES))
def collate(rows):
    enc = tok([r["text"] for r in rows], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
    if "label" in rows[0] and rows[0]["label"] in CLASSES:
        enc["labels"] = torch.tensor([CLASSES.index(r["label"]) if r["label"] in CLASSES else -100 for r in rows])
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
sch = get_linear_schedule_with_warmup(opt, int(0.06 * EPOCHS * len(dl)), EPOCHS * len(dl))
yva = np.array([CLASSES.index(r["label"]) for r in val])
best, log = None, []
t0 = time.time()
for ep in range(EPOCHS):
    model.train(); tot = 0
    for i, batch in enumerate(dl):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = model(**batch).loss
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step(); opt.zero_grad(); tot += float(loss)
    pv = predict(val)
    f1 = f1_score(yva, pv.argmax(1), average="macro")
    log.append(dict(epoch=ep + 1, train_loss=tot / len(dl), val_macro_f1=f1, elapsed_s=round(time.time() - t0)))
    print(log[-1], flush=True)
    if best is None or f1 > best[0]:
        best = (f1, ep + 1)
        os.makedirs("models/distilroberta", exist_ok=True)
        model.save_pretrained("models/distilroberta"); tok.save_pretrained("models/distilroberta")
model = AutoModelForSequenceClassification.from_pretrained("models/distilroberta")
pv, pe = predict(val), predict(evalset)
os.makedirs("results/preds", exist_ok=True)
with open("results/preds/distilroberta_ft.jsonl", "w") as f:
    for part, rows, P in (("val", val, pv), ("eval", evalset, pe)):
        for r, p in zip(rows, P):
            f.write(json.dumps(dict(id=r["id"], part=part, p_ai=float(1 - p[0]), probs=[float(x) for x in p])) + "\n")
json.dump(dict(model=HF, revision=REV, epochs=EPOCHS, batch_size=BS, lr=LR, max_len=MAXLEN, best_epoch=best[1], log=log,
               train_rows=len(train)), open("results/preds/distilroberta_ft.params.json", "w"), indent=1)
