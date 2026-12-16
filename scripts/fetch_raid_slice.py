"""Sample a slice of RAID (liamdugan/raid, MIT) without downloading the 11.8 GB train.csv:
read N evenly spaced byte ranges, re-sync to row starts (rows begin with a UUID), parse whole rows."""
import csv, io, re, sys, json, urllib.request
csv.field_size_limit(10**9)
REV = "865cac74188466cb0c3b7574a10204007b57a459"
URL = f"https://huggingface.co/datasets/liamdugan/raid/resolve/{REV}/train.csv"
SIZE = 11779491051
N, CHUNK = 80, 3_000_000
COLS = "id,adv_source_id,source_id,model,decoding,repetition_penalty,attack,domain,title,prompt,generation".split(",")
UU = re.compile(rb"\n([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}),([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}),")
rows = []
for k in range(N):
    start = int(k * (SIZE - CHUNK) / (N - 1))
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{start+CHUNK-1}"})
    data = urllib.request.urlopen(req, timeout=120).read()
    m = UU.search(data)
    if not m: continue
    last = list(UU.finditer(data))[-1]
    body = data[m.start()+1:last.start()+1].decode("utf-8", "ignore")
    for r in csv.reader(io.StringIO(body)):
        if len(r) == len(COLS): rows.append(dict(zip(COLS, r), chunk=k))
    print(k, len(rows), flush=True)
with open("raw/raid_slice.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
