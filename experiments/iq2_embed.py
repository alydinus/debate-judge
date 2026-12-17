import sys, json, pickle, time; sys.path.insert(0, sys.argv[2])
from common import *
D = sys.argv[1]; B = f"{D}/iq2/iq2-corpus/"; conv = json.load(open(B+"conversations.json")); by = {}
for l in open(B+"utterances.jsonl"):
    u = json.loads(l); by.setdefault(u["root"], []).append(u)
rows, flat = [], []
for cid, us in by.items():
    win = conv[cid].get("winner", conv[cid].get("meta", {}).get("winner")); us = [u for u in us if u["meta"]["speakertype"] in ("for", "against")]
    if win == "tie": continue
    first = us[0]["meta"]["speakertype"]; other = "against" if first == "for" else "for"; r = {"y": int(win == first), "first": first, "sides": []}
    for s in (first, other):
        ss = [(k, x) for k, u in enumerate(us) if u["meta"]["speakertype"] == s for x in sentences(u["text"])]
        r["sides"].append((len(flat), len(ss), [k for k, _ in ss])); flat += [x for _, x in ss]
    rows.append(r)
print(len(rows), "debates", len(flat), "sentences; median per side", np.median([x[1] for r in rows for x in r["sides"]]), flush=True)
t = time.time(); E = load_encoder(D)(flat); print(f"{time.time()-t:.0f}s"); np.save(f"{D}/iq2/E.npy", E.astype(np.float16)); pickle.dump(rows, open(f"{D}/iq2/rows.pkl", "wb"))
