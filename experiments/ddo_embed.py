import sys, json, time, pickle; sys.path.insert(0, sys.argv[2])
from common import *
D, CAP = sys.argv[1], 80
def w(o, s): return sum(len(t.split()) for a, t in o["turns"] if a == s)
d = [o for o in json.load(open(f"{D}/ddo/clean.json")) if abs(o["pro"]-o["con"]) >= 2 and 0.67 <= w(o, "Pro")/w(o, "Con") <= 1/0.67]
rows, flat = [], []
for o in d:
    first = o["turns"][0][0]; r = {"y": int((o["pro"] > o["con"]) == (first == "Pro")), "firstpro": first == "Pro", "last1": o["turns"][-1][0] == first, "w1": w(o, first), "w2": w(o, "Con" if first == "Pro" else "Pro"), "sides": []}
    for s in (first, "Con" if first == "Pro" else "Pro"):
        ss = [(k, x) for k, (a, t) in enumerate(o["turns"]) if a == s for x in sentences(t)]
        if len(ss) > CAP: ss = [ss[i] for i in np.linspace(0, len(ss)-1, CAP).astype(int)]
        r["sides"].append((len(flat), len(ss), [k for k, _ in ss])); flat += [x for _, x in ss]
    if min(x[1] for x in r["sides"]) >= 5: rows.append(r)
print(len(rows), "debates", len(flat), "sentences", flush=True); embed = load_encoder(D); t = time.time(); E = embed(flat); print(f"{len(flat)/(time.time()-t):.0f} sentences/s, {time.time()-t:.0f}s", flush=True)
np.save(f"{D}/ddo/E.npy", E.astype(np.float16)); pickle.dump(rows, open(f"{D}/ddo/rows.pkl", "wb"))
