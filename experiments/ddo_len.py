import json, sys
D = sys.argv[1]; d = [o for o in json.load(open(f"{D}/ddo/clean.json")) if abs(o["pro"]-o["con"]) >= 2]
def n(o, s): return sum(len(t.split()) for a, t in o["turns"] if a == s)
for lo in (0.5, 0.67, 0.75, 0.8, 0.9):
    m = [o for o in d if lo <= n(o, "Pro")/n(o, "Con") <= 1/lo]
    last = sum((o["turns"][-1][0] == "Con") == (o["con"] > o["pro"]) for o in m)/len(m)
    print(f"ratio >= {lo}: {len(m)} debates | who wrote more {sum((n(o,'Con')>n(o,'Pro'))==(o['con']>o['pro']) for o in m)/len(m):.3f} | always Con {sum(o['con']>o['pro'] for o in m)/len(m):.3f} | who spoke last {last:.3f} | margin>=3: {sum(abs(o['pro']-o['con'])>=3 for o in m)}")
