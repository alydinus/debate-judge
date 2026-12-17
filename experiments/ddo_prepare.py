import json, re, sys, collections, statistics as st
D = sys.argv[1]; d = json.load(open(f"{D}/ddo/debates.json")); print("debates", len(d))
x = next(iter(d.values())); print({k: (str(v)[:70]) for k, v in x.items() if k not in ("comments", "rounds", "votes")})
out, stat = [], collections.Counter()
KEY = "Made more convincing arguments"
for name, x in d.items():
    pos = {x.get("participant_1_name"): x.get("participant_1_position"), x.get("participant_2_name"): x.get("participant_2_position")}
    c = collections.Counter()
    for v in x.get("votes") or []:
        for who, m in (v.get("votes_map") or {}).items():
            if isinstance(m, dict) and m.get(KEY): c["Tie" if who == "Tied" else pos.get(who, "?")] += 1
    turns = [(t.get("side"), (t.get("text") or "").strip()) for r in x.get("rounds") or [] for t in r]
    words = collections.Counter(); nturn = collections.Counter(); forfeit = False
    for s, t in turns:
        n = len(t.split()); words[s] += n; nturn[s] += n >= 25
        if n < 25 and re.search(r"forfeit", t, re.I): forfeit = True
    tot = c["Pro"] + c["Con"] + c["Tie"]; stat["any votes"] += tot > 0; stat[">=3 votes"] += tot >= 3
    if tot < 3: continue
    if forfeit or x.get("forfeit_label"): stat["dropped: forfeit"] += 1; continue
    if min(nturn["Pro"], nturn["Con"]) < 2 or min(words["Pro"], words["Con"]) < 150: stat["dropped: too short"] += 1; continue
    m = c["Pro"] - c["Con"]; stat["usable"] += 1; stat["margin>=2"] += abs(m) >= 2; stat["tie"] += m == 0
    out.append({"id": name, "category": x.get("category"), "title": x.get("title"), "pro": c["Pro"], "con": c["Con"], "tie": c["Tie"], "turns": turns})
print(dict(stat)); w = [o for o in out if abs(o["pro"]-o["con"]) >= 2]; print("clear winners:", len(w), "Con wins: %.3f" % (sum(o["con"] > o["pro"] for o in w)/len(w)))
L = [sum(len(t.split()) for _, t in o["turns"]) for o in w]; print("words per debate: median", st.median(L), "p90", sorted(L)[int(.9*len(L))], "max", max(L)); print("first turn side", collections.Counter(o["turns"][0][0] for o in w)); print(collections.Counter(o["category"] for o in w).most_common(8))
longer = sum((sum(len(t) for s, t in o["turns"] if s == "Con") > sum(len(t) for s, t in o["turns"] if s == "Pro")) == (o["con"] > o["pro"]) for o in w)/len(w); print("baseline 'who wrote more': %.3f" % longer)
json.dump(out, open(f"{D}/ddo/clean.json", "w")); print("ids unique", len({o["id"] for o in out}) == len(out))
