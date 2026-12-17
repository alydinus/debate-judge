import sys, pickle, json; sys.path.insert(0, sys.argv[2])
from common import *
import pandas as pd
D = sys.argv[1]; emb = load_encoder(D); d = pd.read_parquet(f"{D}/persuade/elements.parquet"); d["s"] = d.discourse_start.astype(float)
EFF = {"Ineffective": 0, "Adequate": 1, "Effective": 2}; flat, essays = [], []
for eid, g in d.sort_values(["essay_id_comp", "s"]).groupby("essay_id_comp", sort=False):
    el = []
    for t, f, x in zip(g.discourse_type, g.discourse_effectiveness, g.discourse_text):
        ss = [s.strip() for s in SPLIT.split(str(x)) if len(re.findall(r"\w+", s)) >= 3]
        if ss: el.append((t, EFF.get(f, -1), len(flat), len(ss))); flat += ss
    essays.append({"prompt": g.prompt_name.iloc[0], "el": el})
print(len(essays), "essays", len(flat), "sentences"); np.save(f"{D}/persuade/E.npy", emb(flat).astype(np.float16)); pickle.dump(essays, open(f"{D}/persuade/essays.pkl", "wb"))
conv = [json.loads(l) for l in open(f"{D}/iq2/iq2-corpus/utterances.jsonl")]; mod = [s for u in conv if u["meta"]["speakertype"] in ("mod", "host") for s in re.split(r"(?<=[.!?])\s+", u["text"]) if 2 <= len(s.split()) <= 25]
mod = list(dict.fromkeys(mod)); np.random.default_rng(1).shuffle(mod); mod = mod[:12000]; np.save(f"{D}/iq2/mod.npy", emb(mod).astype(np.float16)); print(len(mod), "moderator sentences", mod[:4])
