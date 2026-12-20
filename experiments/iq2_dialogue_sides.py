"""Explore side anchors from reviewed closing spans for local cluster proposals."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from iq2_audio import EVENT, CUE


def side_map(parts, clusters, closing):
    """Return provisional cluster sides using only closing anchor text."""
    texts = [t for _,_,t in parts]
    anchors = [" ".join(t for t in side if not EVENT.search(t) and not CUE.search(t))
               for side in closing]
    if any(not t.strip() for t in anchors):
        raise ValueError("empty closing anchor")
    x = TfidfVectorizer(stop_words="english").fit_transform(texts+anchors)
    sim = (x[:-2] @ x[-2:].T).toarray()
    scores = np.zeros((5,2))
    for (a,b,_),k,row in zip(parts,clusters,sim):
        # Only use the last ten minutes as possible closing anchors.
        if parts[-1][1]-a > 600 or k < 0:
            continue
        best = int(row.argmax())
        if row[best] >= .1 and abs(row[0]-row[1]) >= .05:
            scores[k,best] += 1
    mapping = {}
    for k,row in enumerate(scores):
        if row.sum() >= 2 and row.max()/row.sum() >= .8:
            mapping[k] = int(row.argmax())+1
    return mapping


def run(root, archive, ids):
    cuts = {int(t.split()[0]):list(map(int,t.split()[1:5]))
            for t in (archive/"all.txt").read_text().splitlines() if t.strip()}
    for n in ids:
        raw = json.loads((archive/f"{n}.json").read_text())
        a,b,c,d = cuts[n]
        closing = [[t for _,t in raw[a:b]], [t for _,t in raw[c:d]]]
        full = json.loads((root/f"{n}.full.json").read_text())
        from iq2_dialogue_candidates import before_results
        parts = before_results(full)
        candidate = json.loads((root/f"{n}.candidates.json").read_text())
        seg = candidate["segments"]
        if len(seg) != len(parts):
            raise ValueError("candidate segmentation mismatch")
        mapping = side_map(parts,[k for _,_,k in seg],closing)
        ref = root/f"{n}.turns.json"
        if not ref.exists():
            print(n,"mapped clusters",len(mapping),"no independent turn labels")
            continue
        correct = assigned = total = 0
        for role,a,b,kind in json.loads(ref.read_text())["turns"]:
            if kind != "discussion" or role <= 0 or b >= parts[-1][1]-600:
                continue
            total += 1
            votes = np.zeros(2)
            for c,d,k in seg:
                if k in mapping:
                    votes[mapping[k]-1] += max(0,min(b,d)-max(a,c))
            if votes.max() > .6*(b-a):
                assigned += 1
                correct += int(votes.argmax()+1 == (1 if role in (1,2) else 2))
        print(n,"mapped clusters",len(mapping),"turns",total,
              "assigned",assigned,"correct",correct)


if __name__ == "__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),list(map(int,sys.argv[3:])))
