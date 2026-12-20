"""Propose local speaker clusters and response links for manual review."""
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer

from iq2_audio import EVENT
from iq2_voice import decode
from iq2_turns import vectors
from iq2_short import centers, classify, truth_at

STOP = re.compile(r"that concludes (round (three|3)|our debate|the debate)|"
                  r"final results|second vote was|our winners|"
                  r"concludes round three|closing statements.*concludes", re.I)


def before_results(parts):
    kept = []
    for a,b,t in parts:
        if STOP.search(t):
            break
        if not EVENT.search(t) and b-a >= 3:
            kept.append((a,b,t))
    return kept


def link(parts, clusters, threshold=.12):
    """Propose the most similar preceding different-speaker segment."""
    if not parts:
        return []
    x = TfidfVectorizer(stop_words="english").fit_transform([p[2] for p in parts])
    links = []
    for i,(a,b,_) in enumerate(parts):
        if clusters[i] < 0:
            continue
        candidates = [j for j in range(i) if clusters[j] != clusters[i]
                      and clusters[j] >= 0
                      and 0 <= a-parts[j][1] <= 90]
        if not candidates:
            continue
        scores = (x[i] @ x[candidates].T).toarray().ravel()
        order = np.argsort(scores)[::-1]
        best = order[0]
        margin = scores[best]-(scores[order[1]] if len(order)>1 else 0)
        if scores[best] >= threshold and margin >= .03:
            links.append([int(candidates[best]),i,float(scores[best]),float(margin)])
    return links


def propose(root, n, model):
    target = root/f"{n}.candidates.json"
    parts = before_results(json.loads((root/f"{n}.full.json").read_text()))
    if len(parts) < 5:
        raise ValueError("insufficient segments")
    audio = decode(root/f"{n}.mp3")
    starts = np.array([a for a,b,t in parts])
    v = vectors(audio,model,starts,3)
    labels = AgglomerativeClustering(n_clusters=5,metric="cosine",
                                    linkage="average").fit_predict(v)
    # Cluster IDs have no side or host meaning until reviewed.
    result = dict(status="automatic_unverified",
                  segments=[[a,b,int(k)] for (a,b,_),k in zip(parts,labels)],
                  links=link(parts,labels))
    target.write_text(json.dumps(result))
    return len(parts),len(result["links"])


def window_decision(predictions):
    p = np.asarray(predictions)
    if not len(p) or len(set(p[p >= 0].tolist())) != 1:
        return -1
    k = int(p[p >= 0][0])
    return k if np.sum(p == k) > .6*len(p) else -1


def anchored(root, n, model, multi=False):
    """Use independently reviewed voice references when available."""
    spec = json.loads((root/f"{n}.turns.json").read_text())
    parts = before_results(json.loads((root/f"{n}.full.json").read_text()))
    audio = decode(root/f"{n}.mp3")
    enroll = spec["enroll"]
    starts = np.array([t for _,a,b in enroll for t in np.arange(a,b-3+.001,1)])
    labels = truth_at(starts,3,enroll)
    c = centers(vectors(audio,model,starts,3),labels)
    if multi:
        windows = [np.arange(a,b-3+.001,3) for a,b,_ in parts]
        starts = np.concatenate(windows)
        raw = classify(vectors(audio,model,starts,3),c,.6,.15)
        p = []
        offset = 0
        for w in windows:
            p.append(window_decision(raw[offset:offset+len(w)]))
            offset += len(w)
    else:
        p = classify(vectors(audio,model,np.array([a for a,_,_ in parts]),3),c,.6,.15)
    # Exclude any segment intersecting enrollment, including partial overlap.
    p = [int(k) if not any(max(a,c)<min(b,d) for _,c,d in enroll) else -1
         for (a,b,_),k in zip(parts,p)]
    result = dict(status="automatic_unverified",
                  segments=[[a,b,k] for (a,b,_),k in zip(parts,p)],
                  links=link(parts,p))
    (root/f"{n}.{'multi' if multi else 'anchored'}.json").write_text(json.dumps(result))
    return len(parts),sum(k>=0 for k in p)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for n in map(int,sys.argv[3:]):
        print(n,propose(root,n,Path(sys.argv[2])),flush=True)
