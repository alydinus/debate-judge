"""Audit proposed clusters against separate local reference turns."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def overlap(a,b,c,d):
    return max(0., min(b,d)-max(a,c))


def audit(segments, enroll, turns, anchored=False):
    # Map clusters to roles using enrollment only.
    matrix = np.zeros((5,5))
    for role,a,b in enroll:
        for c,d,k in segments:
            if 0 <= k < 5:
                matrix[k,role] += overlap(a,b,c,d)
    rows,cols = linear_sum_assignment(-matrix)
    mapping = {int(k):int(r) for k,r in zip(rows,cols) if matrix[k,r] > 0}
    if anchored:
        mapping = {k:k for k in range(5)}
    out = dict(total=0, assigned=0, correct_side=0, host_false=0, mixed_assigned=0,
               participant_total=0, host_total=0, mixed_total=0)
    side = [0,1,1,2,2]
    for role,a,b,kind in turns:
        if any(overlap(a,b,c,d)>0 for _,c,d in enroll):
            raise ValueError("evaluation overlaps enrollment")
        out["total"] += 1
        out["participant_total"] += role > 0
        out["host_total"] += role == 0
        out["mixed_total"] += role < 0
        votes = np.zeros(5)
        for c,d,k in segments:
            if 0 <= k < 5 and k in mapping:
                votes[mapping[k]] += overlap(a,b,c,d)
        p = int(votes.argmax()) if votes.max() > .6*(b-a) else -1
        out["assigned"] += p > 0
        out["correct_side"] += p > 0 and role > 0 and side[p] == side[role]
        out["host_false"] += p > 0 and role == 0
        out["mixed_assigned"] += p > 0 and role < 0
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for path in sorted([*root.glob("*.candidates.json"), *root.glob("*.anchored.json"),
                        *root.glob("*.multi.json")]):
        n = path.name.split(".")[0]
        ref = root/f"{n}.turns.json"
        if ref.exists():
            spec = json.loads(ref.read_text())
            result = json.loads(path.read_text())
            print(n,path.name.split(".")[1],audit(result["segments"],spec["enroll"],
                  spec["turns"],anchored=path.name.split(".")[1] in ("anchored","multi")))
