"""Count windows removed by the reference-overlap correction without audio."""
import json
import sys
from pathlib import Path

import numpy as np
from iq2_short import intersects, truth_at


def counts(spec, seconds, hop):
    groups = ("speeches", "discussion", "host", "audience")
    spans = sum([spec.get(g, []) for g in ("enroll", *groups)], [])
    starts = np.array(sorted({i for _,a,b in spans
                     for i in range(int(np.ceil(a/hop))*hop,b-seconds+1,hop)}))
    old = truth_at(starts, seconds, spec["enroll"]) >= 0
    overlap = intersects(starts, seconds, spec["enroll"])
    result = {}
    for group in groups:
        reviewed = truth_at(starts, seconds, spec.get(group, [])) >= 0
        result[group] = {"previously_scored": int((reviewed & ~old).sum()),
                         "newly_excluded": int((reviewed & ~old & overlap).sum())}
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for episode in ("145", "148", "149"):
        spec = json.loads((root/(episode+".review.json")).read_text())
        for seconds,hop in ((6,6),(2,1),(3,1)):
            print(episode,seconds,counts(spec,seconds,hop))
