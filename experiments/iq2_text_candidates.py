"""Propose local question/response boundaries for text review."""
import json
import re
import sys
from pathlib import Path

from iq2_audio import CUE, EVENT
from iq2_dialogue_candidates import STOP


def propose(parts, max_gap=15):
    """Return unverified timestamp pairs. No speaker or outcome labels are inferred."""
    candidates = []
    for i, (a, b, question) in enumerate(parts[:-1]):
        if STOP.search(question):
            break
        if EVENT.search(question) or CUE.search(question) or not question.rstrip().endswith("?"):
            continue
        c, d, answer = parts[i+1]
        if (not 0 <= a <= b <= c <= d or c-b > max_gap or
                STOP.search(answer) or EVENT.search(answer) or CUE.search(answer)):
            continue
        if len(re.findall(r"\b\w+\b", answer)) < 8:
            continue
        candidates.append(dict(question=[a,b], response=[c,d],
                               status="unverified"))
    return candidates


def run(root, ids):
    for n in dict.fromkeys(ids):
        parts = json.loads((root/f"{n}.full.json").read_text(encoding="utf-8"))
        candidates = propose(parts)
        target = root/f"{n}.text_candidates.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(candidates), encoding="utf-8")
        temporary.replace(target)
        print(n, "unverified", len(candidates))


if __name__ == "__main__":
    run(Path(sys.argv[1]), list(map(int, sys.argv[2:])))
