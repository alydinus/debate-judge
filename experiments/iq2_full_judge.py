"""Evaluate a shared three-criterion judge on reviewed local speech spans."""
import json
import re
import sys
from pathlib import Path

import numpy as np

from iq2_audio import CUE, EVENT, archive, features, fit, predict, tf
from iq2_dialogue_candidates import STOP
from iq2_response import normalized, redact, shingles


def extract(parts, spans, names):
    """Sample four blocks from reviewed, non-overlapping speech intervals."""
    words = []
    previous = -1
    # Once an explicit result announcement begins, later speech is ineligible.
    stop = next((a for a,b,text in parts if STOP.search(text) or
                 re.search(r"\b(?:(?:second vote|final results|final tally) "
                           r"(?:was|were|is|are)|(?:winner|winning team) (?:is|was))\b",
                           text, re.I)),
                float("inf"))
    for start, end in spans:
        if not 0 <= start < end <= stop or start < previous:
            raise ValueError("invalid or overlapping speech spans")
        previous = end
        for a, b, text in parts:
            # Reject partial intersections with a boundary.
            if start <= a and b <= end and not EVENT.search(text) and not CUE.search(text):
                words.extend(re.findall(r"[a-z]+", redact(text, names).lower()))
    if len(words) < 100:
        raise ValueError("insufficient clean speech")
    starts = np.linspace(0, len(words)-25, 4).astype(int)
    return [" ".join(words[i:i+25]) for i in starts]


def load_reviewed(root, ids):
    data = []
    for n in ids:
        spec = json.loads((root/f"{n}.judge.json").read_text(encoding="utf-8"))
        if spec.get("status") != "reviewed_text":
            raise ValueError("reviewed side attribution required")
        parts = json.loads((root/f"{n}.full.json").read_text(encoding="utf-8"))
        sides = spec["sides"]
        if len(sides) != 2:
            raise ValueError("two sides required")
        if any(max(a,c) < min(b,d) for a,b in sides[0] for c,d in sides[1]):
            raise ValueError("side overlap")
        data.append([extract(parts, side, spec["names"]) for side in sides])
    return data


def check_text_split(train, test):
    a = [" ".join(side) for pair in train for side in pair]
    b = [" ".join(side) for pair in test for side in pair]
    if {normalized(t) for t in a} & {normalized(t) for t in b}:
        raise ValueError("duplicate speech across folds")
    if set().union(*(shingles(t) for t in a)) & set().union(*(shingles(t) for t in b)):
        raise ValueError("shared eight-word sequence across folds")


def text_groups(full, closing):
    """Keep episodes sharing an eight-word sequence in the same fold."""
    parent = list(range(len(full)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    seen = {}
    for i, pairs in enumerate(zip(full, closing)):
        tokens = set().union(*(shingles(" ".join(side))
                               for pair in pairs for side in pair))
        for token in tokens:
            if token in seen:
                parent[root(i)] = root(seen[token])
            else:
                seen[token] = i
    return np.array([root(i) for i in range(len(full))])


def held_predictions(full, closing, y, groups=None):
    """Each fold excludes entire text groups from fitting and normalization."""
    if len(y) < 3 or len(full) != len(y) or len(closing) != len(y):
        raise ValueError("inconsistent episode arrays")
    groups = np.arange(len(y)) if groups is None else np.asarray(groups)
    if len(groups) != len(y) or len(set(groups)) < 3:
        raise ValueError("insufficient independent groups")
    predictions = {k: [] for k in ("closing", "full", "combined")}
    for i in range(len(y)):
        keep = groups != groups[i]
        for name, x, target in (
                ("closing", closing[keep], y[keep]),
                ("full", full[keep], y[keep]),
                ("combined", np.concatenate([closing[keep], full[keep]]),
                 np.tile(y[keep], 2))):
            cfg = fit(x, target, .35, .1)
            grades = predict(full[i:i+1], cfg)
            reverse = predict(full[i:i+1, ::-1], cfg)
            np.testing.assert_allclose(grades[:, ::-1], reverse, atol=1e-6)
            predictions[name].append(25*(grades[0,0]-grades[0,1]).sum())
    return {k: np.array(v) for k,v in predictions.items()}


def run(root, archive_root, ids):
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate episode")
    tf.config.experimental.enable_op_determinism()
    full = load_reviewed(root, ids)
    closing_all, targets = archive(archive_root, "all.txt")
    manifest = [line.split() for line in (archive_root/"all.txt").read_text().splitlines()
                if line.strip()]
    index = {int(row[0]): i for i,row in enumerate(manifest)}
    if len(index) != len(manifest) or set(ids)-set(index):
        raise ValueError("invalid archive IDs")
    closing = [closing_all[index[n]] for n in ids]
    y = targets[[index[n] for n in ids]]
    groups = text_groups(full, closing)
    for group in set(groups):
        train = [pair for j in range(len(ids)) if groups[j] != group
                 for pair in (full[j], closing[j])]
        test = [pair for j in range(len(ids)) if groups[j] == group
                for pair in (full[j], closing[j])]
        check_text_split(train, test)
    x, c = features(archive_root, full), features(archive_root, closing)
    print("text groups", len(set(groups)), flush=True)
    for name, p in held_predictions(x, c, y, groups).items():
        correct = int((np.sign(p)==np.sign(y)).sum())
        print(name, "correct", correct, "of", len(y), "MAE",
              round(float(np.abs(p-y).mean()), 4), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), list(map(int, sys.argv[3:])))
