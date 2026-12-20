"""Compare judge training and inference inputs with episode-group isolation."""
import json
import sys
from pathlib import Path

import numpy as np

from iq2_audio import archive, features, fit, predict, tf
from iq2_full_judge import check_text_split, load_reviewed, text_groups


MODES = ("closing_to_closing", "closing_to_full", "full_to_full",
         "combined_to_full", "combined_to_closing")


def evaluate(full, closing, y, train, test, groups):
    """Fit only on training episodes; use the indicated input for prediction."""
    train, test = np.asarray(train, dtype=int), np.asarray(test, dtype=int)
    if not len(train) or not len(test) or set(groups[train]) & set(groups[test]):
        raise ValueError("empty or overlapping episode groups")
    configs = {
        "closing": fit(closing[train], y[train], .35, .1),
        "full": fit(full[train], y[train], .35, .1),
        "combined": fit(np.concatenate([closing[train], full[train]]),
                        np.tile(y[train], 2), .35, .1),
    }
    result = {}
    for mode in MODES:
        source, destination = mode.split("_to_")
        x = (closing if destination == "closing" else full)[test]
        grades = predict(x, configs[source])
        reverse = predict(x[:, ::-1], configs[source])
        np.testing.assert_allclose(grades[:, ::-1], reverse, atol=1e-6)
        result[mode] = 25 * (grades[:, 0] - grades[:, 1]).sum(axis=-1)
    return result


def grouped_predictions(full, closing, y, groups):
    result = {mode: np.empty(len(y)) for mode in MODES}
    for group in set(groups):
        train = np.flatnonzero(groups != group)
        test = np.flatnonzero(groups == group)
        for mode, values in evaluate(full, closing, y, train, test, groups).items():
            result[mode][test] = values
    return result


def linked_coverage(root, ids):
    """Count only nonoverlapping handoffs wholly inside reviewed opposite sides."""
    counts = dict(pairs=0, episodes=0, eligible=0)
    for n in ids:
        spec = json.loads((root/f"{n}.judge.json").read_text(encoding="utf-8"))
        response = json.loads((root/f"{n}.response.json").read_text(encoding="utf-8"))
        if spec["status"] != "reviewed_text" or response["transcript"] != "full":
            continue
        hits = 0
        for pair in response["pairs"]:
            counts["pairs"] += 1
            q, a = pair["question"][:2], pair["answer"][:2]
            def side(span):
                matches = [i for i, intervals in enumerate(spec["sides"])
                           if any(lo <= span[0] < span[1] <= hi for lo, hi in intervals)]
                return matches[0] if len(matches) == 1 else -1
            sq, sa = side(q), side(a)
            if q[1] <= a[0] and sq >= 0 and sa >= 0 and sq != sa:
                hits += 1
        counts["eligible"] += hits
        counts["episodes"] += hits > 0
    return counts


def run(root, archive_root, old, fresh, grouped=False):
    ids = old + fresh
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate episode")
    tf.config.experimental.enable_op_determinism()
    full = load_reviewed(root, ids)
    all_closing, targets = archive(archive_root, "all.txt")
    rows = [line.split() for line in (archive_root/"all.txt").read_text().splitlines()
            if line.strip()]
    index = {int(row[0]): i for i, row in enumerate(rows)}
    if len(index) != len(rows) or set(ids) - set(index):
        raise ValueError("invalid archive IDs")
    closing = [all_closing[index[n]] for n in ids]
    y = targets[[index[n] for n in ids]]
    groups = text_groups(full, closing)
    for group in set(groups):
        train = [pair for i in range(len(ids)) if groups[i] != group
                 for pair in (full[i], closing[i])]
        test = [pair for i in range(len(ids)) if groups[i] == group
                for pair in (full[i], closing[i])]
        check_text_split(train, test)
    f, c = features(archive_root, full), features(archive_root, closing)
    test = np.arange(len(old), len(ids))
    train = np.array([i for i in range(len(old)) if groups[i] not in groups[test]])
    print("Fresh holdout", len(test), "training", len(train), "groups", len(set(groups)))
    print("Holdout signs + - 0", *(int((np.sign(y[test]) == s).sum()) for s in (1,-1,0)))
    print("Linked coverage", linked_coverage(root, ids))
    for mode, p in evaluate(f, c, y, train, test, groups).items():
        print(mode, int((np.sign(p) == np.sign(y[test])).sum()), "/", len(test),
              "MAE", round(float(np.abs(p-y[test]).mean()), 4), flush=True)
    if grouped:
        k = len(old)
        old_groups = text_groups(full[:k], closing[:k])
        print("Old grouped validation", k, "groups", len(set(old_groups)), flush=True)
        for mode, p in grouped_predictions(f[:k], c[:k], y[:k], old_groups).items():
            print(mode, int((np.sign(p) == np.sign(y[:k])).sum()), "/", k,
                  "MAE", round(float(np.abs(p-y[:k]).mean()), 4), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), list(map(int, sys.argv[3].split(","))),
        list(map(int, sys.argv[4].split(","))), "--grouped" in sys.argv[5:])
