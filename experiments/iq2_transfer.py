"""English-only transfer experiment. IQ2 is opened only by evaluate()."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score
from common import sentences, tf

HOLD = {"Cell phones at school", "Driverless cars", "Community service"}
ROLES = ["Position", "Evidence", "Rebuttal"]
LEVELS = ["Ineffective", "Adequate", "Effective"]


def pool(scores, k):
    # k=0 uses all fragments
    return np.sort(scores, axis=0)[-k:].mean(axis=0)


def score(model, x):
    p = np.concatenate([model(x[i:i+512].toarray(), training=False).numpy()
                        for i in range(0, x.shape[0], 512)])
    # Joint probabilities of discourse role and effectiveness
    p = p[:, :9].reshape(-1, 3, 3)
    return (p * [[1, 2, 2], [1, 1, 2], [1, 1, 2]]).sum(2)


def train(d):
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    data = pd.read_csv(d / "train.bin", usecols=["essay_id_comp", "prompt_name",
        "discourse_text", "discourse_type", "discourse_effectiveness"]).dropna()
    valid = data.prompt_name.isin(HOLD)
    tr, va = data[~valid], data[valid].reset_index(drop=True)
    assert set(tr.essay_id_comp).isdisjoint(va.essay_id_comp)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=6000,
                          sublinear_tf=True, dtype=np.float32)
    x = vec.fit_transform(tr.discourse_text)
    y = np.array([3*ROLES.index(r)+LEVELS.index(e) if r in ROLES else 9
                  for r, e in zip(tr.discourse_type, tr.discourse_effectiveness)])
    net = tf.keras.Sequential([tf.keras.Input((x.shape[1],)),
        tf.keras.layers.Dense(96, activation="relu"), tf.keras.layers.Dropout(.3),
        tf.keras.layers.Dense(10, activation="softmax")])
    net.compile(tf.keras.optimizers.Adam(.003), "sparse_categorical_crossentropy")
    rng = np.random.default_rng(42)
    print("train/validation", len(tr), len(va), flush=True)
    for epoch in range(6):
        order = rng.permutation(len(y))
        net.reset_metrics()
        for i in range(0, len(y), 512):
            idx = order[i:i+512]
            loss = net.train_on_batch(x[idx].toarray(), y[idx])
        print(epoch+1, float(loss), flush=True)
    net.save(d / "net.keras")
    (d / "vocab.json").write_text(json.dumps(vec.get_feature_names_out().tolist()))
    np.save(d / "idf.npy", vec.idf_)
    pred = score(net, vec.transform(va.discourse_text))
    labels, groups = [], []
    for _, g in va.groupby("essay_id_comp"):
        roles = set(g.discourse_type)
        groups.append(g.index.to_numpy())
        row = []
        for role in ROLES:
            levels = set(g.discourse_effectiveness[g.discourse_type == role])
            value = int(bool(levels)) + int("Effective" in levels or
                        (role == "Position" and "Adequate" in levels))
            if role == "Evidence" and "Claim" in roles:
                value = max(value, 1)
            if role == "Rebuttal" and "Counterclaim" not in roles:
                value = -1
            row.append(value)
        labels.append(row)
    labels = np.array(labels)
    options = []
    for k in (0, 1, 3):
        raw = np.array([pool(pred[ix], k) for ix in groups])
        cuts, quality = [], []
        for p, target in zip(raw.T, labels.T):
            m = target >= 0
            grid = np.unique(np.quantile(p[m], np.arange(.05, 1, .05)))
            q, a, b = max((cohen_kappa_score(target[m], np.digitize(p[m], [a,b]),
                              weights="quadratic"), a, b) for a in grid for b in grid if a < b)
            quality.append(q)
            cuts.append([a,b])
        print("validation", k, quality, flush=True)
        options.append((np.mean(quality), k, cuts))
    _, k, cuts = max(options)
    (d / "config.json").write_text(json.dumps(dict(k=k, cuts=cuts)))





def read_sides(path):
    debates = {}
    with path.open(encoding="utf8") as f:
        for line in f:
            u = json.loads(line)
            side = u["meta"]["speakertype"]
            if side in ("for", "against"):
                sides = debates.setdefault(u["root"], {})
                sides.setdefault(side, []).extend(sentences(u["text"]))
    return debates


def verdict(a, b):
    delta = sum(a) - sum(b)
    return "for" if delta > 0 else "against" if delta < 0 else "tie"


def evaluate(d):
    cfg = json.loads((d / "config.json").read_text())
    print(cfg)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32,
                          vocabulary=json.loads((d / "vocab.json").read_text()))
    vec.idf_ = np.load(d / "idf.npy")
    model = tf.keras.models.load_model(d / "net.keras", compile=False)
    base = d / "iq2-corpus"
    debates = read_sides(base / "utterances.jsonl")
    predictions = {}
    for cid, sides in debates.items():
        raw, grades = [], []
        for s in ("for", "against"):
            values = pool(score(model, vec.transform(sides[s])), cfg["k"])
            raw.append(values.tolist())
            grades.append([int(np.digitize(v, t)) for v, t in zip(values, cfg["cuts"])])
        predictions[cid] = dict(raw=raw, grades=grades, continuous=verdict(*raw),
                                integer=verdict(*grades))
    truth = json.loads((base / "conversations.json").read_text(encoding="utf8"))
    assert set(predictions) == set(truth)
    results = [dict(id=i, winner=truth[i]["winner"], **p) for i,p in predictions.items()
               if truth[i]["winner"] != "tie"]
    assert len(results) == 105 and all(r["winner"] in ("for","against") for r in results)
    (d / "results.json").write_text(json.dumps(results, indent=2))
    for col in ["continuous", "integer"]:
        n = len(results)
        hits = sum(r[col] == r["winner"] for r in results)
        p, z = hits/n, 1.96
        mid = (p + z*z/(2*n))/(1+z*z/n)
        radius = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
        print(col, hits, n, p, mid-radius, mid+radius)
        print(pd.crosstab(pd.Series([r["winner"] for r in results]),
                          pd.Series([r[col] for r in results])))


if __name__ == "__main__":
    {"train": train, "evaluate": evaluate}[sys.argv[1]](Path(sys.argv[2]))
