"""Train a response matcher and calibrate rubric aggregation outside IQ2."""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.metrics import roc_auc_score

from iq2_transfer import HOLD, sentences, tf

# Conservatively discard voting instructions, results and audience cues.
EVENT = re.compile(r"\b(vot\w*|poll\w*|winner\w*|won|wins?|loser\w*|lost|"
                   r"results?|ballots?|applause|laughter|cheers?|booing|"
                   r"percent\w*|majority|forfeit\w*)\b|%", re.I)
HASH = HashingVectorizer(stop_words="english", n_features=2**20, binary=True,
                         norm=None, alternate_sign=False, dtype=np.float32)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def overlaps(n, m, shared):
    return np.stack([shared / np.sqrt(n*m), shared / n, shared / m,
                     np.log1p(shared)], axis=-1).astype("float32")


def aligned(a, b):
    x, y = HASH.transform(a), HASH.transform(b)
    return overlaps(x.getnnz(1).clip(1), y.getnnz(1).clip(1),
                    x.multiply(y).sum(1).A1)


def pairs(d):
    cols = ["essay_id_comp", "discourse_type", "discourse_text", "prompt_name",
            "hierarchical_label", "discourse_start"]
    data = pd.read_csv(d/"train.bin", usecols=cols).sort_values(
        ["essay_id_comp", "discourse_start"])
    prev = data.shift()
    use = ((prev.essay_id_comp == data.essay_id_comp) &
           (prev.discourse_type == "Counterclaim") &
           (data.discourse_type == "Rebuttal") &
           (data.hierarchical_label == "Counterclaim"))
    data["argument"] = prev.discourse_text
    # Rounded IDs are ambiguous. Keep only adjacent pairs, swap arguments
    # across essays of the same prompt for the contrastive examples.
    rows = []
    for topic, g in data[use].groupby("prompt_name"):
        g = g.drop_duplicates("essay_id_comp")
        if len(g) < 2:
            continue
        a, b = g.argument.tolist(), g.discourse_text.tolist()
        rows.append((topic in HOLD, aligned(a, b), aligned(a[1:]+a[:1], b)))
    def split(valid):
        pos, neg = [np.vstack([row[j] for row in rows if row[0] == valid])
                    for j in (1, 2)]
        return np.vstack([pos, neg]), np.repeat([1., 0.], len(pos))
    x, y = split(False)
    v, w = split(True)
    tf.keras.utils.set_random_seed(123)
    tf.config.experimental.enable_op_determinism()
    model = tf.keras.Sequential([tf.keras.Input((4,)),
        tf.keras.layers.Dense(12, activation="tanh"),
        tf.keras.layers.Dense(1, activation="sigmoid")])
    model.compile(tf.keras.optimizers.Adam(.01), "binary_crossentropy")
    rng = np.random.default_rng(123)
    for _ in range(20):
        for ix in np.array_split(rng.permutation(len(y)), 40):
            model.train_on_batch(x[ix], y[ix])
    print("pairs", len(y)//2, len(w)//2, "AUC",
          roc_auc_score(w, model(v).numpy().ravel()), flush=True)
    model.save(d/"matcher.keras")


def extract(turns, names):
    return [(i, names.index(s), text) for i, (s, t) in enumerate(turns)
            if s in names for text in sentences(t) if not EVENT.search(text)]


def links(rows):
    # Retrieve the closest content-word match from up to 20 earlier
    # sentences by the opponent. No same-turn, own or future matches.
    x = HASH.transform([r[2] for r in rows])
    n = x.getnnz(1).clip(1)
    ti, side = np.array([r[:2] for r in rows]).T
    counts = np.cumsum(np.eye(2, dtype=int)[side], axis=0)
    gap = counts[np.arange(len(rows)), 1-side][:, None] - counts[np.arange(len(rows)), side]
    mask = (ti[:, None] > ti) & (side[:, None] != side) & (gap < 20)
    shared = (x @ x.T).toarray()
    j = np.where(mask, shared / np.sqrt(n), -1).argmax(1)
    return overlaps(n[j], n, shared[np.arange(len(n)), j]), mask.any(1)


class Judge:
    def __init__(self, d):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
            dtype=np.float32, vocabulary=json.loads((d/"vocab.json").read_text()))
        self.vec.idf_ = np.load(d/"idf.npy")
        self.role = tf.keras.models.load_model(d/"net.keras", compile=False)
        self.matcher = tf.keras.models.load_model(d/"matcher.keras", compile=False)

    def batch(self, debates):
        rows = sum(debates, [])
        x = self.vec.transform([r[2] for r in rows])
        # Sparse first layer of the frozen PERSUADE model (dropout off).
        kernel, bias = self.role.layers[0].get_weights()
        hidden = np.maximum(x @ kernel + bias, 0)
        p = self.role.layers[-1](hidden).numpy()[:, :9].reshape(-1, 3, 3)
        scores = (p * [[1, 2, 2], [1, 1, 2], [1, 1, 2]]).sum(2)
        features, eligible = zip(*(links(r) for r in debates))
        strength = self.matcher(np.vstack(features)).numpy().ravel()
        scores[:, 2] *= strength * np.concatenate(eligible)
        offset = 0
        for debate in debates:
            sides = np.array([r[1] for r in debate])
            part = scores[offset:offset+len(debate)]
            yield np.stack([aggregate(part[sides == s]) for s in (0, 1)])
            offset += len(debate)

    def run(self, debates):
        return np.stack([x for i in range(0, len(debates), 32)
                         for x in self.batch(debates[i:i+32])])


def aggregate(x):
    # Plain mean, mean of strongest quarter and winsorized mean.
    ordered = np.sort(x, axis=0)
    return np.stack([x.mean(0), ordered[-int(np.ceil(len(x)/4)):].mean(0),
                     np.minimum(x, np.quantile(x, .9, axis=0)).mean(0)])


def ddo(d):
    debates, labels, folds = [], [], []
    for obj in json.loads((d/"ddo/clean.json").read_text(encoding="utf8")):
        if abs(obj["pro"] - obj["con"]) < 2:
            continue
        turns = obj["turns"]
        names = ("Pro", "Con")
        a, b = [sum(len(t.split()) for s, t in turns if s == side) for side in names]
        if not .67 <= a/b <= 1/.67:
            continue
        rows = extract(turns, names)
        if min(sum(r[1] == s for r in rows) for s in (0, 1)) < 5:
            continue
        key = re.sub(r"\W+", "", (obj["title"] or "").lower())
        folds.append(int(hashlib.sha256(key.encode()).hexdigest(), 16) % 5)
        debates.append(rows)
        labels.append(int(np.sign(obj["pro"]-obj["con"])))
    print("DDO", len(debates), flush=True)
    return Judge(d).run(debates), np.array(labels), np.array(folds)


FILES = ("net.keras", "vocab.json", "idf.npy", "matcher.keras")
METHODS = ("mean", "upper_quarter", "winsor90")


def calibrate(x):
    q1, center, q3 = np.quantile(np.log(x.clip(1e-10)), [.25, .5, .75], axis=(0, 1))
    return dict(center=center.tolist(), scale=((q3-q1)/(2*np.log(3))).tolist())


def apply(x, cfg):
    z = (np.log(x.clip(1e-10)) - cfg["center"]) / cfg["scale"]
    raw = 2 / (1+np.exp(-z))
    return raw, np.floor(raw+.5).astype(int)


def outcomes(scores):
    return np.sign(scores[:, 0].sum(1)-scores[:, 1].sum(1)).astype(int)


def choose(d, x, y, fold):
    # Calibration: 60%, model selection: 20%, final DDO audit: 20%.
    cal, dev, audit = fold < 3, fold == 3, fold == 4
    print("split", cal.sum(), dev.sum(), audit.sum())
    options = []
    for i, name in enumerate(METHODS):
        cfg = dict(method=i, **calibrate(x[cal, :, i]))
        raw, grades = apply(x[dev, :, i], cfg)
        hits = [(outcomes(s) == y[dev]).sum().item() for s in (raw, grades)]
        print(name, hits, "ties", sum(outcomes(grades) == 0))
        options.append((hits, -i, cfg))
    cfg = max(options)[2]
    cfg["files"] = {f: fingerprint(d/f) for f in FILES}
    cfg["source"] = fingerprint(Path(__file__))
    path = d/"pairs.json"
    path.write_text(json.dumps(cfg, indent=2))
    print("frozen", METHODS[cfg["method"]], fingerprint(path))
    raw, grades = apply(x[audit, :, cfg["method"]], cfg)
    print("audit", [(outcomes(s) == y[audit]).sum() for s in (raw, grades)],
          "ties", sum(outcomes(grades) == 0), "Con", sum(y[audit] == -1))


def evaluate(d):
    cfg = json.loads((d/"pairs.json").read_text())
    assert cfg["source"] == fingerprint(Path(__file__))
    assert cfg["files"] == {f: fingerprint(d/f) for f in FILES}
    base = d/"iq2-corpus"
    turns = {}
    names = ("for", "against")
    with (base/"utterances.jsonl").open(encoding="utf8") as f:
        for line in f:
            u = json.loads(line)
            s = u["meta"]["speakertype"]
            if s in names:
                turns.setdefault(u["root"], []).append((s, u["text"]))
    debates = [extract(t, names) for t in turns.values()]
    x = Judge(d).run(debates)
    raw, grades = apply(x[:, :, cfg["method"]], cfg)
    pred = np.stack([outcomes(raw), outcomes(grades)], axis=1)
    truth = json.loads((base/"conversations.json").read_text(encoding="utf8"))
    assert set(turns) == set(truth)
    y = np.array([{"for": 1, "against": -1, "tie": 0}[truth[k]["winner"]] for k in turns])
    keep = y != 0
    assert keep.sum() == 105
    result = [dict(id=k, raw=raw[i].tolist(), grades=grades[i].tolist(),
                   prediction=pred[i].tolist(), winner=int(y[i]))
              for i, k in enumerate(turns) if keep[i]]
    (d/"pairs-results.json").write_text(json.dumps(result, indent=2))
    print("correct", (pred[keep] == y[keep, None]).sum(0), "ties", (pred[keep] == 0).sum(0))
    for p in pred[keep].T:
        print(pd.crosstab(y[keep], p))
    print("grades 0/1/2", [(grades[keep] == j).sum((0, 1)).tolist() for j in range(3)])


def train(d):
    pairs(d)
    choose(d, *ddo(d))


if __name__ == "__main__":
    {"train": train, "evaluate": evaluate}[sys.argv[1]](Path(sys.argv[2]))
