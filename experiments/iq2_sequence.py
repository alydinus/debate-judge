"""Comparative training with side-symmetric features and an external oral check."""
import json
import re
import sys
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from iq2_pairs import Judge, EVENT, links, sentences, tf, fingerprint, outcomes

K = tf.keras
CUES = [set(s.split()) for s in (
    "must should believe propose support oppose need agree position conclusion",
    "because therefore thus hence since consequently reason example evidence fact",
    "data study research report studies statistics according survey found published",
    "however although despite whereas instead yet actually wrong disagree rebuttal",
    "probably maybe might perhaps possibly guess seem seems",
    "well um uh okay basically really just obviously very",
    "first second finally furthermore moreover also another lastly",
    "if then unless otherwise assume suppose consider imagine")]
BAD = re.compile(r"\b(pro|con|affirmative|negative|opposition|proposition|"
                 r"opening|closing|rounds?|audience|judges?|moderator|"
                 r"first speaker|last speaker|motion|victory|defeat\w*|tally|"
                 r"undecided|resolution|points?|score\w*|debate\w*)\b|"
                 r"\[.*?\]|@\w+|\b(for|against) the\b", re.I)


def clean(t):
    return [s.lower() for s in sentences(t) if not EVENT.search(s) and not BAD.search(s)]


def norm(t):
    return re.sub(r"[^a-z0-9]", "", t.lower())


def digest(t):
    return hashlib.sha256(t.encode()).hexdigest()


def argq(d):
    from sklearn.feature_extraction.text import TfidfVectorizer
    tr, dev, test = [pd.read_csv(d/(s+".csv")).drop_duplicates("argument")
                     for s in ("train", "dev", "test")]
    held = set(map(norm, pd.concat([dev, test]).argument))
    tr = tr[~tr.argument.map(norm).isin(held)]
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, dtype=np.float32)
    x = vec.fit_transform(tr.argument)
    y = tr.WA.to_numpy("float32")
    K.utils.set_random_seed(221)
    tf.config.experimental.enable_op_determinism()
    model = K.Sequential([K.Input((x.shape[1],)), K.layers.Dense(48, activation="relu"),
                          K.layers.Dropout(.35), K.layers.Dense(1, activation="sigmoid")])
    model.compile(K.optimizers.Adam(.003), "mse")
    rng = np.random.default_rng(221)
    best = -2
    for ep in range(5):
        for ix in np.array_split(rng.permutation(len(y)), 82):
            model.train_on_batch(x[ix].toarray(), y[ix])
        r = spearmanr(infer(model, vec.transform(dev.argument)).ravel(), dev.WA).statistic
        if r > best:
            best, epoch = r, ep+1
            model.save(d/"quality.keras")
    model = K.models.load_model(d/"quality.keras", compile=False)
    print("ArgQ", len(y), epoch, best,
          spearmanr(infer(model, vec.transform(test.argument)).ravel(), test.WA).statistic)
    (d/"terms.json").write_text(json.dumps(vec.get_feature_names_out().tolist()))
    np.save(d/"weights.npy", vec.idf_)
    oral = pd.read_parquet(d/"speech.parquet", filters=[("source", "=", "Human expert")])
    assert set(oral.source) == {"Human expert"}
    pred = [infer(model, vec.transform(clean(t))).mean() for t in oral.text]
    for col in ("goodopeningspeech", "mostargumentssupport"):
        gold = [np.mean(json.loads(t)) for t in oral[col]]
        print("oral", col, len(pred), spearmanr(pred, gold).statistic)


def infer(model, x):
    kernel, bias = model.layers[0].get_weights()
    return model.layers[-1](np.maximum(x @ kernel + bias, 0)).numpy()


def style(s):
    w = re.findall(r"[a-z]+", s)
    words = set(w)
    n = max(len(w), 1)
    return [len(words & c) for c in CUES] + [float("?" in s), float(bool(re.search(r"\d", s))),
            np.log1p(n), sum(len(t) >= 7 for t in w)/n, len(words)/n]


def rows_for(turns, names):
    return [(i, names.index(a), s) for i, (a, t) in enumerate(turns)
            if a in names for s in clean(t)]


def summarize(rows, f):
    # Four equal progress intervals per side. No timestamps, speaker names,
    # number of turns, first/last speaker flags or zero-padded turns.
    result = []
    for side in (0, 1):
        own = [i for i, r in enumerate(rows) if r[1] == side]
        chunks = np.array_split(own, 4)
        result.append([f[ix].mean(0) for ix in chunks])
    return np.array(result)


class Encoder(Judge):
    def __init__(self, d):
        from sklearn.feature_extraction.text import TfidfVectorizer
        super().__init__(d.parent)
        self.q = K.models.load_model(d/"quality.keras", compile=False)
        self.v = TfidfVectorizer(ngram_range=(1, 2), dtype=np.float32,
            vocabulary=json.loads((d/"terms.json").read_text()))
        self.v.idf_ = np.load(d/"weights.npy")

    def batch(self, debates):
        texts = [r[2] for rows in debates for r in rows]
        p = infer(self.role, self.vec.transform(texts))[:, :9].reshape(-1, 3, 3)
        rubric = (p * [[1, 2, 2], [1, 1, 2], [1, 1, 2]]).sum(2)
        quality = infer(self.q, self.v.transform(texts))
        feats, valid = zip(*(links(rows) for rows in debates))
        match = self.matcher(np.vstack(feats)).numpy()
        # For both sides exclude their first speaking turn from matching,
        # using a neutral factor there instead of encoding who spoke first.
        initial = []
        for rows in debates:
            starts = {s: min(i for i, a, _ in rows if a == s) for s in (0, 1)}
            initial.extend(i == starts[a] for i, a, _ in rows)
        match[np.array(initial) | ~np.concatenate(valid)] = .5
        f = np.column_stack([rubric, quality, match, rubric[:, 2:3]*match,
                             np.array([style(t) for t in texts])])
        off = 0
        for rows in debates:
            yield summarize(rows, f[off:off+len(rows)])
            off += len(rows)


def signatures(rows):
    return {digest(norm(t)) for _, _, t in rows if len(norm(t)) >= 100}


def flow(rows):
    """Track reuse of distinctive opening vocabulary across four intervals."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    def words(text):
        return set(re.findall(r"[a-z]{4,}", text)) - ENGLISH_STOP_WORDS
    seq = [[words(t) for _, a, t in rows if a == side] for side in (0, 1)]
    opening = [set.union(*v[:int(np.ceil(len(v)/4))]) for v in seq]
    result = []
    for side, v in enumerate(seq):
        own, opp = opening[side], opening[1-side]
        f = []
        for ix in np.array_split(np.arange(len(v)), 4):
            segment = [v[i] for i in ix]
            mass = max(1, sum(map(len, segment)))
            f.append([sum(len(w & target) for w in segment)/mass
                      for target in (own-opp, opp-own, own & opp)] +
                     [len(set.union(*segment))/mass])
        result.append(f)
    return np.array(result)


def prepare(d):
    seen, titles, labels, data = set(), set(), [], []
    skipped = 0
    for obj in json.loads((d.parent/"ddo/clean.json").read_text(encoding="utf8")):
        if abs(obj["pro"] - obj["con"]) < 2:
            continue
        names = ("Pro", "Con")
        turns = obj["turns"]
        a, b = [sum(len(t.split()) for s, t in turns if s == name) for name in names]
        if not .67 <= a/b <= 1/.67:
            continue
        title = norm(obj["title"] or "")
        rows = rows_for(turns, names)
        if min(sum(r[1] == s for r in rows) for s in (0, 1)) < 8:
            continue
        keys = signatures(rows)
        if not title or title in titles or keys & seen:
            skipped += 1
            continue
        seen.update(keys)
        titles.add(title)
        order = 2*int(turns[0][0] == "Pro") + int(turns[-1][0] == "Pro")
        labels.append([int(digest(title), 16) % 5, int(obj["pro"] > obj["con"]), order])
        data.append(rows)
    print("DDO", len(data), "excluded", skipped, flush=True)
    (d/"seen.json").write_text(json.dumps(sorted(seen)))
    x = np.concatenate([Encoder(d).run(data), np.stack([flow(r) for r in data])], axis=-1)
    np.savez(d/"sequence.npz", x=x, y=np.array(labels))


# Column definitions: position, evidence, rebuttal, ArgQ, match, linked reply,
# eight cue families, question, digit, log length, long-word and type ratios.
BASE = [[0, 6], [1, 7, 8, 15], [5, 9]]
RICH = [[0, 6, 10, 11, 12, 18], [1, 3, 7, 8, 13, 15, 16, 17],
        [5, 2, 4, 9, 13, 14]]
FLOW = [RICH[0]+[19, 21], RICH[1]+[22], RICH[2]+[20, 21]]
VARIANTS = {
    "direct_flow": ([list(range(23))], True),
    "direct_flow_mean": ([list(range(23))], False),
    "flow_gru": (FLOW, True),
    "flow_mean": (FLOW, False),
    "direct_mean": ([list(range(19))], False),
    "direct_gru": ([list(range(19))], True),
    "role_mean": (BASE, False),
    "role_gru": (BASE, True),
    "rich_mean": (RICH, False),
    "rich_gru": (RICH, True),
}


def network(groups, recurrent):
    L = K.layers
    inputs, outputs = [], []
    for cols in groups:
        x = K.Input((4, len(cols)))
        inputs.append(x)
        h = L.GRU(8)(x) if recurrent else L.GlobalAveragePooling1D()(x)
        v = L.Dense(1, use_bias=False)(L.Dropout(.15)(h))
        if len(groups) == 3:
            # A fixed role logit plus a bounded correction from that criterion.
            anchor = L.GlobalAveragePooling1D()(x[:, :, :1])
            v = L.Add()([anchor, L.Activation("tanh")(v)])
        outputs.append(L.Rescaling(2.)(L.Activation("sigmoid")(v)))
    side = K.Model(inputs, L.Concatenate()(outputs) if len(outputs)>1 else outputs[0])
    a, b = [[K.Input(t.shape[1:]) for t in inputs] for _ in range(2)]
    delta = K.ops.sum(side(a)-side(b), axis=1, keepdims=True)
    duel = K.Model(a+b, K.ops.sigmoid(delta))
    duel.compile(K.optimizers.Adam(.008), "binary_crossentropy")
    return side, duel


def arrays(x, groups):
    return [x[:, s][:, :, cols] for s in (0, 1) for cols in groups]


def predict(model, groups, x):
    return np.stack([model([x[:, s][:, :, c] for c in groups], training=False).numpy()
                     for s in (0, 1)], axis=1)


def metrics(pred, y):
    return [int(np.sum(outcomes(z) == y)) for z in (pred, np.floor(pred+.5))]


def standardize(x, cfg):
    return np.clip((x-cfg["mu"])/cfg["sd"], -3, 3).astype("float32")


def balanced(order, label):
    weights = np.ones(len(order), dtype="float32")
    for o in np.unique(order):
        if len(np.unique(label[order == o])) < 2:
            weights[order == o] = 0
            continue
        for k in (0, 1):
            m = (order == o) & (label == k)
            assert m.any()
            weights[m] = (order == o).sum() / (2*m.sum())
    return weights


def grade(scores, cfg):
    return (scores[..., None] >= np.array(cfg["cuts"])).sum(-1)


def select(d, pilot=False):
    tf.config.experimental.enable_op_determinism()
    z = np.load(d/"sequence.npz")
    x = z["x"]
    fold, label, order = z["y"].T
    if pilot:
        x = x[..., :19]
    train, dev, audit = fold < 3, fold == 3, fold == 4
    y = 2*label-1
    cfg = dict(mu=x[train].mean((0,1,2)).tolist(), sd=x[train].std((0,1,2)).clip(1e-6).tolist())
    x = standardize(x, cfg)
    print("split", train.sum(), dev.sum(), audit.sum(), "Con audit", sum(y[audit]<0))
    # In each start/end stratum balance winner labels by loss weighting.
    # No order variable is supplied to either network.
    weights = balanced(order[train], label[train]) if not pilot else np.ones(train.sum(), dtype="float32")
    best = {}
    for name, (groups, recurrent) in VARIANTS.items():
        if pilot and "flow" in name:
            continue
        K.backend.clear_session()
        K.utils.set_random_seed(331)
        side, duel = network(groups, recurrent)
        rng = np.random.default_rng(331)
        data = arrays(x[train], groups)
        labels = label[train, None].astype("float32")
        for epoch in range(12):
            for idx in np.array_split(rng.permutation(len(labels)), 16):
                duel.train_on_batch([v[idx] for v in data], labels[idx], sample_weight=weights[idx])
        scores = predict(side, groups, x[dev])
        hits = metrics(scores, y[dev])
        family = "direct" if len(groups)==1 else "judge"
        print(name, hits[0], flush=True)
        if family not in best or hits[0] > best[family][0]:
            best[family] = (hits[0], name)
            side.save(d/(("pilot_" if pilot else "") + family+".keras"))
    if pilot:
        for family, (_, name) in best.items():
            net = K.models.load_model(d/("pilot_"+family+".keras"), compile=False)
            print("pilot audit", name, metrics(predict(net, VARIANTS[name][0], x[audit]), y[audit])[0])
        return
    for family, (_, name) in best.items():
        cfg[family] = name
    trained = K.models.load_model(d/"judge.keras", compile=False)
    ref = predict(trained, VARIANTS[cfg["judge"]][0], x[train])
    cfg["cuts"] = np.quantile(ref, [1/3, 2/3], axis=(0, 1)).T.tolist()
    cfg["hashes"] = {fn: fingerprint(d/fn) for fn in (
        "direct.keras", "judge.keras", "quality.keras", "terms.json", "weights.npy",
        "seen.json", "../net.keras", "../matcher.keras", "../vocab.json", "../idf.npy")}
    cfg["code"] = fingerprint(Path(__file__))
    path = d/"fixed.json"
    path.write_text(json.dumps(cfg))
    print("locked", best, fingerprint(path))
    for family, scores in selected(d, cfg, x[audit]):
        print("audit", family, metrics(scores, y[audit])[0])
        if family == "judge":
            p = outcomes(grade(scores, cfg))
            print("integer", sum(p == y[audit]), "ties", sum(p == 0))


def selected(d, cfg, x):
    for family in ("judge", "direct"):
        model = K.models.load_model(d/(family+".keras"), compile=False)
        groups = VARIANTS[cfg[family]][0]
        scores = predict(model, groups, x)
        np.testing.assert_allclose(scores[:, ::-1], predict(model, groups, x[:, ::-1]))
        yield family, scores


def evaluate(d):
    cfg = json.loads((d/"fixed.json").read_text())
    assert fingerprint(Path(__file__)) == cfg["code"]
    for filename, check in cfg["hashes"].items():
        assert fingerprint(d/filename) == check
    root = d.parent/"iq2-corpus"
    turns = {}
    names = ("for", "against")
    with (root/"utterances.jsonl").open(encoding="utf8") as f:
        for line in f:
            u = json.loads(line)
            side = u["meta"]["speakertype"]
            if side in names:
                turns.setdefault(u["root"], []).append((side, u["text"]))
    rows = [rows_for(t, names) for t in turns.values()]
    seen = set(json.loads((d/"seen.json").read_text()))
    assert not any(signatures(r) & seen for r in rows)
    assert len(set(digest(str(r)) for r in rows)) == len(rows)
    features = np.concatenate([Encoder(d).run(rows), np.stack([flow(r) for r in rows])], axis=-1)
    x = standardize(features, cfg)
    preds = dict(selected(d, cfg, x))
    preds["integer"] = grade(preds["judge"], cfg)
    truth = json.loads((root/"conversations.json").read_text(encoding="utf8"))
    assert set(truth) == set(turns)
    y = np.array([{"for":1, "against":-1, "tie":0}[truth[k]["winner"]] for k in turns])
    keep = y != 0
    assert keep.sum() == 105
    for name, scores in preds.items():
        p = outcomes(scores)[keep]
        print(name, sum(p==y[keep]), "ties", sum(p==0))
        print(pd.crosstab(y[keep], p))
    (d/"output.json").write_text(json.dumps([dict(id=k, winner=int(y[i]),
        **{name:s[i].tolist() for name,s in preds.items()})
        for i,k in enumerate(turns) if keep[i]]))


if __name__ == "__main__":
    root = Path(sys.argv[2])
    if sys.argv[1] == "prepare":
        argq(root)
        prepare(root)
    elif sys.argv[1] == "pilot":
        select(root, pilot=True)
    else:
        {"select": select, "evaluate": evaluate}[sys.argv[1]](root)
