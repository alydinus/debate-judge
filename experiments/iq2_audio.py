"""Local-only analysis of public Open to Debate audio. No publication of excerpts."""
import hashlib
import json
import re
import sys
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from iq2_pairs import EVENT, fingerprint, outcomes, tf
from iq2_sequence import Encoder, infer, norm, style

# Flags checked at ASR segment level. Moderation boundaries are reviewed manually.
CUE = re.compile(r"\b(agree[d]? with the (motion|resolution)|for the motion|"
                 r"against the (motion|resolution)|in support of the|against side|"
                 r"closing statement|round three|john donvan|undecided|motion|"
                 r"resolution|declared|congratulations|applause|team arguing|"
                 r"percentage|points?|tally|majority|intelligence squared)\b", re.I)


def gain(pre_for, post_for, pre_against, post_against):
    if min(pre_for, post_for, pre_against, post_against) < 0 or max(
            pre_for+pre_against, post_for+post_against) > 101:
        raise ValueError("impossible shares")
    return (post_for-pre_for) - (post_against-pre_against)


def rss(path):
    items = {}
    for item in ElementTree.parse(path).iter("item"):
        m = re.match(r"^#(\d+) ", item.findtext("title"))
        if m:
            n = int(m[1])
            items.setdefault(n, []).append(item)
    return items


def transcribe(path):
    import av
    from faster_whisper import WhisperModel
    with av.open(str(path), format="mp3") as c:
        r = av.AudioResampler(format="flt", layout="mono", rate=16000)
        audio = np.concatenate([b.to_ndarray().ravel() for frame in c.decode(audio=0)
                                for b in r.resample(frame)])
    model = WhisperModel("tiny.en", device="cpu", compute_type="int8", cpu_threads=3)
    parts = model.transcribe(audio[-16000*490:], language="en", beam_size=1,
                             condition_on_previous_text=False, temperature=0)[0]
    path.with_suffix(".json").write_text(json.dumps([[round(s.start, 1), s.text] for s in parts]))


def text_only(parts):
    words = re.findall("[a-z]+", " ".join(t.lower() for t in parts
                       if not EVENT.search(t) and not CUE.search(t)))
    if len(words) < 100:
        raise ValueError("insufficient speech")
    # No length or time input. Four blocks across the final 100 words.
    return [" ".join(block) for block in np.array_split(words[-100:], 4)]


def slice_pair(parts, bounds, extract=text_only):
    a, b, c, d = bounds
    if not (0 <= a < b <= len(parts) and 0 <= c < d <= len(parts)
            and (b <= c or d <= a)):
        raise ValueError("bad speech boundary")
    return [extract([p[1] for p in parts[i:j]]) for i, j in ((a, b), (c, d))]


def archive(d, manifest="cuts.txt", extract=text_only):
    items = rss(d/"rss")
    data, shifts, seen, titles = [], [], set(), set()
    for line in (d/manifest).read_text().splitlines():
        if not line.strip():
            continue
        n, a, b, c, e, *votes = map(int, line.split())
        title = norm(items[n][-1].findtext("title").split(" - ")[-1])
        if n in seen or title in titles:
            raise ValueError("duplicate episode")
        seen.add(n)
        titles.add(title)
        parts = json.loads((d/f"{n}.json").read_text())
        # Force both windows to precede any announcement of final tallies.
        for i, (_, text) in enumerate(parts):
            if re.search(r"their second vote was|declared our winner|"
                         r"that concludes (our )?closing statements", text, re.I):
                if max(b,e) > i:
                    raise ValueError(f"review boundaries for episode {n}")
                break
        data.append(slice_pair(parts, (a,b,c,e), extract))
        shifts.append(gain(*votes))
    print("ids", len(seen), "rss entries", sum(len(items[n]) for n in seen))
    return data, np.array(shifts, dtype="float32")


def features(d, data, ordered=False):
    model = Encoder(d.parent/"cycle")
    texts = [t for record in data for side in record for t in side]
    p = infer(model.role, model.vec.transform(texts))[:, :9].reshape(-1, 3, 3)
    roles = (p * [[1,2,2], [1,1,2], [1,1,2]]).sum(2)
    quality = infer(model.q, model.v.transform(texts))
    s = np.array([style(t) for t in texts])
    extras = np.column_stack([s[:,0], quality.ravel()+.1*(s[:,1]+s[:,2]), s[:,3]])
    blocks = np.stack([roles, extras], -1).reshape(len(data), 2, 4, 3, 2)
    return blocks if ordered else blocks.mean(2)


def standard(x, mu, sd):
    return np.clip((x-mu)/sd, -3, 3).astype("float32")


def fit(x, y, alpha, penalty=.1):
    # Positive per-criterion slopes shared by both sides. Three parameters.
    mu = x.mean((0,1))
    sd = x.std((0,1)).clip(.01)
    z = standard(x, mu, sd)
    h = tf.constant((1-alpha)*z[...,0]+alpha*z[...,1])
    log_slopes = tf.Variable(tf.zeros(3))
    for _ in range(80):
        with tf.GradientTape() as tape:
            grades = 2*tf.sigmoid(h*tf.exp(log_slopes))
            pred = tf.reduce_sum(grades[:,0]-grades[:,1], axis=-1)
            loss = tf.reduce_mean((pred-y/25.)**2)+penalty*tf.reduce_sum(log_slopes**2)
        log_slopes.assign_sub(.1*tape.gradient(loss, log_slopes))
    return dict(mu=mu.tolist(), sd=sd.tolist(), alpha=alpha,
                slopes=tf.exp(log_slopes).numpy().tolist())


def predict(x, cfg):
    z = standard(x, cfg["mu"], cfg["sd"])
    a = cfg["alpha"]
    h = (1-a)*z[...,0]+a*z[...,1]
    return 2*tf.sigmoid(tf.constant(h*np.array(cfg["slopes"]))).numpy()


def signature(side):
    return hashlib.sha256(norm(" ".join(side)).encode()).hexdigest()


def validate(d):
    # Additional episodes were not used to fit this first model.
    data, y = archive(d, "additional.txt")
    cfg = json.loads((d/"pilot.json").read_text())
    assert not set(cfg["sigs"]) & {signature(s) for pair in data for s in pair}
    g = predict(features(d, data), cfg)
    shift = 25*(g[:,0].sum(1)-g[:,1].sum(1))
    print("external", len(y), sum(y>0), sum(np.sign(shift)==np.sign(y)),
          np.abs(y-shift).mean(), np.abs(y).mean())


def cross_validate(x, y, alpha, penalty):
    # Each row owns independent normalization and three independent slopes.
    keep = ~np.eye(len(y), dtype=bool)
    indices = np.stack([np.flatnonzero(row) for row in keep])
    train = x[indices]
    mu = train.mean((1,2), keepdims=True)
    sd = train.std((1,2), keepdims=True).clip(.01)
    z = standard(train, mu, sd)
    h = tf.constant((1-alpha)*z[...,0]+alpha*z[...,1])
    u = tf.Variable(tf.zeros((len(y), 1, 1, 3)))
    for _ in range(80):
        with tf.GradientTape() as tape:
            g = 2*tf.sigmoid(h*tf.exp(u))
            pred = tf.reduce_sum(g[:,:,0]-g[:,:,1], axis=-1)
            mse = tf.reduce_mean((pred-y[indices]/25.)**2, axis=1)
            loss = tf.reduce_sum(mse)+penalty*tf.reduce_sum(u**2)
        u.assign_sub(.1*tape.gradient(loss, u))
    held = standard(x, mu[:,0], sd[:,0])
    scores = 2*tf.sigmoid(((1-alpha)*held[...,0]+alpha*held[...,1])*tf.exp(u[:,0]))
    return 25*(scores[:,0].numpy()-scores[:,1].numpy()).sum(-1)


def pilot(d):
    data, y = archive(d, "pilot.txt")
    x = features(d, data)
    options = []
    for alpha in (0., .35, .65):
        estimates = cross_validate(x,y,alpha,.1)
        mae = np.abs(y-estimates).mean()
        print("pilot", alpha, mae, sum(np.sign(estimates)==np.sign(y)))
        options.append((mae, alpha))
    cfg = fit(x,y,min(options)[1])
    cfg["sigs"] = [signature(s) for pair in data for s in pair]
    (d/"pilot.json").write_text(json.dumps(cfg))


def train(d):
    complete = (d/"pilot.txt").read_text().strip()+"\n"+(d/"additional.txt").read_text().strip()
    (d/"all.txt").write_text(complete)
    data, y = archive(d,"all.txt")
    sigs = [signature(s) for pair in data for s in pair]
    assert len(sigs) == len(set(sigs))
    x = features(d, data)
    print("positive, negative, ties", sum(y>0),sum(y<0),sum(y==0), "null MAE", np.abs(y).mean())
    options = []
    for penalty in (.1, 1.):
        for alpha in (0., .35, .65):
            estimates = cross_validate(x,y,alpha,penalty)
            mae = np.abs(y-estimates).mean()
            correct = np.sign(estimates)==np.sign(y)
            balanced = np.mean([correct[y>0].mean(), correct[y<0].mean()])
            print("LOO", penalty, alpha, mae, sum(correct), balanced, flush=True)
            options.append((-balanced, mae, alpha, penalty))
    _, _, alpha, penalty = min(options)
    cfg = fit(x, y, alpha, penalty)
    cfg["penalty"] = penalty
    cfg["sigs"] = sigs
    cfg["code"] = fingerprint(Path(__file__))
    cfg["files"] = {f:fingerprint(d.parent/f) for f in (
        "net.keras", "vocab.json", "idf.npy", "cycle/quality.keras", "cycle/terms.json",
        "cycle/weights.npy")}
    target = d/"locked.json"
    target.write_text(json.dumps(cfg))
    print("selected", cfg["alpha"], cfg["slopes"], fingerprint(target))


def evaluate(d):
    cfg = json.loads((d/"locked.json").read_text())
    assert fingerprint(Path(__file__)) == cfg["code"]
    assert all(fingerprint(d.parent/f)==v for f,v in cfg["files"].items())
    root = d.parent/"iq2-corpus"
    inputs = {}
    with (root/"utterances.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            u = json.loads(line)
            s = u["meta"]["speakertype"]
            if s in ("for","against") and u["meta"]["segment"] == 2:
                pair = inputs.setdefault(u["root"], [[], []])
                pair[int(s=="against")].extend(re.split(r"(?<=[.!?])\s+",u["text"]))
    data = [[text_only(side) for side in pair] for pair in inputs.values()]
    assert not set(cfg["sigs"]) & {signature(s) for pair in data for s in pair}
    x = features(d, data)
    raw = predict(x, cfg)
    np.testing.assert_allclose(predict(x[:,::-1], cfg), raw[:,::-1])
    integer = np.floor(raw+.5)
    pred = np.stack([outcomes(raw),outcomes(integer)], axis=1)
    truth = json.loads((root/"conversations.json").read_text(encoding="utf8"))
    assert set(inputs) == set(truth)
    y = []
    for k in inputs:
        r = truth[k]["results"]
        m = gain(r["pre"]["for"],r["post"]["for"],r["pre"]["against"],r["post"]["against"])
        assert np.sign(m) == {"for":1,"against":-1,"tie":0}[truth[k]["winner"]]
        y.append(np.sign(m))
    y = np.array(y)
    keep = y != 0
    assert keep.sum() == 105
    print("hits", (pred[keep]==y[keep,None]).sum(0), "ties", (pred[keep]==0).sum(0))
    for val in (1,-1):
        print(val,[(pred[y==val]==i).sum(0).tolist() for i in (1,-1,0)])
    (d/"results.json").write_text(json.dumps([dict(id=k, raw=raw[i].tolist(),
        integer=integer[i].tolist(), winner=int(y[i])) for i,k in enumerate(inputs) if keep[i]]))


if __name__ == "__main__":
    {"pilot":pilot,"validate":validate,"train":train,"evaluate":evaluate,"transcribe":transcribe}[sys.argv[1]](Path(sys.argv[2]))
