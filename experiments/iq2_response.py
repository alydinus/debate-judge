"""Evaluate reviewed topical handoffs with episode-held-out negatives."""
import json
import re
import sys
from pathlib import Path

import numpy as np
from iq2_pairs import EVENT, aligned, tf


def redact(text, names):
    if not names or any(not name.strip() for name in names):
        raise ValueError("speaker names required for redaction")
    pattern = r"(?<!\w)(?:" + "|".join(re.escape(n) for n in
                sorted(names, key=len, reverse=True)) + r")(?!\w)"
    return re.sub(pattern, " ", text, flags=re.I)


def clip(text, limits):
    start, end = limits
    if start:
        if start not in text:
            raise ValueError("missing start marker")
        text = text[text.index(start):]
    if end:
        if end not in text:
            raise ValueError("missing end marker")
        text = text[:text.index(end)]
    return text


def examples(d):
    rows = []
    for path in sorted(d.glob("*.response.json")):
        spec = json.loads(path.read_text(encoding="utf-8"))
        episode = path.name.split(".")[0]
        parts = json.loads((d/(episode+"."+spec["transcript"]+".json")).read_text())

        def extract(bounds):
            a,b,start,end = bounds
            if not 0 <= a < b:
                raise ValueError("invalid span")
            raw = " ".join(s for t,e,s in parts if t >= a and e <= b)
            result = clip(raw, [start,end])
            if EVENT.search(result):
                raise ValueError("voting or audience cues")
            result = redact(result, spec["names"]).strip()
            if not result:
                raise ValueError("empty text")
            return result

        pairs = spec["pairs"]
        answers = [extract(p["answer"]) for p in pairs]
        for i,p in enumerate(pairs):
            j = p["negative"]
            if not isinstance(j,int) or not 0 <= j < len(pairs) or j == i:
                raise ValueError("invalid negative index")
            if not p.get("reviewed_reason", "").strip():
                raise ValueError("negative requires manual semantic review")
            q = extract(p["question"])
            if normalized(answers[i]) == normalized(answers[j]):
                raise ValueError("identical positive and negative")
            if any(normalized(q) == normalized(a) or shingles(q) & shingles(a)
                   for a in (answers[i],answers[j])):
                raise ValueError("answer text appears in question")
            rows.append((episode,q,answers[i],answers[j]))
    return rows


def normalized(text):
    return tuple(re.findall(r"\w+", text.lower()))


def shingles(text, size=8):
    tokens = normalized(text)
    return {tokens[i:i+size] for i in range(len(tokens)-size+1)}


def validate_split(train, test):
    if not train or not test:
        raise ValueError("empty split")
    if {r[0] for r in train} & {r[0] for r in test}:
        raise ValueError("episode overlap")
    a = [t for row in train for t in row[1:]]
    b = [t for row in test for t in row[1:]]
    if {normalized(t) for t in a} & {normalized(t) for t in b}:
        raise ValueError("text overlap")
    shared = set().union(*(shingles(t) for t in a)) & set().union(*(shingles(t) for t in b))
    if shared:
        raise ValueError("shared eight-word sequence across split")


def comparison_metrics(scores, n):
    scores = np.asarray(scores)
    if n <= 0 or len(scores) != 2*n:
        raise ValueError("expected paired scores")
    margin = scores[:n]-scores[n:]
    return dict(correct=int((margin > 0).sum()),
                mean_margin=round(float(margin.mean()),6),
                pair_loss=round(float(np.logaddexp(0,-margin).mean()),6))


def run(d, weights, held_out=None, train_ids=None, objective="bce"):
    if objective not in ("bce","rank"):
        raise ValueError("unknown objective")
    rows = examples(d)
    episodes = sorted({r[0] for r in rows})
    if len(episodes) < 3:
        raise ValueError("at least three reviewed episodes required")
    held_out = set(held_out or [])
    if held_out - set(episodes):
        raise ValueError("unknown held-out episode")
    train_ids = set(train_ids) if train_ids else None
    if train_ids and (train_ids - set(episodes) or train_ids & held_out):
        raise ValueError("invalid training episodes")
    splits = []
    for episode in sorted(held_out) if held_out else episodes:
        train = [r for r in rows if r[0] not in (held_out or {episode})]
        if train_ids:
            train = [r for r in train if r[0] in train_ids]
        test = [r for r in rows if r[0] == episode]
        validate_split(train,test)
        splits.append((episode,train,test))
    tf.keras.utils.set_random_seed(47)
    tf.config.experimental.enable_op_determinism()
    model = tf.keras.models.load_model(weights,compile=False)
    for episode,train,test in splits:
        q,r,z = [[row[i] for row in train] for i in (1,2,3)]
        x = np.concatenate([aligned(q,r),aligned(q,z)])
        y = np.r_[np.ones(len(q)),np.zeros(len(q))].astype("float32")
        tq,tr,tz = [[row[i] for row in test] for i in (1,2,3)]
        positive, negative = aligned(tq,tr), aligned(tq,tz)
        evaluation = np.concatenate([positive,negative])
        original = model(evaluation,training=False).numpy().ravel()
        clone = tf.keras.models.clone_model(model)
        clone.set_weights(model.get_weights())
        opt = tf.keras.optimizers.Adam(.001)
        for _ in range(20):
            with tf.GradientTape() as tape:
                p = clone(x,training=True)
                if objective == "bce":
                    loss = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y[:,None],p))
                else:
                    # Compare logits for the positive and negative answer to one question.
                    logits = tf.math.log(tf.clip_by_value(p,1e-6,1-1e-6) /
                                         (1-tf.clip_by_value(p,1e-6,1-1e-6)))
                    loss = tf.reduce_mean(tf.nn.softplus(logits[len(q):]-logits[:len(q)]))
            opt.apply_gradients(zip(tape.gradient(loss,clone.trainable_variables),
                                    clone.trainable_variables))
        adapted = clone(evaluation,training=False).numpy().ravel()
        n = len(test)
        print(episode,"pairs",n,"original",comparison_metrics(original,n),
              "adapted",comparison_metrics(adapted,n))


if __name__ == "__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),
        sys.argv[3].split(",") if len(sys.argv)>3 else None,
        sys.argv[4].split(",") if len(sys.argv)>4 else None,
        sys.argv[5] if len(sys.argv)>5 else "bce")
