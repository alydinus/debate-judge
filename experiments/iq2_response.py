"""Evaluate topical response matching on locally reviewed handoffs."""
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
    for path in sorted(d.glob("*.pairs.json")):
        spec = json.loads(path.read_text())
        n = path.name.split(".")[0]
        parts = json.loads((d/(n+".1.json")).read_text())
        def text(a,b):
            return " ".join(s for t,e,s in parts if t >= a and e <= b)
        for a,b,c,e in spec["spans"]:
            if not 0 <= a < b <= c < e:
                raise ValueError("invalid handoff")
            q,r = text(a,b),text(c,e)
            if not q or not r:
                raise ValueError("empty handoff")
            q, r = clip(q, spec["question_clip"]), clip(r, spec["response_clip"])
            if EVENT.search(q) or EVENT.search(r):
                raise ValueError("handoff contains voting or audience cues")
            q, r = redact(q, spec["names"]), redact(r, spec["names"])
            if not q.strip() or not r.strip():
                raise ValueError("empty redacted handoff")
            rows.append((n,q,r))
    return rows


def run(d, weights):
    rows = examples(d)
    if len({n for n,_,_ in rows}) != len(rows) or len(rows)<3:
        raise ValueError("one handoff per episode required")
    texts = [" ".join(t.lower().split()) for _,q,r in rows for t in (q,r)]
    if len(set(texts)) != len(texts):
        raise ValueError("duplicate handoff text")
    tf.keras.utils.set_random_seed(47)
    tf.config.experimental.enable_op_determinism()
    model = tf.keras.models.load_model(weights,compile=False)
    # Each held-out episode is excluded from adaptation and negative sampling.
    for j,(n,q,r) in enumerate(rows):
        train = [row for i,row in enumerate(rows) if i != j]
        a = [t[1] for t in train]
        b = [t[2] for t in train]
        x = np.concatenate([aligned(a,b),aligned(a[1:]+a[:1],b)])
        y = np.r_[np.ones(len(a)),np.zeros(len(a))]
        test = np.concatenate([aligned([q],[r]),aligned([q],[b[0]])])
        original = model(test,training=False).numpy().ravel()
        clone = tf.keras.models.clone_model(model)
        clone.set_weights(model.get_weights())
        opt = tf.keras.optimizers.Adam(.001)
        for _ in range(20):
            with tf.GradientTape() as tape:
                p = clone(x,training=True)
                loss = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y[:,None],p))
            opt.apply_gradients(zip(tape.gradient(loss,clone.trainable_variables),
                                    clone.trainable_variables))
        adapted = clone(test,training=False).numpy().ravel()
        print(n,"original",bool(original[0]>original[1]),
              "adapted",bool(adapted[0]>adapted[1]))


if __name__ == "__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
