"""Episode-held-out experiments for a three-criterion TensorFlow judge."""
import sys
import re
from pathlib import Path

import numpy as np
from iq2_audio import archive, features, cross_validate, tf, EVENT, CUE, signature
from iq2_calibration import metrics


def pair_cv(x, y, penalty, seed=42, objective="mse"):
    # Each fold has its own parameters and training-only normalization.
    n = len(y)
    idx = np.stack([np.delete(np.arange(n), i) for i in range(n)])
    train = x[idx]
    mu = train.mean((1, 2), keepdims=True)
    sd = train.std((1, 2), keepdims=True).clip(.01)
    z = tf.constant(np.clip((train-mu)/sd, -3, 3).astype("float32"))
    rng = np.random.default_rng(seed)
    w = tf.Variable(rng.normal(0,.1,(n,3,2)).astype("float32"))
    u = tf.Variable(tf.zeros((n,3)))
    opt = tf.keras.optimizers.Adam(.01)

    def grades(z):
        # Shared side scorer. Each criterion keeps its own bounded grade.
        h = tf.einsum("npakc,nkc->npak", z, w)
        return 2*tf.sigmoid(h + .25*tf.tanh(h)*u[:,None,None,:])

    target = tf.constant((y[idx]/25).astype("float32"))
    for _ in range(100):
        with tf.GradientTape() as tape:
            g = grades(z)
            diff = tf.reduce_sum(g[:,:,0]-g[:,:,1], axis=-1)
            if objective == "mse":
                error = tf.square(diff-target)
            elif objective == "rank":
                sign = tf.sign(target)
                error = tf.where(sign == 0, tf.square(diff),
                                 tf.nn.softplus(-sign*diff))
            else:
                raise ValueError("unknown objective")
            loss = tf.reduce_mean(error,axis=1)
            loss = tf.reduce_sum(loss)+penalty*(tf.reduce_sum(w*w)+tf.reduce_sum(u*u))
        opt.apply_gradients(zip(tape.gradient(loss,[w,u]),[w,u]))
    held = tf.constant(np.clip((x-mu[:,0])/sd[:,0],-3,3).astype("float32"))
    g = grades(held[:,None])[:,0].numpy()
    reverse = grades(tf.reverse(held[:,None],axis=[2]))[:,0].numpy()
    np.testing.assert_allclose(g[:,::-1],reverse,atol=1e-6)
    return 25*(g[:,0]-g[:,1]).sum(-1)


def distributed(parts):
    words = re.findall("[a-z]+", " ".join(t.lower() for t in parts
                       if not EVENT.search(t) and not CUE.search(t)))
    if len(words) < 100:
        raise ValueError("insufficient speech")
    starts = np.linspace(0,len(words)-25,4).astype(int)
    return [" ".join(words[i:i+25]) for i in starts]


def run(d):
    tf.config.experimental.enable_op_determinism()
    for mode in ("ending","distributed"):
        from iq2_audio import text_only
        data,y = archive(d,"all.txt",text_only if mode=="ending" else distributed)
        sigs = [signature(side) for pair in data for side in pair]
        if len(set(sigs)) != len(sigs):
            raise ValueError("duplicate speech across episodes")
        x = features(d,data).astype("float32")
        for label,p in [("null",np.zeros_like(y)),
                    ("linear",cross_validate(x,y,.35,.1)),
                    ("pair-0.1",pair_cv(x,y,.1)),
                    ("pair-1",pair_cv(x,y,1.)),
                    ("rank-0.1",pair_cv(x,y,.1,objective="rank")),
                    ("rank-1",pair_cv(x,y,1.,objective="rank"))]:
            bal,mae = metrics(y,p)
            print(mode,label,"balanced",round(float(bal),6),"MAE",round(float(mae),6),
                  "correct",int((np.sign(p)==np.sign(y)).sum()),"of",len(y),flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
