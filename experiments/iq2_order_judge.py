"""Compare ordered closing-speech blocks with order-invariant controls."""
import sys
from pathlib import Path

import numpy as np

from iq2_audio import archive, features, tf, signature, cross_validate


def contrast_cv(blocks, y, mode):
    n = len(y)
    idx = np.stack([np.delete(np.arange(n), i) for i in range(n)])
    train = blocks[idx]
    mu = train.mean((1,2,3), keepdims=True)
    sd = train.std((1,2,3), keepdims=True).clip(.01)
    z = tf.constant(np.clip((train-mu)/sd,-3,3).astype("float32"))
    u = tf.Variable(tf.zeros((n,3)))
    v = tf.Variable(tf.zeros((n,3)))
    opt = tf.keras.optimizers.Adam(.01)

    def grades(t):
        h = .65*t[...,0]+.35*t[...,1]
        base = tf.reduce_mean(h,axis=3)
        if mode == "order":
            extra = (h[:,:,:,3,:]-h[:,:,:,0,:])/2
        elif mode == "spread":
            extra = tf.math.reduce_std(h,axis=3)
        else:
            raise ValueError("unknown mode")
        logits = base*tf.exp(u[:,None,None,:]) + .25*tf.tanh(extra)*v[:,None,None,:]
        return 2*tf.sigmoid(logits)

    target = tf.constant((y[idx]/25).astype("float32"))
    for _ in range(100):
        with tf.GradientTape() as tape:
            g = grades(z)
            diff = tf.reduce_sum(g[:,:,0]-g[:,:,1],axis=-1)
            loss = tf.reduce_sum(tf.reduce_mean(tf.square(diff-target),axis=1))
            loss += .1*tf.reduce_sum(u*u)+1.*tf.reduce_sum(v*v)
        opt.apply_gradients(zip(tape.gradient(loss,[u,v]),[u,v]))
    held = tf.constant(np.clip((blocks-mu[:,0])/sd[:,0],-3,3).astype("float32"))
    g = grades(held[:,None])[:,0].numpy()
    rev = grades(tf.reverse(held[:,None],axis=[2]))[:,0].numpy()
    np.testing.assert_allclose(g[:,::-1],rev,atol=1e-6)
    return 25*(g[:,0]-g[:,1]).sum(-1)


def report(y, predictions):
    correct = {}
    for name,p in predictions.items():
        correct[name] = np.sign(p)==np.sign(y)
        balanced = np.mean([correct[name][y>0].mean(),correct[name][y<0].mean()])
        print(name,"correct",int(correct[name].sum()),"balanced",round(float(balanced),4),
              "MAE",round(float(np.abs(p-y).mean()),4))
    # Fixed paired episode bootstrap, exploratory uncertainty on OOF predictions.
    rng = np.random.default_rng(42)
    eligible = True
    for other in ("linear","spread"):
        delta = correct["order"].astype(float)-correct[other]
        boot = delta[rng.integers(len(y),size=(10000,len(y)))].mean(1)
        print("order minus",other,"accuracy",round(float(delta.mean()),4),
              "95%",np.round(np.quantile(boot,[.025,.975]),4))
        def balanced(name):
            return np.mean([correct[name][y>0].mean(),correct[name][y<0].mean()])
        eligible &= (balanced("order")-balanced(other) >= .05
                     and np.quantile(boot,.025) > 0
                     and np.abs(predictions["order"]-y).mean()
                         < np.abs(predictions[other]-y).mean())
    print("eligible for IQ2",bool(eligible))


def run(d):
    tf.config.experimental.enable_op_determinism()
    data,y = archive(d,"all.txt")
    sigs = [signature(s) for pair in data for s in pair]
    if len(set(sigs)) != len(sigs):
        raise ValueError("duplicate speech")
    blocks = features(d,data,ordered=True).astype("float32")
    linear = cross_validate(blocks.mean(2),y,.35,.1)
    report(y,dict(linear=linear,spread=contrast_cv(blocks,y,"spread"),
                  order=contrast_cv(blocks,y,"order")))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
