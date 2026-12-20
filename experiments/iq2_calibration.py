"""Small-sample rubric calibration on manually bounded broadcast speeches."""
import json
import sys
from pathlib import Path

import numpy as np
from iq2_audio import archive, features, tf, fingerprint, predict, fit, cross_validate


def metrics(y, p):
    correct = np.sign(p)==np.sign(y)
    return np.mean([correct[y>0].mean(),correct[y<0].mean()]), np.abs(y-p).mean()


def vector_cv(x, y, width, penalty):
    n = len(y)
    mask = ~np.eye(n,dtype=bool)
    idx = np.stack([np.flatnonzero(m) for m in mask])
    train = x[idx]
    mu = train.mean((1,2),keepdims=True)
    sd = train.std((1,2),keepdims=True).clip(.01)
    z = tf.constant(np.clip((train-mu)/sd,-3,3),dtype=tf.float32)
    tf.keras.utils.set_random_seed(42)
    rng = np.random.default_rng(42)
    w = tf.Variable(rng.normal(0,.2,(n,2,width)).astype("float32"))
    b = tf.Variable(tf.zeros((n,1,1,1,width)))
    u = tf.Variable(rng.normal(0,.2,(n,width,1)).astype("float32"))
    opt = tf.keras.optimizers.Adam(.01)
    def forward(z):
        h = tf.tanh(tf.einsum("npakc,ncw->npakw",z,w)+b)
        delta = tf.tanh(tf.einsum("npakw,nwv->npakv",h,u))[...,0]
        return 2*tf.sigmoid(z[...,0]+delta)
    for _ in range(80):
        with tf.GradientTape() as tape:
            g = forward(z)
            diff = tf.reduce_sum(g[:,:,0]-g[:,:,1],axis=-1)
            loss = tf.reduce_sum(tf.reduce_mean((diff-y[idx]/25.)**2,axis=1))
            loss += penalty*(tf.reduce_sum(w*w)+tf.reduce_sum(u*u))
        opt.apply_gradients(zip(tape.gradient(loss,[w,b,u]),[w,b,u]))
    held = np.clip((x-mu[:,0])/sd[:,0],-3,3).astype("float32")
    g = forward(tf.constant(held[:,None])).numpy()[:,0]
    return 25*(g[:,0]-g[:,1]).sum(-1)


def run(d):
    tf.config.experimental.enable_op_determinism()
    data,y = archive(d,"all.txt")
    x = features(d,data).astype("float32")
    print("episodes",len(y),flush=True)
    choices = []
    for a in (0., .35, .65):
        pred = cross_validate(x,y,a,.1)
        bal,mae = metrics(y,pred)
        print("linear",a,bal,mae,flush=True)
        choices.append((bal,-mae,"linear",a))
    for width,penalty in [(2,.01),(4,.01),(4,.1)]:
        pred = vector_cv(x,y,width,penalty)
        bal,mae = metrics(y,pred)
        print("network",width,penalty,bal,mae,flush=True)
        choices.append((bal,-mae,"network",(width,penalty)))
    print("selected",max(choices),flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
