import os, sys, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np, pandas as pd, tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(6); tf.config.threading.set_inter_op_parallelism_threads(2)
import tensorflow_text
D = sys.argv[1]
t = time.time(); enc = tf.saved_model.load(f"{D}/use/model"); print(f"load {time.time()-t:.0f}s", flush=True)
def embed(xs, bs=128):
    xs = [str(x) for x in xs]; order = np.argsort([len(x) for x in xs]); out = np.zeros((len(xs), 512), np.float32)
    for i in range(0, len(xs), bs):
        idx = order[i:i+bs]; out[idx] = enc(tf.constant([xs[j] for j in idx])).numpy()
    return out
ru = pd.read_csv(f"{D}/ruarg/train.tsv", sep="\t"); print(ru.columns.tolist(), len(ru))
t = time.time(); e = embed(ru["text"]); print(f"ruarg {len(ru)} in {time.time()-t:.0f}s = {len(ru)/(time.time()-t):.0f}/s", flush=True)
np.savez(f"{D}/ruarg.npz", e=e, y=ru.filter(regex="stance|argument").values, cols=ru.filter(regex="stance|argument").columns.values)
aq = pd.concat([pd.read_csv(f"{D}/argq/{s}.csv").assign(set=s) for s in ("train", "dev", "test")]); print(aq.columns.tolist(), len(aq))
topics = sorted(aq["topic"].unique()); te = embed(topics); t = time.time(); e = embed(aq["argument"]); print(f"argq {time.time()-t:.0f}s", flush=True)
np.savez(f"{D}/argq.npz", e=e, t=te[[topics.index(x) for x in aq["topic"]]], wa=aq["WA"].values, s=aq["set"].values, stance=aq["stance_WA"].values)
x = pd.read_parquet(f"{D}/xnli/train.parquet").sample(60000, random_state=1); v = pd.read_parquet(f"{D}/xnli/validation.parquet")
for n, d in (("train", x), ("val", v)):
    t = time.time(); np.savez(f"{D}/xnli_{n}.npz", p=embed(d["premise"]), h=embed(d["hypothesis"]), y=d["label"].values); print(f"xnli {n} {len(d)} {time.time()-t:.0f}s", flush=True)
