import os, re
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np, tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(6); tf.config.threading.set_inter_op_parallelism_threads(2)
SPLIT = re.compile(r"(?<=[.!?…])[\"»”')\]]*\s+|\n+")
def sentences(t):
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    return [s.strip() for s in SPLIT.split(t) if len(re.findall(r"\w+", s)) >= 4]
def load_encoder(D):
    import tensorflow_text
    enc = tf.saved_model.load(f"{D}/use/model")
    def embed(xs, bs=128):
        xs = [str(x)[:1000] for x in xs]; order = np.argsort([len(x) for x in xs]); out = np.zeros((len(xs), 512), np.float32)
        for i in range(0, len(xs), bs):
            idx = order[i:i+bs]; out[idx] = enc(tf.constant([xs[j] for j in idx])).numpy()
        return out
    return embed
