import os, sys, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np, tensorflow as tf, keras
from sklearn.metrics import f1_score, roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from scipy.stats import spearmanr, pearsonr
tf.config.threading.set_intra_op_parallelism_threads(6); tf.config.threading.set_inter_op_parallelism_threads(2)
D = sys.argv[1]; keras.utils.set_random_seed(1)
stop = lambda m="val_loss": keras.callbacks.EarlyStopping(m, patience=4, restore_best_weights=True)
def mlp(dim, units, out, act, drop=0.4):
    i = keras.Input((dim,)); h = keras.layers.Dropout(drop)(keras.layers.Dense(units, activation="relu")(keras.layers.Dropout(0.1)(i)))
    return keras.Model(i, keras.layers.Dense(out, activation=act)(h))
pair = lambda a, b: np.concatenate([a, b, np.abs(a-b), a*b], 1)
z = np.load(f"{D}/ruarg.npz", allow_pickle=True); cols = list(z["cols"]); Y = z["y"]
st = [i for i, c in enumerate(cols) if "stance" in c]; ar = [i for i, c in enumerate(cols) if "argument" in c]
y = np.stack([np.isin(Y[:, st], (0, 2)).any(1), np.isin(Y[:, ar], (0, 2)).any(1)], 1).astype(np.float32)
print("ruarg", len(y), "position rate %.2f argument rate %.2f" % tuple(y.mean(0)))
tr, te = train_test_split(np.arange(len(y)), test_size=.15, random_state=1, stratify=y[:, 0]*2+y[:, 1])
m = mlp(512, 128, 2, "sigmoid"); m.compile("adam", "binary_crossentropy"); m.fit(z["e"][tr], y[tr], validation_split=.15, epochs=60, batch_size=64, callbacks=[stop()], verbose=0)
p = m.predict(z["e"][te], verbose=0)
for k, n in enumerate(("position", "argument")): print(f"  {n}: macroF1 {f1_score(y[te,k], p[:,k]>.5, average='macro'):.3f} F1+ {f1_score(y[te,k], p[:,k]>.5):.3f} AUC {roc_auc_score(y[te,k], p[:,k]):.3f} | majority macroF1 {f1_score(y[te,k], np.full(len(te), y[tr,k].mean()>.5), average='macro'):.3f}")
m.save(f"{D}/pos_arg.keras")
z = np.load(f"{D}/argq.npz", allow_pickle=True); S = z["s"]; print("argq WA mean %.2f sd %.2f" % (z["wa"].mean(), z["wa"].std()))
for n, X in (("arg only", z["e"]), ("arg+topic", pair(z["e"], z["t"]))):
    q = mlp(X.shape[1], 256, 1, "sigmoid"); q.compile(keras.optimizers.Adam(5e-4), "mse"); q.fit(X[S=="train"], z["wa"][S=="train"], validation_data=(X[S=="dev"], z["wa"][S=="dev"]), epochs=40, batch_size=128, callbacks=[stop()], verbose=0)
    pq = q.predict(X[S=="test"], verbose=0)[:, 0]; print(f"  quality {n}: pearson {pearsonr(pq, z['wa'][S=='test'])[0]:.3f} spearman {spearmanr(pq, z['wa'][S=='test'])[0]:.3f}")
    if n == "arg only": q.save(f"{D}/quality.keras")
a, b = np.load(f"{D}/xnli_train.npz"), np.load(f"{D}/xnli_val.npz"); t = time.time()
r = mlp(2048, 512, 3, "softmax"); r.compile(keras.optimizers.Adam(5e-4), "sparse_categorical_crossentropy", metrics=["accuracy"]); Xv = pair(b["p"], b["h"])
r.fit(pair(a["p"], a["h"]), a["y"], validation_split=.05, epochs=30, batch_size=256, callbacks=[stop()], verbose=0)
pr = r.predict(Xv, verbose=0); print(f"relation: acc3 {(pr.argmax(1)==b['y']).mean():.3f}, related-vs-neutral AUC {roc_auc_score(b['y']!=1, 1-pr[:,1]):.3f}, contradiction AUC {roc_auc_score(b['y']==2, pr[:,2]):.3f}  ({time.time()-t:.0f}s train)"); r.save(f"{D}/relation.keras")
