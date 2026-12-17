import sys, pickle, time; sys.path.insert(0, sys.argv[2])
from common import *
import keras; from keras import layers as L, ops
from sklearn.model_selection import KFold
D = sys.argv[1]; rows = pickle.load(open(f"{D}/ddo/rows.pkl", "rb")); E = np.load(f"{D}/ddo/E.npy").astype(np.float32); N, T = len(rows), 80
X = np.zeros((2, N, T, 512), np.float32); M = np.zeros((2, N, T), np.float32)
for i, r in enumerate(rows):
    for s in (0, 1): a, n, _ = r["sides"][s]; X[s, i, :n] = E[a:a+n]; M[s, i, :n] = 1
y = np.array([r["y"] for r in rows], np.float32); w1 = np.array([r["w1"] for r in rows]); w2 = np.array([r["w2"] for r in rows]); last1 = np.array([r["last1"] for r in rows]); con = np.array([not r["firstpro"] for r in rows])
print(f"N={N} baselines: wrote more {((w1>w2)==(y==1)).mean():.3f} | always Con {(con==(y==1)).mean():.3f} | spoke last {(last1==(y==1)).mean():.3f}", flush=True)
def build(rnn):
    x, m = keras.Input((None, 512)), keras.Input((None,)); h = L.Dense(128, activation="relu")(L.Dropout(.2)(x))
    if rnn: h = L.Bidirectional(L.GRU(48, return_sequences=True))(h)
    a = L.Dense(1)(L.Dense(64, activation="tanh")(h)); a = ops.softmax(a[..., 0] - 1e9*(1-m), axis=1); s = ops.sum(h*a[..., None], 1)
    side = keras.Model([x, m], L.Dense(1)(L.Dropout(.4)(L.Dense(32, activation="relu")(s))))
    x1, m1, x2, m2 = keras.Input((None, 512)), keras.Input((None,)), keras.Input((None, 512)), keras.Input((None,))
    net = keras.Model([x1, m1, x2, m2], L.Activation("sigmoid")(side([x1, m1]) - side([x2, m2]))); net.compile(keras.optimizers.AdamW(5e-4, weight_decay=1e-2), "binary_crossentropy", metrics=["accuracy"]); return net, side
for rnn in (False, True):
    acc, t = [], time.time()
    for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=1).split(y)):
        keras.utils.set_random_seed(k); net, side = build(rnn); nv = len(tr)//8; va, tr = tr[:nv], tr[nv:]; f = lambda i: [X[0, i], M[0, i], X[1, i], M[1, i]]
        net.fit(f(tr), y[tr], validation_data=(f(va), y[va]), epochs=25, batch_size=64, verbose=0, callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=3, restore_best_weights=True)]); acc.append(((net.predict(f(te), verbose=0)[:, 0] > .5) == (y[te] == 1)).mean())
    print(f"rnn={rnn}: 5-fold accuracy {np.mean(acc):.3f} ± {np.std(acc):.3f} {np.round(acc,3)} params {net.count_params()} {time.time()-t:.0f}s", flush=True); side.save(f"{D}/ddo/side_rnn{int(rnn)}.keras")
