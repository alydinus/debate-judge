import sys, pickle; sys.path.insert(0, sys.argv[2])
from common import *
import keras
D = sys.argv[1]; rows = pickle.load(open(f"{D}/iq2/rows.pkl", "rb")); E = np.load(f"{D}/iq2/E.npy").astype(np.float32); y = np.array([r["y"] for r in rows])
print("first side wins %.3f" % y.mean(), "| more sentences wins %.3f" % np.mean([(r["sides"][0][1] > r["sides"][1][1]) == r["y"] for r in rows]))
for n in sys.argv[3:]:
    side = keras.models.load_model(n, safe_mode=False); s = np.array([[float(side([E[a:a+k][None], np.ones((1, k), np.float32)])[0, 0]) for a, k, _ in r["sides"]] for r in rows])
    print(n.split("/")[-1], "accuracy %.3f" % (((s[:, 0] > s[:, 1]) == (y == 1)).mean()), "n", len(y))
