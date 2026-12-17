import sys, pickle, time; sys.path.insert(0, sys.argv[2])
from common import *
import keras, pandas as pd
from keras import layers as L, ops
from sklearn.metrics import cohen_kappa_score, roc_auc_score
D, MODE = sys.argv[1], sys.argv[3]; T = S = 80; keras.utils.set_random_seed(0); rng = np.random.default_rng(0)
PE = np.load(f"{D}/persuade/E.npy"); essays = pickle.load(open(f"{D}/persuade/essays.pkl", "rb")); ME = np.load(f"{D}/iq2/mod.npy")
DE = np.load(f"{D}/ddo/E.npy"); drows = pickle.load(open(f"{D}/ddo/rows.pkl", "rb"))
RZ = np.load(f"{D}/ruarg.npz", allow_pickle=True); RE = RZ["e"]; RC = list(RZ["cols"]); RST = np.isin(RZ["y"][:, [i for i, c in enumerate(RC) if "stance" in c]], (0, 2)).any(1); RPR = np.isin(RZ["y"][:, [i for i, c in enumerate(RC) if "argument" in c]], (0, 2)).any(1)
rp = rng.permutation(len(RE)); RTE, RTR = rp[:len(rp)//5], rp[len(rp)//5:]
AQ = np.load(f"{D}/argq.npz", allow_pickle=True)["e"]; TI = np.load(f"{D}/ddo/titles.npy"); XN = dict(np.load(f"{D}/xnli_train.npz")); XV = dict(np.load(f"{D}/xnli_val.npz"))
def extra_sample():
    u = rng.random()
    if u < .25:
        i = list(rng.choice(RTR, int(rng.integers(1, 4)), replace=False)); st, pr = RST[i].any(), RPR[i].any()
        return (RE, i, None, RE, [], None, (2 if st else (-1 if pr else 0), 1 if pr else 0, -1))
    if u < .40: return (AQ, list(rng.choice(len(AQ), int(rng.integers(1, 3)), replace=False)), None, AQ, [], None, (-1, 1, -1))
    if u < .52: return (TI, [int(rng.integers(len(TI)))], None, TI, [], None, (2, 0, -1))
    if u < .68: return (XN["p"], list(rng.choice(len(XN["p"]), int(rng.integers(1, 4)), replace=False)), None, XN["p"], [], None, (0, 0, -1))
    i = int(rng.integers(len(XN["y"]))); j = i if rng.random() < .6 else int(rng.integers(len(XN["y"])))
    return (XN["h"], [i], None, XN["p"], [j], None, (-1, -1, (1 if XN["y"][i] in (0, 2) else -1) if i == j else 0))
HOLD = {"Cell phones at school", "Driverless cars", "Community service"}
tr_e = [e for e in essays if e["prompt"] not in HOLD]; te_e = [e for e in essays if e["prompt"] in HOLD]
p = rng.permutation(len(drows)); dte = [drows[i] for i in p[:len(p)//5]]; dtr = [drows[i] for i in p[len(p)//5:]]
SUP = {"Claim", "Evidence", "Rebuttal", "Concluding Statement"}
VARS = ["full", "full", "position_only", "claims_only", "window", "no_rebuttal", "noise", "wrong_rebuttal"]
def sample(e, v, pool):
    el = e["el"]; opp = [x for x in el if x[0] == "Counterclaim"]; own = [x for x in el if x[0] != "Counterclaim"]
    if v == "position_only": own = [x for x in own if x[0] in ("Position", "Lead")]
    elif v == "claims_only": own = [x for x in own if x[0] in ("Position", "Claim", "Lead")]
    elif v == "window" and len(own) > 2: i = int(rng.integers(0, len(own)-1)); own = own[i:int(rng.integers(i+2, len(own)+1))]
    elif v == "no_rebuttal": own = [x for x in own if x[0] != "Rebuttal"]
    elif v == "noise": own = [x for x in own if x[0] in ("Lead", "Unannotated")]
    elif v == "wrong_rebuttal":
        o = pool[int(rng.integers(len(pool)))]
        if o["prompt"] == e["prompt"] or not any(x[0] == "Rebuttal" for x in o["el"]) or not opp: return None
        own = [x for x in own if x[0] != "Rebuttal"] + [x for x in o["el"] if x[0] == "Rebuttal"]
    if not own: return None
    ty = {x[0] for x in own}; pos = [x[1] for x in own if x[0] == "Position"]; ev = [x[1] for x in own if x[0] == "Evidence"]; rb = [x[1] for x in own if x[0] == "Rebuttal"]
    c = 2 if any(f >= 1 for f in pos) else 1 if pos else -1 if ty & SUP else 0
    s = 2 if 2 in ev else 1 if (ev or "Claim" in ty) else 0
    r = -1 if not opp else 0 if (not rb or v == "wrong_rebuttal") else 2 if 2 in rb else 1
    I = lambda xs: [i for x in xs for i in range(x[2], x[2]+x[3])]
    return (PE, I(own), None, PE, I(opp), None, (c, s, r))
def mod_sample():
    k = int(rng.integers(1, 6)); return (ME, list(rng.choice(len(ME), k, replace=False)), None, ME, [], None, (0, 0, -1))
def fit_idx(idx, turns, cap):
    if len(idx) <= cap: return idx, turns
    k = np.linspace(0, len(idx)-1, cap).astype(int); return [idx[i] for i in k], (None if turns is None else [turns[i] for i in k])
def tensors(items):
    B = len(items); o = np.zeros((B, T, 512), np.float32); om = np.zeros((B, T), np.float32); q = np.zeros((B, S, 512), np.float32); qm = np.zeros((B, S), np.float32); al = np.zeros((B, T, S), np.float32)
    for b, (E1, i1, t1, E2, i2, t2, _) in enumerate(items):
        i1, t1 = fit_idx(i1, t1, T); i2, t2 = fit_idx(i2, t2, S); o[b, :len(i1)] = E1[i1]; om[b, :len(i1)] = 1
        if i2: q[b, :len(i2)] = E2[i2]; qm[b, :len(i2)] = 1
        if i2: al[b, :len(i1), :len(i2)] = 1 if t1 is None else (np.array(t2)[None, :] < np.array(t1)[:, None])
    return [o, om, q, qm, al]
def ddo_sides(r):
    (a1, n1, t1), (a2, n2, t2) = r["sides"]; A, B = list(range(a1, a1+n1)), list(range(a2, a2+n2))
    return (DE, A, t1, DE, B, t2, (-1, -1, -1)), (DE, B, t2, DE, A, t1, (-1, -1, -1))
class Batches(keras.utils.PyDataset):
    def __init__(s, n, bs=32): super().__init__(); s.n, s.bs = n, bs
    def __len__(s): return s.n
    def __getitem__(s, k):
        if MODE == "joint" and k % 3 == 2:
            rs = [dtr[i] for i in rng.integers(0, len(dtr), s.bs)]; a, b = zip(*map(ddo_sides, rs)); y = np.array([[r["y"]] for r in rs], np.float32); yc = -np.ones((s.bs, 3), np.float32)
            return tuple(tensors(a) + tensors(b)), {"s1": yc, "s2": yc, "win": y}
        items = []
        while len(items) < 2*s.bs:
            u = rng.random(); x = mod_sample() if u < .06 else extra_sample() if u < .45 else sample(tr_e[int(rng.integers(len(tr_e)))], VARS[int(rng.integers(len(VARS)))], tr_e)
            if x: items.append(x)
        a, b = items[:s.bs], items[s.bs:]
        return tuple(tensors(a) + tensors(b)), {"s1": np.array([x[6] for x in a], np.float32), "s2": np.array([x[6] for x in b], np.float32), "win": -np.ones((s.bs, 1), np.float32)}
def side_model():
    o, om, q, qm, al = keras.Input((T, 512)), keras.Input((T,)), keras.Input((S, 512)), keras.Input((S,)), keras.Input((T, S))
    proj = L.Dense(128, activation="relu"); drop = L.Dropout(.2); ho, hq = proj(drop(o)), proj(drop(q))
    ctx = L.MultiHeadAttention(2, 32)(ho, hq, attention_mask=ops.cast(al, "bool")) * ops.max(al, axis=-1, keepdims=True)
    z = L.Concatenate()([ho, ctx, ho*ctx]); outs, atts = [], []
    for h in (ho, ho, z):
        a = L.Dense(1)(L.Dense(64, activation="tanh")(h))[..., 0] - 1e9*(1-om); a = ops.softmax(a, axis=1); v = ops.sum(h*a[..., None], 1)
        outs.append(2*L.Dense(1, activation="sigmoid")(L.Dropout(.3)(L.Dense(32, activation="relu")(v)))); atts.append(a)
    return keras.Model([o, om, q, qm, al], [L.Concatenate()(outs), ops.stack(atts, 1)])
side = side_model(); x1 = [keras.Input(t.shape[1:]) for t in side.inputs]; x2 = [keras.Input(t.shape[1:]) for t in side.inputs]
s1, s2 = side(x1)[0], side(x2)[0]; k = L.Dense(1, use_bias=False, kernel_initializer=keras.initializers.Constant(1.5))
win = L.Activation("sigmoid")(k(ops.sum(s1, 1, keepdims=True) - ops.sum(s2, 1, keepdims=True)))
duel = keras.Model(x1 + x2, {"s1": L.Identity(name="s1")(s1), "s2": L.Identity(name="s2")(s2), "win": L.Identity(name="win")(win)})
def mmse(y, p): m = ops.cast(y >= 0, "float32"); return ops.sum(m*(y-p)**2, -1)/ops.maximum(ops.sum(m, -1), 1.)
def mbce(y, p): m = ops.cast(y >= 0, "float32"); return ops.sum(m*keras.losses.binary_crossentropy(ops.maximum(y, 0.), p)[..., None], -1)*2
duel.compile(keras.optimizers.AdamW(5e-4, weight_decay=1e-2), {"s1": mmse, "s2": mmse, "win": mbce})
t = time.time(); duel.fit(Batches(240), epochs=8, verbose=0); print(f"[{MODE}] trained {time.time()-t:.0f}s, params {side.count_params()}", flush=True)
def predict(items, bs=64): return np.concatenate([side.predict(tensors(items[i:i+bs]), verbose=0)[0] for i in range(0, len(items), bs)]) if items else np.zeros((0, 3))
ev = [x for e in te_e for v in ("full", "position_only", "claims_only", "no_rebuttal", "noise", "wrong_rebuttal") for x in [sample(e, v, te_e)] if x] + [mod_sample() for _ in range(400)]
P = predict(ev); Y = np.array([x[6] for x in ev])
for j, n in enumerate(("clarity", "support", "reply")):
    m = Y[:, j] >= 0; yp = np.clip(np.rint(P[m, j]), 0, 2); maj = np.bincount(Y[m, j]).argmax()
    print(f"  heldout {n:8s} n={m.sum():5d} acc {(yp == Y[m, j]).mean():.3f} (majority {(Y[m, j] == maj).mean():.3f}) QWK {cohen_kappa_score(Y[m, j], yp, weights='quadratic'):.3f} dist {np.bincount(Y[m, j], minlength=3)}")
def duel_acc(name, rows, E):
    items = [s for r in rows for s in ddo_sides_E(r, E)]; P = predict(items).reshape(len(rows), 2, 3); y = np.array([r["y"] for r in rows])
    raw = (P[:, 0].sum(1) > P[:, 1].sum(1)) == (y == 1); I = np.clip(np.rint(P), 0, 2).sum(2); tie = I[:, 0] == I[:, 1]
    print(f"  {name}: n={len(rows)} raw-total acc {raw.mean():.3f} | integer: acc {((I[:, 0] > I[:, 1]) == (y == 1))[~tie].mean():.3f} on decided, ties {tie.mean():.2f}, ties-as-errors acc {(((I[:, 0] > I[:, 1]) == (y == 1)) & ~tie).mean():.3f} | mean scores {np.round(P.reshape(-1, 3).mean(0), 2)}")
def ddo_sides_E(r, E):
    (a1, n1, t1), (a2, n2, t2) = r["sides"]; A, B = list(range(a1, a1+n1)), list(range(a2, a2+n2)); return (E, A, t1, E, B, t2, None), (E, B, t2, E, A, t1, None)
duel_acc("DDO test", dte, DE); IE = np.load(f"{D}/iq2/E.npy").astype(np.float32); duel_acc("IQ2", pickle.load(open(f"{D}/iq2/rows.pkl", "rb")), IE)
ru = pd.read_csv(f"{D}/ruarg/train.tsv", sep="\t"); z = np.load(f"{D}/ruarg.npz", allow_pickle=True); Yr = z["y"]; cols = list(z["cols"]); RE = z["e"]
st = np.isin(Yr[:, [i for i, c in enumerate(cols) if "stance" in c]], (0, 2)).any(1); pr = np.isin(Yr[:, [i for i, c in enumerate(cols) if "argument" in c]], (0, 2)).any(1)
Pr = predict([(RE, [i], None, RE, [], None, None) for i in RTE]); print(f"  RuArg held-out 20% (Russian): stance-vs-none AUC by clarity {roc_auc_score(RST[RTE], Pr[:, 0]):.3f} | premise-vs-none AUC by support {roc_auc_score(RPR[RTE], Pr[:, 1]):.3f}"); vi = np.arange(len(XV["y"])); vj = rng.permutation(vi); Pv = predict([(XV["h"], [i], None, XV["p"], [i], None, None) for i in vi] + [(XV["h"], [i], None, XV["p"], [int(j)], None, None) for i, j in zip(vi, vj)]); print(f"  XNLI-ru val: reply score, matched pair vs random pair AUC {roc_auc_score(np.r_[np.ones(len(vi)), np.zeros(len(vi))], Pv[:, 2]):.3f} | contradiction vs random {roc_auc_score(np.r_[np.ones((XV['y']==2).sum()), np.zeros(len(vi))], np.r_[Pv[:len(vi)][XV['y']==2, 2], Pv[len(vi):, 2]]):.3f}")
emb = load_encoder(D); SPL = re.compile(r"(?<=[.!?…])\s+")
def ru_side(turns_own, turns_opp, order):
    own = [(k, s) for k, t in turns_own for s in SPL.split(t)]; opp = [(k, s) for k, t in turns_opp for s in SPL.split(t)]; Eo = emb([s for _, s in own] or ["."]); Ep = emb([s for _, s in opp] or ["."])
    sc, att = side.predict(tensors([(Eo, list(range(len(own))), [k for k, _ in own], Ep, list(range(len(opp))), [k for k, _ in opp], None)]), verbose=0); return sc[0], att[0], own
cases = {"library": ([(1, "Предлагаю открыть библиотеку по субботам на пробный месяц. Тогда ею смогут пользоваться те, кто работает по будням."), (3, "По нашему расчёту, для покрытия расходов нужно 20 посещений за субботу. На каждую из четырёх суббот записались по 30 человек. Через месяц сравним записи с фактической посещаемостью.")],
                     [(2, "Предлагаю сохранить нынешний график. Если читателей по субботам окажется мало, смена не окупится."), (4, "Запись ещё не гарантирует визит. Поэтому я бы сохранил нынешний график.")]),
         "bare theses": ([(1, "Школьную форму нужно отменить.")], [(2, "Школьную форму нужно сохранить.")]),
         "greeting only": ([(2, "Форму нужно отменить: она дорогая, а дети вырастают из неё за год.")], [(3, "Добрый вечер, уважаемые зрители!")])}
for n, (a, b) in cases.items():
    sa, aa, oa = ru_side(a, b, 0); sb, ab, ob = ru_side(b, a, 1)
    print(f"  {n:13s} A {np.round(sa, 2)} -> {np.clip(np.rint(sa), 0, 2).astype(int)}  B {np.round(sb, 2)} -> {np.clip(np.rint(sb), 0, 2).astype(int)} | top support quote A: {oa[int(aa[1][:len(oa)].argmax())][1][:60]} | top reply quote B: {ob[int(ab[2][:len(ob)].argmax())][1][:60]}")
side.save(f"{D}/side_mix_{MODE}.keras")
