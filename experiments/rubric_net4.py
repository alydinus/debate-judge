import sys, pickle, time, json; sys.path.insert(0, sys.argv[2])
from common import *
import keras
from keras import layers as L, ops
from sklearn.metrics import cohen_kappa_score, roc_auc_score
D, MODE, OUT = sys.argv[1], sys.argv[3], sys.argv[4]; T = S = 80; keras.utils.set_random_seed(0); rng = np.random.default_rng(0)
load = lambda f: np.load(f"{D}/{f}").astype(np.float32)
SRC = {"en": (load("persuade/E.npy"), pickle.load(open(f"{D}/persuade/essays.pkl", "rb"))), "ru": (load("persuade/E_ru.npy"), pickle.load(open(f"{D}/persuade/essays_ru.pkl", "rb")))}
HOLD = {"Cell phones at school", "Driverless cars", "Community service"}
TRAIN = {k: (E, [e for e in es if e["prompt"] not in HOLD]) for k, (E, es) in SRC.items()}; TEST = {k: (E, [e for e in es if e["prompt"] in HOLD]) for k, (E, es) in SRC.items()}
ME = load("iq2/mod.npy"); DE = load("ddo/E.npy"); drows = pickle.load(open(f"{D}/ddo/rows.pkl", "rb")); p = rng.permutation(len(drows)); dte, dtr = [drows[i] for i in p[:len(p)//5]], [drows[i] for i in p[len(p)//5:]]
R = dict(np.load(f"{D}/ruarg.npz", allow_pickle=True)); RE, RC = R["e"].astype(np.float32), list(R["cols"]); has = lambda w: np.isin(R["y"][:, [i for i, c in enumerate(RC) if w in c]], (0, 2)).any(1)
RST, RPR = has("stance"), has("argument"); rp = rng.permutation(len(RE)); RTE, RTR = rp[:len(rp)//5], rp[len(rp)//5:]
AQ = [np.load(f"{D}/argq.npz", allow_pickle=True)["e"].astype(np.float32), load("argq_ru.npy")]; TI = [load("ddo/titles.npy"), load("ddo/titles_ru.npy")]; XN = {k: v for k, v in np.load(f"{D}/xnli_train.npz").items()}; XV = {k: v for k, v in np.load(f"{D}/xnli_val.npz").items()}
SUP = {"Claim", "Evidence", "Rebuttal", "Concluding Statement"}; VARS = ["full", "full", "position_only", "claims_only", "window", "no_rebuttal", "noise", "wrong_rebuttal", "short", "short", "short_rebuttal"]
def essay(E, e, v, pool):
    el = e["el"]; opp = [x for x in el if x[0] == "Counterclaim"]; own = [x for x in el if x[0] != "Counterclaim"]; keep = lambda *k: [x for x in own if x[0] in k]
    if v == "position_only": own = keep("Position", "Lead")
    elif v == "claims_only": own = keep("Position", "Claim", "Lead")
    elif v == "noise": own = keep("Lead", "Unannotated")
    elif v == "no_rebuttal": own = [x for x in own if x[0] != "Rebuttal"]
    elif v == "window" and len(own) > 2: i = int(rng.integers(0, len(own)-1)); own = own[i:int(rng.integers(i+2, len(own)+1))]
    elif v == "wrong_rebuttal":
        o = pool[int(rng.integers(len(pool)))]; rb = [x for x in o["el"] if x[0] == "Rebuttal"]
        if not opp or not rb or o["prompt"] == e["prompt"]: return None
        own = [x for x in own if x[0] != "Rebuttal"] + rb
    elif v == "short":
        ev = keep("Evidence", "Claim")
        if not ev: return None
        t, f, a, n = ev[int(rng.integers(len(ev)))]; k = int(rng.integers(1, min(n, 3)+1)); o = int(rng.integers(0, n-k+1)); own = (keep("Position")[:1] if rng.random() < .5 else []) + [(t, f, a+o, k)]
    elif v == "short_rebuttal":
        rb = keep("Rebuttal")
        if not rb or not opp: return None
        t, f, a, n = rb[int(rng.integers(len(rb)))]; k = int(rng.integers(1, min(n, 2)+1)); own = [(t, f, a, k)]
    if not own: return None
    ty = {x[0] for x in own}; f = lambda k: [x[1] for x in own if x[0] == k]; pos, ev, rb = f("Position"), f("Evidence"), f("Rebuttal"); idx = lambda xs: [i for x in xs for i in range(x[2], x[2]+x[3])]
    c = 2 if max(pos, default=-1) >= 1 else 1 if pos else -1 if ty & SUP else 0
    s = -1 if ty == {"Rebuttal"} else 2 if 2 in ev else 1 if (ev or "Claim" in ty) else 0
    r = -1 if not opp else 0 if (not rb or v == "wrong_rebuttal") else 2 if 2 in rb else 1
    return E, idx(own), None, E, idx(opp), None, (c, s, r)
pick = lambda A, k=1: (A, [int(i) for i in rng.integers(0, len(A), k)])
emb = load_encoder(D); import ru_templates as RT; TP, TN = emb(RT.positions), emb(RT.procedural)
def extra():
    u = rng.random(); lang = int(rng.random() < .5)
    if u > .86: E, i = pick(TP); return E, i, None, E, [], None, (2, 0, -1)
    if u > .80: E, i = pick(TN, int(rng.integers(1, 4))); return E, i, None, E, [], None, (0, 0, -1)
    if u < .22: i = [int(x) for x in RTR[rng.integers(0, len(RTR), int(rng.integers(1, 4)))]]; st, pr = RST[i].any(), RPR[i].any(); return RE, i, None, RE, [], None, (2 if st else -1 if pr else 0, 1 if pr else 0, -1)
    if u < .36: E, i = pick(AQ[lang], int(rng.integers(1, 3))); return E, i, None, E, [], None, (-1, 1, -1)
    if u < .50: E, i = pick(TI[lang]); return E, i, None, E, [], None, (2, 0, -1)
    if u < .62: E, i = pick(XN["p"], int(rng.integers(1, 4))); return E, i, None, E, [], None, (0, 0, -1)
    if u < .72: E, i = pick(ME, int(rng.integers(1, 6))); return E, i, None, E, [], None, (0, 0, -1)
    i = int(rng.integers(len(XN["y"]))); m = rng.random() < .5; j = i if m else int(rng.integers(len(XN["y"])))
    return XN["h"], [i], None, XN["p"], [j], None, (-1, -1, (-1 if XN["y"][i] == 1 else 1) if m else 0)
def draw():
    if rng.random() < .4: return extra()
    E, es = TRAIN["ru" if rng.random() < .5 else "en"]; return essay(E, es[int(rng.integers(len(es)))], VARS[int(rng.integers(len(VARS)))], es)
def cap(i, t, n):
    if len(i) <= n: return i, t
    k = np.linspace(0, len(i)-1, n).astype(int); return [i[x] for x in k], None if t is None else [t[x] for x in k]
def tensors(items):
    B = len(items); o, q = np.zeros((B, T, 512), np.float32), np.zeros((B, S, 512), np.float32); om, al, sm = np.zeros((B, T), np.float32), np.zeros((B, T, S), np.float32), np.zeros((B, T, 1), np.float32)
    for b, (E1, i1, t1, E2, i2, t2, _) in enumerate(items):
        i1, t1 = cap(i1, t1, T); i2, t2 = cap(i2, t2, S); n, m = len(i1), len(i2); o[b, :n] = E1[i1]; om[b, :n] = 1
        if m:
            q[b, :m] = E2[i2]; a = np.ones((n, m), np.float32) if t1 is None else (np.array(t2)[None] < np.array(t1)[:, None]).astype(np.float32); al[b, :n, :m] = a
            sm[b, :n, 0] = np.where(a > 0, o[b, :n] @ q[b, :m].T, 0).max(1)
    return [o, om, q, al, sm]
def duel_items(r, E):
    (a1, n1, t1), (a2, n2, t2) = r["sides"]; A, B = list(range(a1, a1+n1)), list(range(a2, a2+n2)); return (E, A, t1, E, B, t2, None), (E, B, t2, E, A, t1, None)
class Batches(keras.utils.PyDataset):
    def __len__(s): return 300
    def __getitem__(s, k):
        if MODE == "joint" and k % 4 == 3:
            rs = [dtr[i] for i in rng.integers(0, len(dtr), 32)]; a, b = zip(*[duel_items(r, DE) for r in rs]); n = -np.ones((32, 3), np.float32); return tuple(tensors(a)+tensors(b)), {"s1": n, "s2": n, "win": np.array([[r["y"]] for r in rs], np.float32)}
        it = []
        while len(it) < 64: x = draw(); it += [x] if x else []
        y = np.array([x[6] for x in it], np.float32); return tuple(tensors(it[:32])+tensors(it[32:])), {"s1": y[:32], "s2": y[32:], "win": -np.ones((32, 1), np.float32)}
def side_net():
    o, om, q, al, sm = keras.Input((T, 512)), keras.Input((T,)), keras.Input((S, 512)), keras.Input((T, S)), keras.Input((T, 1))
    proj, drop = L.Dense(128, activation="relu"), L.Dropout(.2); ho, hq = proj(drop(o)), proj(drop(q))
    ctx = L.MultiHeadAttention(2, 32)(ho, hq, attention_mask=ops.cast(al, "bool"))*ops.max(al, -1, keepdims=True)
    outs, atts = [], []
    for h in (ho, ho, L.Dense(128, activation="relu")(L.Concatenate()([ho, ctx, ho*ctx, sm, sm*sm]))):
        a = ops.softmax(L.Dense(1)(L.Dense(64, activation="tanh")(h))[..., 0] - 1e9*(1-om), axis=1); v = ops.sum(h*a[..., None], 1)
        outs.append(2*L.Dense(1, activation="sigmoid")(L.Dropout(.3)(L.Dense(32, activation="relu")(v)))); atts.append(a)
    return keras.Model([o, om, q, al, sm], [L.Concatenate()(outs), ops.stack(atts, 1)])
side = side_net(); x1, x2 = [keras.Input(t.shape[1:]) for t in side.inputs], [keras.Input(t.shape[1:]) for t in side.inputs]; s1, s2 = side(x1)[0], side(x2)[0]
win = keras.ops.sigmoid(L.Dense(1, use_bias=False, kernel_initializer=keras.initializers.Constant(1.5))(ops.sum(s1, 1, keepdims=True)-ops.sum(s2, 1, keepdims=True)))
duel = keras.Model(x1+x2, {"s1": L.Identity(name="s1")(s1), "s2": L.Identity(name="s2")(s2), "win": L.Identity(name="win")(win)})
def mmse(y, p): m = ops.cast(y >= 0, "float32"); return ops.sum(m*(y-p)**2, -1)/ops.maximum(ops.sum(m, -1), 1.)
def mbce(y, p): m = ops.cast(y >= 0, "float32"); return 2*m[..., 0]*keras.losses.binary_crossentropy(ops.maximum(y, 0.), p)
duel.compile(keras.optimizers.AdamW(5e-4, weight_decay=1e-2), {"s1": mmse, "s2": mmse, "win": mbce}); t = time.time(); duel.fit(Batches(), epochs=8, verbose=0); print(f"== {MODE}: trained {time.time()-t:.0f}s, {side.count_params()} params", flush=True); side.save(OUT)
def predict(items, bs=64): return np.concatenate([side.predict(tensors(items[i:i+bs]), verbose=0)[0] for i in range(0, len(items), bs)])
def fit_thresholds(y, p):
    g = np.arange(.1, 1.95, .05); return max(((a, b) for a in g for b in g if b > a), key=lambda t: cohen_kappa_score(y, (p >= t[0]).astype(int)+(p >= t[1]).astype(int), weights="quadratic"))
items = {k: [x for e in es for v in ("full", "position_only", "claims_only", "no_rebuttal", "noise", "wrong_rebuttal") for x in [essay(E, e, v, es)] if x] for k, (E, es) in TEST.items()}; P = {k: predict(v) for k, v in items.items()}; Y = {k: np.array([x[6] for x in v]) for k, v in items.items()}; half = np.arange(len(Y["ru"])) % 2 == 0; TH = {}
for j, n in enumerate(("clarity", "support", "reply")):
    m = Y["ru"][:, j] >= 0; TH[n] = fit_thresholds(Y["ru"][m & half, j], P["ru"][m & half, j])
    for k in ("en", "ru"):
        sel = (Y[k][:, j] >= 0) & (np.ones(len(Y[k]), bool) if k == "en" else ~half); y, q = Y[k][sel, j], P[k][sel, j]; z = (q >= TH[n][0]).astype(int)+(q >= TH[n][1]).astype(int); maj = np.bincount(y).argmax()
        print(f"  {k} {n:8s} n={len(y):5d} acc {(z == y).mean():.3f} (majority {(y == maj).mean():.3f}) macro-recall {np.mean([(z[y == c] == c).mean() for c in np.unique(y)]):.3f} QWK {cohen_kappa_score(y, z, weights='quadratic'):.3f} thresholds {np.round(TH[n], 2)}")
grade = lambda P: np.stack([(P[:, j] >= TH[n][0]).astype(int)+(P[:, j] >= TH[n][1]).astype(int) for j, n in enumerate(("clarity", "support", "reply"))], 1)
for name, rows, E in (("DDO test", dte, DE), ("IQ2", pickle.load(open(f"{D}/iq2/rows.pkl", "rb")), load("iq2/E.npy"))):
    P2 = predict([x for r in rows for x in duel_items(r, E)]); y = np.array([r["y"] for r in rows]) == 1; raw = P2.reshape(-1, 2, 3).sum(2); I = grade(P2).reshape(-1, 2, 3).sum(2); tie = I[:, 0] == I[:, 1]; ok = (I[:, 0] > I[:, 1]) == y
    print(f"  {name}: n={len(y)} raw acc {((raw[:, 0] > raw[:, 1]) == y).mean():.3f} | integer on decided {ok[~tie].mean():.3f}, ties {tie.mean():.2f} | mean grades {np.round(grade(P2).mean(0), 2)}")
Pr = predict([(RE, [int(i)], None, RE, [], None, None) for i in RTE]); print(f"  RuArg held-out: stance AUC {roc_auc_score(RST[RTE], Pr[:, 0]):.3f} premise AUC {roc_auc_score(RPR[RTE], Pr[:, 1]):.3f}")
v = np.arange(len(XV["y"])); w = rng.permutation(v); a = predict([(XV["h"], [i], None, XV["p"], [i], None, None) for i in v])[:, 2]; b = predict([(XV["h"], [i], None, XV["p"], [int(j)], None, None) for i, j in zip(v, w)])[:, 2]; print(f"  XNLI-ru reply: matched vs random AUC {roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]):.3f}")
SPL = re.compile(r"(?<=[.!?…])\s+")
def grade_side(own, opp):
    o, q = [(k, s) for k, t in own for s in SPL.split(t)], [(k, s) for k, t in opp for s in SPL.split(t)]; Eo, Eq = emb([s for _, s in o]), emb([s for _, s in q]); sc, at = side.predict(tensors([(Eo, list(range(len(o))), [k for k, _ in o], Eq, list(range(len(q))), [k for k, _ in q], None)]), verbose=0); return sc[0], grade(sc)[0], [o[int(at[0, j, :len(o)].argmax())][1] for j in range(3)]
LA, LB = [(1, "Предлагаю открыть библиотеку по субботам на пробный месяц. Тогда ею смогут пользоваться те, кто работает по будням."), (3, "По нашему расчёту, для покрытия расходов нужно 20 посещений за субботу. На каждую из четырёх суббот записались по 30 человек. Через месяц сравним записи с фактической посещаемостью.")], [(2, "Предлагаю сохранить нынешний график. Если читателей по субботам окажется мало, смена не окупится."), (4, "Запись ещё не гарантирует визит. Поэтому я бы сохранил нынешний график.")]
for n, (a, b) in {"library": (LA, LB), "bare theses": ([(1, "Школьную форму нужно отменить.")], [(2, "Школьную форму нужно сохранить.")]), "greeting only": ([(2, "Форму нужно отменить: она дорогая, а дети вырастают из неё за год.")], [(3, "Добрый вечер, уважаемые зрители!")])}.items():
    (ra, ga, qa), (rb, gb, qb) = grade_side(a, b), grade_side(b, a); print(f"  {n:13s} A {np.round(ra, 2)} -> {ga}  B {np.round(rb, 2)} -> {gb} | A support quote: {qa[1][:55]} | B reply quote: {qb[2][:55]}")
json.dump({k: [float(x) for x in v] for k, v in TH.items()}, open(OUT+".thresholds.json", "w"))
