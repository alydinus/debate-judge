import sys, pickle, numpy as np
D = sys.argv[1]; rows = pickle.load(open(f"{D}/ddo/rows.pkl", "rb")); E = np.load(f"{D}/ddo/E.npy").astype(np.float32); rng = np.random.default_rng(0)
c = lambda s: (lambda v: v/np.linalg.norm(v))(E[s[0]:s[0]+s[1]].mean(0)); C = np.array([[c(r["sides"][0]), c(r["sides"][1])] for r in rows]); perm = rng.permutation(len(rows)); perm = np.where(perm == np.arange(len(rows)), (perm+1) % len(rows), perm)
same, diff = (C[:, 0]*C[:, 1]).sum(1), (C[:, 0]*C[perm, 1]).sum(1)
for n, x in (("same debate", same), ("different debates", diff)): print(f"{n:18s} cos: p1 {np.quantile(x,.01):.3f} p5 {np.quantile(x,.05):.3f} median {np.median(x):.3f} p95 {np.quantile(x,.95):.3f}")
for t in (.3, .4, .5, .6): print(f"threshold {t}: rejects {(same<t).mean():.3f} of real debates, catches {(diff<t).mean():.3f} of mismatched")
