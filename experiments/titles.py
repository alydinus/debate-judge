import sys, json; sys.path.insert(0, sys.argv[2])
from common import *
D = sys.argv[1]; t = sorted({o["title"].strip() for o in json.load(open(f"{D}/ddo/clean.json")) if o.get("title") and 4 <= len(o["title"].split()) <= 15})
np.save(f"{D}/ddo/titles.npy", load_encoder(D)(t).astype(np.float16)); print(len(t), "titles", t[:5])
