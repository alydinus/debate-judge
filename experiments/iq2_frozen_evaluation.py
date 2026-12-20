"""Freeze one judge's IQ2 predictions before opening the outcome file."""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

from iq2_audio import archive, features, fit, predict, tf, CUE, EVENT
from iq2_full_judge import check_text_split, load_reviewed
from iq2_response import normalized, shingles


TRAIN = (117, 118, 119, 120, 121, 122, 124, 125, 126, 127, 128, 129, 130,
         131, 132, 133, 135, 137, 138, 140, 141, 142, 143, 160, 161, 165,
         166, 171, 172, 173, 174, 176, 177, 178)
META = re.compile(
    r"\b(?:this house|(?:affirmative|negative) (?:team|side)|"
    r"(?:our|my|the) (?:opponents?|proposition|opposition)|"
    r"(?:i|we) (?:affirm|negate|oppose|support) (?:this|the) "
    r"(?:motion|resolution|proposition)|(?:first|second|third) speaker|"
    r"(?:moderator|audience) (?:vote|voting)|(?:winner|winning team) "
    r"(?:is|was)|(?:voting|final) results)\b", re.I)
RESULT = re.compile(r"\b(?:final (?:results|tally)|(?:the )?winner (?:is|was)|"
                    r"(?:second|final) vote (?:is|was)|declared (?:the |our )?winner)\b", re.I)


def clean_first(parts):
    """Take the first 100 words after fixed sentence-level exclusions."""
    words = []
    for text in parts:
        for sentence in re.split(r"(?<=[.!?])\s+|[\r\n]+", text):
            if RESULT.search(sentence):
                raise ValueError("result announcement in participant text")
            if CUE.search(sentence) or EVENT.search(sentence) or META.search(sentence):
                continue
            sentence = re.sub(r"[\[({][^\])}]*[\])}]", " ", sentence)
            words.extend(re.findall(r"[a-z]+", sentence.lower()))
            if len(words) >= 100:
                return [" ".join(words[i:i+25]) for i in range(0, 100, 25)]
    raise ValueError("insufficient clean participant text")


def participant_texts(path):
    sides = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            u = json.loads(line)
            side = u["meta"].get("speakertype")
            if side in ("for", "against"):
                sides.setdefault(u["root"], {}).setdefault(side, []).append(u["text"])
    if any(set(s) != {"for", "against"} for s in sides.values()):
        raise ValueError("missing participant side")
    return sides


def overlap_counts(training, raw):
    train_text = [" ".join(side) for pair in training for side in pair]
    grams = set().union(*(shingles(t) for t in train_text))
    exact = {normalized(t) for t in train_text}
    return {cid: any(normalized(" ".join(parts)) in exact or
                     bool(shingles(" ".join(parts)) & grams)
                     for parts in sides.values())
            for cid, sides in raw.items()}


def freeze(root, archive_root, corpus, destination):
    tf.config.experimental.enable_op_determinism()
    full = load_reviewed(root, TRAIN)
    # Training outcomes belong exclusively to the independent podcast archive.
    _, targets = archive(archive_root, "all.txt")
    ids = [int(l.split()[0]) for l in (archive_root/"all.txt").read_text().splitlines()
           if l.strip()]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate training archive ID")
    y = targets[[ids.index(n) for n in TRAIN]]
    raw = participant_texts(corpus/"utterances.jsonl")
    overlap = overlap_counts(full, raw)
    test_ids = sorted(raw)
    blocks = [[clean_first(raw[cid][side]) for side in ("for", "against")]
              for cid in test_ids]
    cfg = fit(features(archive_root, full), y, .35, .1)
    x = features(archive_root, blocks)
    grades = predict(x, cfg)
    np.testing.assert_allclose(grades[:, ::-1], predict(x[:, ::-1], cfg), atol=1e-6)
    payload = dict(ids=test_ids, grades=grades.tolist(), config=cfg,
                   overlap_ids=[cid for cid in test_ids if overlap[cid]],
                   input_sha256=hashlib.sha256(json.dumps(blocks, ensure_ascii=True)
                                               .encode()).hexdigest())
    data = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    with destination.open("xb") as f:
        f.write(data)
    digest = hashlib.sha256(data).hexdigest()
    print("Frozen", len(test_ids), "overlap episodes", sum(overlap.values()), "SHA256", digest)


def score(corpus, frozen):
    data = frozen.read_bytes()
    payload = json.loads(data)
    # This is the only function that reads IQ2 outcome labels.
    truth = json.loads((corpus/"conversations.json").read_text(encoding="utf-8"))
    if set(payload["ids"]) != set(truth):
        raise ValueError("prediction and outcome IDs differ")
    rows = [(cid, np.asarray(g)) for cid, g in zip(payload["ids"], payload["grades"])
            if truth[cid]["winner"] != "tie"]
    if len(rows) != 105 or any(truth[cid]["winner"] not in ("for", "against")
                               for cid, _ in rows):
        raise ValueError("unexpected original IQ2 cohort")
    for rounded in (False, True):
        pred = []
        for cid, g in rows:
            v = np.rint(g) if rounded else g
            delta = v[0].sum() - v[1].sum()
            pred.append("for" if delta > 0 else "against" if delta < 0 else "tie")
        hits = sum(p == truth[cid]["winner"] for p, (cid, _) in zip(pred, rows))
        print("rounded" if rounded else "continuous", hits, "/", len(rows),
              "ties", pred.count("tie"))
    print("Overlap in scored cohort", len(set(payload["overlap_ids"]) & {c for c, _ in rows}))


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze(*(Path(p) for p in sys.argv[2:6]))
    elif sys.argv[1] == "score":
        score(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise ValueError("expected freeze or score")
