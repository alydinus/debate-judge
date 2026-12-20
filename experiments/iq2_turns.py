"""Compare speaker attribution on the same manually reviewed turns."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from iq2_short import centers, classify, truth_at
from iq2_voice import decode


def vectors(audio, model, starts, seconds):
    import sherpa_onnx as so
    e = so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(
        model=str(model), num_threads=1))
    result = []
    for t in starts:
        stream = e.create_stream()
        stream.accept_waveform(16000, audio[round(t*16000):round((t+seconds)*16000)])
        stream.input_finished()
        v = np.asarray(e.compute(stream))
        result.append(v/max(np.linalg.norm(v), 1e-9))
    return np.stack(result)


def decide(starts, seconds, predictions, a, b):
    # Use only windows inside the turn. Require a majority of all windows,
    # including rejected windows, and a consistent person.
    mask = (starts >= a) & (starts+seconds <= b)
    p = predictions[mask]
    if not len(p):
        return -1
    counts = np.bincount(p[p >= 0], minlength=5)
    k = counts.argmax()
    return int(k) if counts[k] > len(p)/2 else -1


def speaker_runs(starts, seconds, predictions):
    """Return sustained runs of adjacent confident windows."""
    runs = []
    first = 0
    for i in range(1, len(predictions)+1):
        if (i < len(predictions) and predictions[i] == predictions[first]
                and 0 < starts[i]-starts[i-1] <= 1.01):
            continue
        if i-first >= 2 and predictions[first] >= 0:
            runs.append((float(starts[first]), float(starts[i-1]+seconds),
                         int(predictions[first])))
        first = i
    return runs


def segment_decide(starts, seconds, predictions, a, b):
    """Require sustained evidence and abstain on sustained speaker changes."""
    mask = (starts >= a) & (starts+seconds <= b)
    t, p = starts[mask], predictions[mask]
    if not len(p):
        return -1
    if len(p) == 1:
        return int(p[0])
    sustained = {person for _, _, person in speaker_runs(t, seconds, p)}
    if len(sustained) != 1:
        return -1
    k = sustained.pop()
    return k if np.sum(p == k) > len(p)/2 else -1


def score(truth, pred):
    y, p = np.array(truth), np.array(pred)
    side = np.array([0,1,1,2,2,-1])
    accepted = p > 0
    return dict(total=len(y), accepted=int(accepted.sum()),
        correct_side=int((accepted & (side[p] == side[y])).sum()),
        correct_person=int((accepted & (p == y)).sum()),
        host_false_accept=int((accepted & (y == 0)).sum()),
        transition_rejected=int(((y < 0) & (p < 0)).sum()),
        transition_accepted=int(((y < 0) & accepted).sum()),
        rejected=int((p < 0).sum()))


def validate_turns(enroll, turns):
    spans = sorted((a, b) for _, a, b, _ in turns)
    if any(not 0 <= a < b for a, b in spans):
        raise ValueError("invalid turn")
    if any(b > c for (_, b), (c, _) in zip(spans, spans[1:])):
        raise ValueError("overlapping turns")
    if any(max(a,c) < min(b,e) for a,b in spans for _,c,e in enroll):
        raise ValueError("turn overlaps reference")


def run(d, pattern="*.turns.json"):
    model = d/"speaker.onnx"
    if hashlib.sha256(model.read_bytes()).hexdigest() != (
        "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b"):
        raise ValueError("unexpected model")
    for specfile in sorted(d.glob(pattern)):
        spec = json.loads(specfile.read_text())
        audio = decode(d/(specfile.name.split(".")[0]+".mp3"))
        enroll, turns = spec["enroll"], spec["turns"]
        validate_turns(enroll, turns)
        ref_starts = np.array([t for _,a,b in enroll for t in np.arange(a,b-2+.01,1)])
        ref_labels = truth_at(ref_starts,2,enroll)
        c = centers(vectors(audio,model,ref_starts,2),ref_labels)
        for seconds, hop in ((6,6),(2,1)):
            # Both methods receive the same manually reviewed turn boundaries.
            starts = np.array(sorted({float(t) for _,a,b,_ in turns
                for t in np.arange(a,b-seconds+.001,hop)}))
            if len(starts):
                p = classify(vectors(audio,model,starts,seconds),c,.6,.15)
            else:
                p = np.array([],dtype=int)
            decider = decide if seconds == 6 else segment_decide
            predictions = [decider(starts,seconds,p,a,b) for _,a,b,_ in turns]
            print(specfile.name,seconds,score([k for k,_,_,_ in turns],predictions),flush=True)
            for kind in ("discussion","host","transition"):
                ix = [i for i,t in enumerate(turns) if t[3]==kind]
                if ix:
                    print(kind, score([turns[i][0] for i in ix],
                                      [predictions[i] for i in ix]),flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "*.turns.json")
