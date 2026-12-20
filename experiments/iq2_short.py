"""Offline evaluation of short-window speaker assignment."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from iq2_voice import decode, grid, intervals, assign, STEP


def windows(audio, model, seconds=2, hop=1):
    import sherpa_onnx as so
    e = so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(
        model=str(model), num_threads=1))
    size = seconds*16000
    vectors = []
    for i in range(0, len(audio)-size+1, hop*16000):
        stream = e.create_stream()
        stream.accept_waveform(16000, audio[i:i+size])
        stream.input_finished()
        v = np.asarray(e.compute(stream))
        vectors.append(v / max(np.linalg.norm(v), 1e-9))
    return np.stack(vectors)


def centers(v, labels):
    if set(labels[labels >= 0]) != set(range(5)):
        raise ValueError("missing reference")
    c = np.stack([v[labels == k].mean(0) for k in range(5)])
    return c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-9)


def classify(v, c, threshold, margin):
    sim = v @ c.T
    best = sim.argmax(1)
    second, first = np.sort(sim, axis=1)[:, -2:].T
    return np.where((first >= threshold) & (first-second >= margin), best, -1)


def truth_at(starts, seconds, spans):
    y = np.full(len(starts), -1)
    for person, a, b in spans:
        m = (starts >= a) & (starts+seconds <= b)
        if (y[m] >= 0).any():
            raise ValueError("overlapping review")
        y[m] = person
    return y


def intersects(starts, seconds, spans):
    """Any positive overlap with a reference interval, including partial windows."""
    mask = np.zeros(len(starts), dtype=bool)
    for _, a, b in spans:
        if not 0 <= a < b:
            raise ValueError("invalid reference interval")
        mask |= (starts < b) & (starts+seconds > a)
    return mask


def evaluate(y, p):
    m = y >= 0
    accepted = m & (p > 0)
    side = np.array([0,1,1,2,2,-1])
    return dict(total=int(m.sum()), accepted=int(accepted.sum()),
        correct_side=int((accepted & (side[p] == side[y])).sum()),
        correct_person=int((accepted & (p == y)).sum()),
        host_accepted=int((accepted & (y == 0)).sum()))


def run(d):
    expected = "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b"
    model = d/"speaker.onnx"
    if hashlib.sha256(model.read_bytes()).hexdigest() != expected:
        raise ValueError("unexpected model")
    for n in ("145","148","149"):
        spec = json.loads((d/(n+".review.json")).read_text())
        audio = decode(d/(n+".mp3"))
        # Restrict embedding extraction to annotated intervals.
        for seconds, hop in [(6,6),(2,1),(3,1)]:
            spans = sum([spec.get(g,[]) for g in
                         ("enroll","speeches","discussion","host","audience")],[])
            starts = sorted({i for _,a,b in spans
                             for i in range(int(np.ceil(a/hop))*hop,b-seconds+1,hop)})
            import sherpa_onnx as so
            e = so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(
                model=str(model),num_threads=1))
            vectors = []
            for t in starts:
                stream = e.create_stream()
                stream.accept_waveform(16000,audio[t*16000:(t+seconds)*16000])
                stream.input_finished()
                v = np.asarray(e.compute(stream))
                vectors.append(v/max(np.linalg.norm(v),1e-9))
            v = np.stack(vectors)
            starts = np.array(starts)
            ref = truth_at(starts,seconds,spec["enroll"])
            c = centers(v,ref)
            for threshold, margin in [(0.5,.12),(.6,.15),(.65,.2)]:
                p = classify(v,c,threshold,margin)
                for group in ("speeches","discussion","host","audience"):
                    y = truth_at(starts,seconds,spec.get(group,[]))
                    y[intersects(starts, seconds, spec["enroll"])] = -1
                    print(n,seconds,threshold,group,evaluate(y,p),flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
