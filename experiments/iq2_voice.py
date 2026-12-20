"""Offline speaker attribution audit. All voice vectors stay in process memory."""
import json
from pathlib import Path
import sys

import numpy as np

STEP = 6


def decode(path):
    import av
    with av.open(str(path), format="mp3") as container:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        return np.concatenate([block.to_ndarray().ravel()
            for frame in container.decode(audio=0) for block in resampler.resample(frame)])


def grid(path, model, seconds=STEP, bounds=None):
    import sherpa_onnx as so
    extractor = so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(
        model=str(model), num_threads=1))
    audio = decode(path)
    if bounds is not None:
        audio = audio[bounds[0]*16000:bounds[1]*16000]
    vectors = []
    size = seconds*16000
    for i in range(0, len(audio)-size+1, size):
        stream = extractor.create_stream()
        stream.accept_waveform(16000, audio[i:i+size])
        stream.input_finished()
        v = np.asarray(extractor.compute(stream))
        vectors.append(v/max(np.linalg.norm(v), 1e-9))
    return np.stack(vectors)


def intervals(n, spans):
    # 0 moderator, 1 and 2 for, 3 and 4 against. -1 means unreviewed.
    labels = np.full(n, -1)
    starts = np.arange(n)*STEP
    for person, a, b in spans:
        if not (0 <= person <= 4 and 0 <= a < b <= (n+1)*STEP):
            raise ValueError("invalid span")
        m = (starts >= a) & (starts+STEP <= b)
        if (labels[m] >= 0).any():
            raise ValueError("overlap")
        labels[m] = person
    return labels


def assign(v, enrollment, threshold=.35, margin=.08):
    if set(enrollment[enrollment >= 0]) != set(range(5)):
        raise ValueError("need reference speech for all roles")
    centroids = np.stack([v[enrollment == k].mean(0) for k in range(5)])
    centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-9)
    similarity = v@centroids.T
    best = similarity.argmax(1)
    second, first = np.sort(similarity, axis=1)[:, -2:].T
    return np.where((first >= threshold) & (first-second >= margin), best, -1)


def assess(v, spec, threshold=.35, margin=.08):
    enroll = intervals(len(v), spec["enroll"])
    p = assign(v, enroll, threshold, margin)
    used = enroll >= 0
    results = {}
    for name in ("speeches", "host", "discussion", "audience"):
        truth = intervals(len(v), spec.get(name, []))
        mask = truth >= 0
        if name in ("host", "audience") and (truth[mask] != 0).any():
            raise ValueError("nonparticipant expected")
        if (mask & used).any():
            raise ValueError("evaluation overlaps another set")
        used |= mask
        accepted = mask & (p > 0)
        side = np.array([0,1,1,2,2,-1])
        results[name] = dict(total=int(mask.sum()), accepted=int(accepted.sum()),
            correct_side=int((accepted & (side[p] == side[truth])).sum()),
            correct_person=int((accepted & (p == truth)).sum()),
            called_host=int((mask & (p == 0)).sum()))
    return results


def consistency(v, short, spec):
    """Compare each accepted decision with two half windows. This is not accuracy."""
    start, end = spec["middle"]
    if start % STEP or end % STEP or len(short) != (end-start)//3:
        raise ValueError("misaligned intervals")
    ref = intervals(len(v), spec["enroll"])
    if (ref[start//STEP:end//STEP] >= 0).any():
        raise ValueError("reference included in discussion")
    labels = np.concatenate([ref, np.full(len(short), -1)])
    p = assign(np.vstack([v,short]), labels, .5, .12)
    full = p[start//STEP:end//STEP]
    half = p[len(v):].reshape(-1,2)
    kept = full > 0
    agree = (half == full[:,None]).all(1)
    opposite = ((half > 0) & ((half > 2) != (full[:,None] > 2))).any(1)
    return dict(total=len(full), accepted=int(kept.sum()),
                confirmed=int((kept & agree).sum()),
                opposing_side=int((kept & opposite).sum()),
                host_in_half=int((kept & (half==0).any(1)).sum()))


def review_text(audio):
    """Optional ASR for locating introductions. Never feed the transcript to the classifier."""
    from faster_whisper import BatchedInferencePipeline, WhisperModel
    model = WhisperModel("tiny.en", device="cpu", compute_type="int8",
                         cpu_threads=3, local_files_only=True)
    samples = decode(audio)
    duration = len(samples)//16000
    for j,(a,b) in enumerate([(0,1200), (1200,duration-490)]):
        pipe = BatchedInferencePipeline(model=model)
        parts = pipe.transcribe(samples[16000*a:16000*b], language="en",
                                beam_size=1, batch_size=6, word_timestamps=True)[0]
        rows = [[round(s.start+a,2),round(s.end+a,2),s.text] for s in parts]
        audio.with_suffix(f".{j}.json").write_text(json.dumps(rows))
    tail = model.transcribe(samples[-490*16000:], language="en", beam_size=1,
                            condition_on_previous_text=False, temperature=0)[0]
    audio.with_suffix(".tail.json").write_text(json.dumps(
        [[round(s.start,1),s.text] for s in tail]))


def main(d):
    import hashlib
    expected = "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b"
    if hashlib.sha256((d/"speaker.onnx").read_bytes()).hexdigest() != expected:
        raise ValueError("wrong embedding model")
    for audio in sorted(d.glob("*.mp3")):
        spec = audio.with_suffix(".review.json")
        if not spec.exists():
            continue
        x = grid(audio, d/"speaker.onnx")
        review = json.loads(spec.read_text())
        if "middle" in review:
            short = grid(audio, d/"speaker.onnx", 3, review["middle"])
            print(audio.stem, consistency(x,short,review))
        for cutoff, gap in [(0.,0.), (.35,.08), (.5,.12)]:
            print(audio.stem, cutoff, gap, assess(x, review, cutoff, gap))


if __name__ == "__main__":
    if sys.argv[1] == "transcribe":
        review_text(Path(sys.argv[2]))
    else:
        main(Path(sys.argv[1]))
