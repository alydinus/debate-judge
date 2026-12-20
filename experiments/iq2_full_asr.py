"""Local ASR of public podcast files. Audio and transcripts stay outside Git."""
import json
import math
import os
import sys
from pathlib import Path


def valid_rows(rows, duration=None):
    if not isinstance(rows, list) or not rows:
        return False
    previous = -1
    for row in rows:
        if not isinstance(row, list) or len(row) != 3:
            return False
        a,b,text = row
        if not isinstance(a,(float,int)) or not isinstance(b,(float,int)):
            return False
        if not math.isfinite(a) or not math.isfinite(b) or not 0 <= a <= b or a < previous:
            return False
        if duration is not None and b > duration+2:
            return False
        if not isinstance(text,str) or not text.strip():
            return False
        previous = a
    # Full recordings can have short stretches of music or silence at the edges.
    if duration is not None and (rows[0][0] > 30 or rows[-1][1] < duration-30):
        return False
    return True


def valid_file(path, duration=None):
    try:
        return valid_rows(json.loads(path.read_text(encoding="utf-8")), duration)
    except (OSError, ValueError):
        return False


def audit(root, ids):
    """Check local transcript structure against MP3 duration without exposing text."""
    import av

    result = {"valid": [], "missing": [], "invalid": []}
    for n in dict.fromkeys(ids):
        target = root/f"{n}.full.json"
        if not target.exists():
            result["missing"].append(n)
            continue
        try:
            with av.open(str(root/f"{n}.mp3"), format="mp3") as container:
                duration = container.duration / av.time_base if container.duration else None
            ok = duration is not None and valid_file(target, duration)
        except (OSError, ValueError):
            ok = False
        result["valid" if ok else "invalid"].append(n)
    return result


def transcribe(root, ids):
    ids = list(dict.fromkeys(ids))
    if not ids:
        return
    import av
    import numpy as np
    from faster_whisper import WhisperModel, BatchedInferencePipeline

    pending = {}
    for n in ids:
        target = root/f"{n}.full.json"
        with av.open(str(root/f"{n}.mp3"), format="mp3") as container:
            duration = container.duration / av.time_base if container.duration else None
        if duration is None or not valid_file(target, duration):
            pending[n] = duration
    if not pending:
        return
    model = WhisperModel("tiny.en", device="cpu", compute_type="int8",
                         cpu_threads=4, local_files_only=True)
    pipe = BatchedInferencePipeline(model=model)
    for n in pending:
        target = root/f"{n}.full.json"
        lock = root/f"{n}.asr.lock"
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            print(n,"locked",flush=True)
            continue
        with os.fdopen(fd, "w") as stream:
            stream.write(str(os.getpid()))
        try:
            # Another worker may have completed the file before this lock was acquired.
            if pending[n] is None or not valid_file(target, pending[n]):
                process(root,n,target,pipe,av,np)
        finally:
            lock.unlink(missing_ok=True)


def process(root,n,target,pipe,av,np):
    with av.open(str(root/f"{n}.mp3"), format="mp3") as container:
        resample = av.AudioResampler(format="flt", layout="mono", rate=16000)
        audio = np.concatenate([b.to_ndarray().ravel()
            for frame in container.decode(audio=0) for b in resample.resample(frame)])
    rows = []
    for start in range(0, len(audio), 600*16000):
        for s in pipe.transcribe(audio[start:start+600*16000], language="en",
                                 beam_size=1, batch_size=6)[0]:
            rows.append([round(start/16000+s.start,2),
                         round(start/16000+s.end,2),s.text])
    if not valid_rows(rows,len(audio)/16000):
        raise ValueError("invalid transcription")
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(rows), encoding="utf-8")
    temporary.replace(target)
    print(n,len(audio)/16000,len(rows),flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--audit":
        print(json.dumps(audit(Path(sys.argv[2]), map(int, sys.argv[3:]))))
    else:
        transcribe(Path(sys.argv[1]), [int(n) for n in sys.argv[2:]])
