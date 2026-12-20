"""Local ASR of public podcast files. Audio and transcripts stay outside Git."""
import json
import sys
from pathlib import Path


def transcribe(root, ids):
    import av
    import numpy as np
    from faster_whisper import WhisperModel, BatchedInferencePipeline

    model = WhisperModel("tiny.en", device="cpu", compute_type="int8",
                         cpu_threads=4, local_files_only=True)
    pipe = BatchedInferencePipeline(model=model)
    for n in ids:
        target = root/f"{n}.full.json"
        if target.exists():
            continue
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
        target.write_text(json.dumps(rows), encoding="utf-8")
        print(n,len(audio)/16000,len(rows),flush=True)


if __name__ == "__main__":
    transcribe(Path(sys.argv[1]), [int(n) for n in sys.argv[2:]])
