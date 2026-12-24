"""Speak audio/script.json with Kokoro (local), then time each word with Whisper."""
import json, pathlib, sys
import numpy as np, soundfile as sf
from kokoro_onnx import Kokoro
from faster_whisper import WhisperModel
from scipy.signal import resample_poly

here = pathlib.Path(__file__).parent
out = here.parent / "assets/voice"
cfg = json.loads((here / "script.json").read_text())
cache = pathlib.Path.home() / ".cache/hyperframes/tts"
k = Kokoro(str(next(cache.rglob("*.onnx"))), str(next(cache.rglob("voices*.bin"))))
w = WhisperModel("base.en", device="cpu", compute_type="int8")
only = set(sys.argv[1:])
timings = here / "words"  # one file per line, so several processes can share the work
timings.mkdir(exist_ok=True)
for id_, text in cfg["lines"]:
    if only and id_ not in only:
        continue
    a, sr = k.create(text, voice=cfg["voice"], speed=cfg["speed"], lang="en-us")
    on = np.flatnonzero(np.abs(a) > 0.01)
    a = a[max(0, on[0] - int(.02 * sr)): on[-1] + int(.12 * sr)]
    sf.write(out / f"{id_}.wav", a, sr)
    segs, _ = w.transcribe(resample_poly(a, 2, 3).astype("float32"), word_timestamps=True, language="en")
    words = [(x.word.strip(), round(float(x.start), 2), round(float(x.end), 2)) for s in segs for x in s.words]
    m = {"dur": round(len(a) / sr, 3), "words": words}
    (timings / f"{id_}.json").write_text(json.dumps(m))
    print(id_, m["dur"], " ".join(f"{t}@{s}" for t, s, _ in words), flush=True)
