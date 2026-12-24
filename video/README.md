# Project videos

Made with [HyperFrames](https://hyperframes.heygen.com): each scene is an HTML page with a paused timeline, rendered frame by frame to MP4.

| Path | What it is |
|---|---|
| `compositions/` | One file per scene: hook, dilemma, reveal, machine, proof, close |
| `audio/script.json` | The narration |
| `audio/timing.json` | When each line starts, and the total length |
| `audio/voice.py` | Speaks the script with Kokoro on this machine, and times each word |
| `audio/score.py` | Makes the music and effects in code, and levels the voice |
| `build_index.py` | Assembles `index.html` from the timings |

## Rebuild

```bash
npm install
source env.sh
uv venv .venv-audio --python 3.12
uv pip install --python .venv-audio/bin/python kokoro-onnx soundfile faster-whisper scipy
hyperframes tts "Testing." -o /tmp/test.wav   # downloads the voice model once; set HYPERFRAMES_PYTHON to the venv's python
.venv-audio/bin/python audio/voice.py         # only if the script changed
.venv-audio/bin/python audio/score.py
python3 build_index.py
hyperframes check
hyperframes render -o renders/problem-solution.mp4 -q delivery
```

Scene times are local to each file, so if you move a voice line in `timing.json`, move the matching animation too. The fonts are the ones the app uses on macOS (Iowan Old Style, Avenir Next); other systems fall back to EB Garamond and Nunito.
