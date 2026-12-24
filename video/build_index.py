"""Write index.html from audio/timing.json, so scene, voice and sound times live in one place."""
import json, pathlib
here = pathlib.Path(__file__).parent
t = json.loads((here / "audio/timing.json").read_text())
# A scene runs a little past the next one's start, so the next can wipe over it.
scenes = [("hook", 0, 8.4), ("dilemma", 8.4, 12.5), ("reveal", 20.2, 8.2), ("machine", 28.4, 41.4), ("proof", 69.3, 18.2), ("close", 87.0, t["total"] - 87.0)]
hosts = "\n".join(f'      <div id="{n}" data-composition-id="{n}" data-composition-src="compositions/{n}.html" data-start="{s}" data-duration="{round(d, 2)}" data-track-index="{i % 2}" data-track-kind="graphics" data-width="1920" data-height="1080"></div>' for i, (n, s, d) in enumerate(scenes))
dur = {k: json.loads((here / f"audio/words/{k}.json").read_text())["dur"] for k in t["voice"]}
voice = "\n".join(f'      <audio id="vo-{k}" class="clip" src="assets/voice/{k}.wav" data-start="{s}" data-duration="{dur[k]}" data-track-index="2" data-volume="1"></audio>' for k, s in t["voice"].items())
(here / "index.html").write_text(f'''<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=1920, height=1080" />
    <title>AI support agent with human approval: problem and solution</title>
    <script src="https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"></script>
    <style>
      /* The product's own faces, installed on macOS. Elsewhere the fallbacks are used. */
      @font-face {{ font-family: "Iowan"; font-weight: 700; src: local("IowanOldStyle-Bold"), local("Iowan Old Style Bold"); }}
      @font-face {{ font-family: "Iowan"; font-weight: 700; font-style: italic; src: local("IowanOldStyle-BoldItalic"), local("Iowan Old Style Bold Italic"); }}
      @font-face {{ font-family: "Avenir N"; font-weight: 500; src: local("AvenirNext-Medium"), local("Avenir Next Medium"); }}
      @font-face {{ font-family: "Avenir N"; font-weight: 600; src: local("AvenirNext-DemiBold"), local("Avenir Next Demi Bold"); }}
      @font-face {{ font-family: "Avenir N"; font-weight: 700; src: local("AvenirNext-Bold"), local("Avenir Next Bold"); }}
      * {{ margin: 0; padding: 0; box-sizing: border-box; }}
      html, body {{ width: 1920px; height: 1080px; overflow: hidden; background: #16130f; }}
    </style>
  </head>
  <body>
    <div id="main" data-composition-id="main" data-start="0" data-duration="{t["total"]}" data-width="1920" data-height="1080">
{hosts}
{voice}
      <audio id="music" class="clip" src="assets/music.wav" data-start="0" data-duration="{t["total"]}" data-track-index="3" data-volume="1"></audio>
      <audio id="sfx" class="clip" src="assets/sfx.wav" data-start="0" data-duration="{t["total"]}" data-track-index="4" data-volume="1"></audio>
    </div>
    <script>
      window.__timelines = window.__timelines || {{}};
      window.__timelines["main"] = gsap.timeline({{ paused: true }});
    </script>
  </body>
</html>
''')
