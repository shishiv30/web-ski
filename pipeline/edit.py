# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["opencv-python-headless", "numpy", "pillow"]
# ///
"""
Optional beat-synced highlight edit: the run cut to music, a virtual camera that follows the skier (crop + zoom from the
high-resolution source), slow-motion highlights on the most leaned-over moments, telemetry overlay burned in.
For a straight full-length video with the overlay use overlay.py + composite.py instead.

  uv run pipeline/beats.py music.mp3                          once → music.beats.json
  uv run pipeline/edit.py VIDEO --music music.mp3 plan        print the shot list (→ VIDEO_edl.json)
  uv run pipeline/edit.py VIDEO --music music.mp3 render [130 160]   → VIDEO_edit.mp4 (or _preview for a range of the output)
  options: --meta VIDEO.json · --length 230 (cut the music) · --lang zh · --title "Main title" "Subtitle {peak:.0f} km/h · {km:.1f} km"
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import skiviz as mf

ap = argparse.ArgumentParser(description="Beat-synced edit with telemetry overlay.")
ap.add_argument("video"); ap.add_argument("cmd", choices=["plan", "render"]); ap.add_argument("range", nargs="*", help="render: from to (s of the output)")
ap.add_argument("--meta"); ap.add_argument("--music", required=True); ap.add_argument("--beats")
ap.add_argument("--lang", default="en"); ap.add_argument("--title", nargs=2, metavar=("MAIN", "SUB"))
ap.add_argument("--size", help="output WxH (default: source size, max 3840 wide)")
ap.add_argument("--length", type=float, help="cut the music to this many seconds (when the run is shorter than the song)")
a = ap.parse_args()
mf.LANG = a.lang
if a.title: mf.TITLE_TEXT = tuple(a.title)
mf.MUSIC_LEN = a.length
mf.configure(video=a.video, meta=a.meta, music=a.music, beats=a.beats,
             size=tuple(int(v) for v in a.size.lower().split("x")) if a.size else None)
if not mf.BEATS.exists(): raise SystemExit(f"{mf.BEATS} not found → uv run pipeline/beats.py {a.music}")
if a.cmd == "plan":
    edl, _, _ = mf.plan()
    names = ["quiet", "build", "verse", "climax"]
    for s in edl["shots"]:
        print(f"{s['out_t0']:6.1f}-{s['out_t1']:6.1f}  {names[s['level']]:<6}  src {s['src_t0']:7.2f} +{s['src_len']:5.2f}s "
              f"{'★ ramp' if s['hero'] else '      '} {','.join(s['fx'])}")
    print(len(edl["shots"]), "shots")
else:
    mf.render(*(a.range[:2]))
