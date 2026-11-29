# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["opencv-python-headless", "numpy", "pillow"]
# ///
"""
Lay the overlay layer (overlay.py) over the original video in one ffmpeg pass → final video.

  uv run pipeline/composite.py VIDEO [--meta VIDEO.json] [--lang zh] [--panel]
        [--base graded.mp4]                     picture underneath (default: the source video itself)
        [--bgm music.mp3 --bgm-vol 0.5 --cam-vol 0.5]   mix music with the camera sound (camera back to 100 % after the music ends)
        [--from 130 --to 160] [--preview 1280x720]       quick check clip
        [--fade 3] [--bitrate 45M] [--out final.mp4]

Picture: hardware decode where available (VideoToolbox on macOS), scaled only if the output size differs from the
source, overlay composited, HEVC encode. Sound: the camera's own track, untouched unless --bgm is given.
Every overlay chunk for the range must exist and be up to date (run overlay.py first; it tells you what is missing).
"""
import argparse, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skiviz as mf
import overlay as ov


def probe_dur(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)], capture_output=True, text=True)
    return float(r.stdout.strip() or 0)


def main():
    ap = argparse.ArgumentParser(description="Composite the overlay layer onto the video.")
    ap.add_argument("video"); ap.add_argument("--meta"); ap.add_argument("--lang", default="en")
    ap.add_argument("--panel", action="store_true", help="dashboard-only layer (placed at the dashboard position)")
    ap.add_argument("--size", help="output WxH (must match the overlay; default: source size, max 3840 wide)")
    ap.add_argument("--overlay-dir", dest="out_dir", help="overlay chunk folder (default: as overlay.py)")
    ap.add_argument("--base", help="video underneath (e.g. a colour-graded master); default: the source")
    ap.add_argument("--bgm"); ap.add_argument("--bgm-vol", type=float, default=0.5); ap.add_argument("--cam-vol", type=float, default=0.5)
    ap.add_argument("--from", dest="t0", type=float); ap.add_argument("--to", dest="t1", type=float)
    ap.add_argument("--preview", help="scale the result to WxH (e.g. 1280x720) for a fast check")
    ap.add_argument("--fade", type=float, default=0, help="fade picture + sound out over the last N seconds")
    ap.add_argument("--bitrate", default="45M"); ap.add_argument("--out")
    a = ap.parse_args()
    mf.LANG = a.lang
    mf.configure(video=a.video, meta=a.meta, size=tuple(int(v) for v in a.size.lower().split("x")) if a.size else None)
    N = mf.probe(mf.VIDEO)["frames"]; full = N / mf.FPS
    t0 = a.t0 or 0.0; t1 = min(full, a.t1) if a.t1 else full; dur = t1 - t0
    F0, F1 = round(t0 * mf.FPS), min(N, round(t1 * mf.FPS))
    d = ov.out_dir(a)
    chunks = ov.chunk_list(d, a.panel)
    need = [c for c in chunks if not (c[2] <= F0 or c[1] >= F1)]
    miss = [c[3].name for c in need if not c[4]]
    if miss:
        rng = f" --from {t0:g} --to {t1:g}" if (a.t0 or a.t1) else ""
        raise SystemExit(f"{len(miss)} overlay chunk(s) missing or out of date → uv run pipeline/overlay.py {a.video} --lang {a.lang}"
                         f"{' --panel' if a.panel else ''}{rng}")
    lst = d / "list.txt"; lst.write_text("".join(f"file '{c[3].name}'\n" for c in need))
    ov_ss = t0 - need[0][1] / mf.FPS                 # the list starts at the first needed chunk
    base = Path(a.base).expanduser() if a.base else mf.VIDEO
    ss = ["-ss", f"{t0:.4f}"] if t0 else []
    src_size = (mf.SRC_W, mf.SRC_H) if base == mf.VIDEO else None
    scale = "" if src_size == (mf.OW, mf.OH) else f"scale={mf.OW}:{mf.OH}:flags=lanczos,"
    if a.panel: dash = mf.Dash(mf.Run()); pos = f"x={dash.x}:y={dash.y}:"
    else: pos = ""
    fade_v = f",fade=t=out:st={dur - a.fade:.3f}:d={a.fade}" if a.fade else ""
    prev = f",scale={a.preview.replace('x', ':')}:flags=bicubic" if a.preview else ""
    fc = (f"[0:v]{scale}setpts=PTS-STARTPTS[bg];[1:v]setpts=PTS-STARTPTS[ov];"
          f"[bg][ov]overlay={pos}format=auto:eof_action=pass{fade_v}{prev},format=yuv420p[v]")
    inputs = [*mf.HWDEC, *ss, "-i", str(base), *(["-ss", f"{ov_ss:.4f}"] if ov_ss > 0 else []), "-f", "concat", "-safe", "0", "-i", str(lst), *ss, "-i", str(mf.VIDEO)]
    fade_a = f",afade=t=out:st={dur - a.fade:.3f}:d={a.fade}" if a.fade else ""
    if a.bgm:
        bl = probe_dur(a.bgm); b0, b1 = bl - 1.0 - t0, bl + 0.5 - t0        # camera ramps back to 100 % around the music's end
        cv, bv = a.cam_vol, a.bgm_vol
        inputs += ["-i", str(Path(a.bgm).expanduser())]
        fc += (f";[2:a]asetpts=PTS-STARTPTS,volume='if(lt(t,{b0:.3f}),{cv},if(lt(t,{b1:.3f}),{cv}+{1 - cv}*(t-({b0:.3f}))/{b1 - b0:.3f},1))':eval=frame[cam];"
               f"[3:a]atrim=start={t0:.3f},asetpts=PTS-STARTPTS,aresample=48000,volume={bv},apad[bgm];"
               f"[cam][bgm]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.97{fade_a}[a]")
        amap, acodec = ["-map", "[a]"], ["-c:a", "aac", "-b:a", "256k", "-ar", "48000"]
    elif a.fade:
        fc += f";[2:a]asetpts=PTS-STARTPTS{fade_a}[a]"; amap, acodec = ["-map", "[a]"], ["-c:a", "aac", "-b:a", "256k"]
    else:
        amap, acodec = ["-map", "2:a?"], ["-c:a", "copy"]
    sfx = "" if a.lang == "en" else f"_{a.lang}"
    out = Path(a.out).expanduser() if a.out else mf.OUT / f"{mf.VIDEO.stem}_final{sfx}{'_panel' if a.panel else ''}{'_bgm' if a.bgm else ''}{'_preview' if (a.preview or a.t0 or a.t1) else ''}.mp4"
    tmp = out.with_suffix(".part.mp4")
    cmd = ["nice", "-n", "10", "ffmpeg", "-v", "error", "-stats", "-y", *inputs, "-filter_complex", fc, "-map", "[v]", *amap,
           *mf.HEVC, "-b:v", "8M" if a.preview else a.bitrate, "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
           *acodec, "-t", f"{dur:.3f}", "-movflags", "+faststart", str(tmp)]
    subprocess.run(cmd, check=True); tmp.rename(out); print(f"[composite] → {out}")


if __name__ == "__main__":
    main()
