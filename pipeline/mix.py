# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = []
# ///
"""
Music onto any finished video (e.g. the output of intro.py or edit.py; composite.py --bgm does the same in one pass).

  uv run pipeline/mix.py VIDEO --bgm music.mp3 [--bgm-vol 0.5 --cam-vol 0.5] [--from 14] [--fade 3] [--out OUT.mp4]

While the music plays the camera sound is at --cam-vol; it ramps back to 100 % around the music's end.
--from cuts the start of the video (the music starts at that point). --fade fades picture + sound out at the end.
The picture is copied untouched unless --from or --fade needs a re-encode (HEVC, hardware where available).
"""
import argparse, platform, subprocess
from pathlib import Path

MAC = platform.system() == "Darwin"                 # same choices as skiviz.py, without its drawing dependencies
HWDEC = ["-hwaccel", "videotoolbox"] if MAC else []
HEVC = ["-c:v", "hevc_videotoolbox", "-tag:v", "hvc1"] if MAC else ["-c:v", "libx265", "-preset", "medium", "-tag:v", "hvc1"]


def dur(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)], capture_output=True, text=True)
    return float(r.stdout.strip() or 0)


def main():
    ap = argparse.ArgumentParser(description="Mix music with a video's own sound.")
    ap.add_argument("video"); ap.add_argument("--bgm", required=True)
    ap.add_argument("--bgm-vol", type=float, default=0.5); ap.add_argument("--cam-vol", type=float, default=0.5)
    ap.add_argument("--from", dest="t0", type=float, default=0.0); ap.add_argument("--fade", type=float, default=0)
    ap.add_argument("--bitrate", default="60M"); ap.add_argument("--out")
    a = ap.parse_args()
    src, bgm = Path(a.video).expanduser().resolve(), Path(a.bgm).expanduser().resolve()
    D = dur(src) - a.t0; bl = dur(bgm); b0, b1 = bl - 1.0, bl + 0.5
    cv, bv = a.cam_vol, a.bgm_vol
    fade_a = f",afade=t=out:st={D - a.fade:.3f}:d={a.fade}" if a.fade else ""
    fc = (f"[0:a]asetpts=PTS-STARTPTS,volume='if(lt(t,{b0:.3f}),{cv},if(lt(t,{b1:.3f}),{cv}+{1 - cv}*(t-{b0:.3f})/{b1 - b0:.3f},1))':eval=frame[cam];"
          f"[1:a]aresample=48000,volume={bv},apad[bgm];"
          f"[cam][bgm]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.97{fade_a}[a]")
    reencode = a.t0 > 0 or a.fade > 0
    if a.fade: fc = f"[0:v]setpts=PTS-STARTPTS,fade=t=out:st={D - a.fade:.3f}:d={a.fade}[v];" + fc
    vmap = ["-map", "[v]"] if a.fade else ["-map", "0:v"]
    vcodec = ([*HEVC, "-b:v", a.bitrate, "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
              if reencode else ["-c:v", "copy"])
    out = Path(a.out).expanduser() if a.out else src.with_name(src.stem + "_bgm.mp4")
    tmp = out.with_suffix(".part.mp4")
    ss = ["-ss", f"{a.t0:.3f}"] if a.t0 else []
    cmd = ["nice", "-n", "10", "ffmpeg", "-v", "error", "-stats", "-y", *(HWDEC if reencode else []), *ss, "-i", str(src), "-i", str(bgm),
           "-filter_complex", fc, *vmap, "-map", "[a]", *vcodec, "-c:a", "aac", "-b:a", "256k", "-ar", "48000",
           "-t", f"{D:.3f}", "-movflags", "+faststart", str(tmp)]
    print(f"video {D:.2f} s from {a.t0:g} s · music {bl:.2f} s at {bv:g}, camera {cv:g} → 1 after the music")
    subprocess.run(cmd, check=True); tmp.rename(out); print(f"[mix] → {out}")


if __name__ == "__main__":
    main()
