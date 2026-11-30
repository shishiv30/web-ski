# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["opencv-python-headless", "numpy", "pillow"]
# ///
"""
Opening sequence: a screen recording (e.g. of the analyzer page playing the run) → seamless switch into the final video.

  uv run pipeline/intro.py FINAL.mp4 --rec screen.mov measure
        finds where the video sits in the recording (scale + shift) and the time offset recording ↔ video,
        prints the render command with those numbers
  uv run pipeline/intro.py FINAL.mp4 --rec screen.mov render [--offset D --scale S --shift X,Y]
        [--cut T] [--glide 1.0] [--xfade 0.27] [--from 38 --to 42] [--out FINAL_intro.mp4]
        (without --offset/--scale/--shift it measures first)

The recording must show the video playing in real time somewhere on screen: rec_t = video_t + D, and a video pixel p
appears at S·p + (X, Y) in the recording. Output timeline = recording timeline. The recording is shown scaled so its
video area has the final's size, centred, until the cut; over --glide seconds it moves to the exact alignment with the
final, then the final fades in underneath over --xfade seconds (short: screen recordings are often 15 fps).
Sound: the final's own track, delayed by D (the recording's sound is not used). Add music afterwards with mix.py.
"""
import argparse, math, re, subprocess, sys
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from skiviz import probe, HWDEC, HEVC

MW_SMALL, RW_SMALL = 480, 960          # analysis widths: final, recording


def gray_frames(path, width, every=1, dur=None):
    """Every `every`-th frame in grey, scaled to `width` → (array n×h×w, presentation times in s).
    Times are the stream's own timestamps (as ffmpeg's filters see them), read with showinfo."""
    info = probe(path); w = width; h = round(info["height"] * w / info["width"]) // 2 * 2
    vf = (f"select=not(mod(n\\,{every}))," if every > 1 else "") + f"showinfo,scale={w}:{h}:flags=area,format=gray"
    cmd = ["ffmpeg", "-v", "info", "-nostats", *HWDEC, "-i", str(path), *(["-t", f"{dur:.3f}"] if dur else []),
           "-an", "-vf", vf, "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode: raise SystemExit(f"ffmpeg could not decode {path}")
    ts = [float(x) for x in re.findall(r"pts_time:\s*([-\d.]+)", p.stderr.decode(errors="ignore"))]
    a = np.frombuffer(p.stdout, np.uint8); n = min(a.size // (w * h), len(ts))
    return a[:n * w * h].reshape(n, h, w), np.array(ts[:n])


def measure(final, rec, verbose=True):
    """→ dict(offset D s, scale S, shift (X, Y)) in full-resolution pixels, plus a match quality."""
    fi, ri = probe(final), probe(rec)
    ffps = fi["fps_n"] / fi["fps_d"]
    rec_g, rec_t = gray_frames(rec, RW_SMALL, every=max(1, round(ri["fps_n"] / ri["fps_d"] / 2)))   # ~2 per second
    fin_g, fin_t = gray_frames(final, MW_SMALL, dur=ri["duration"] + 5)
    fin_t = fin_t - fin_t[0] if len(fin_t) else fin_t          # the render starts the final at its first frame
    if len(fin_g) == 0 or len(rec_g) == 0: raise SystemExit("could not decode the final or the recording")
    m, r = MW_SMALL / fi["width"], RW_SMALL / ri["width"]
    clahe = cv2.createCLAHE(2.0, (8, 8)); orb = cv2.ORB_create(4000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def feats(img):
        k, d = orb.detectAndCompute(clahe.apply(img), None); return k, d
    fin_idx = list(range(0, len(fin_g), 10)); fin_f = {i: feats(fin_g[i]) for i in fin_idx}
    # geometry: the recording frame / final frame pair with the most RANSAC inliers (similarity transform)
    best = (0, None, None, None)
    for j in range(len(rec_g) // 3, len(rec_g), max(1, len(rec_g) // 12)):
        kr, dr = feats(rec_g[j])
        if dr is None: continue
        for i in fin_idx:
            kf, df = fin_f[i]
            if df is None: continue
            mt = bf.match(df, dr)
            if len(mt) < 12: continue
            src = np.float32([kf[x.queryIdx].pt for x in mt]); dst = np.float32([kr[x.trainIdx].pt for x in mt])
            A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
            if A is not None and inl is not None and inl.sum() > best[0]: best = (int(inl.sum()), A, j, i)
    if best[1] is None or best[0] < 20:
        raise SystemExit("the final video was not found in the recording (too few feature matches)")
    def similarity(A):
        if abs(math.atan2(A[1, 0], A[0, 0])) > 0.02: print("  warning: the video looks rotated in the recording", file=sys.stderr)
        a = math.hypot(A[0, 0], A[1, 0]); return np.float32([[a, 0, A[0, 2]], [0, a, A[1, 2]]])   # scale + shift only

    hh, ww = rec_g.shape[1:]
    D = rec_t[best[2]] - fin_t[best[3]]                             # first guess from the geometry pair
    A = similarity(best[1]); offs = []
    rec_js = [j for j in range(len(rec_g)) if rec_t[j] - D >= 0 and round((rec_t[j] - D) * ffps) < len(fin_g)]
    rec_js = rec_js[::max(1, len(rec_js) // 10)]
    for it in range(3):                                             # time ↔ geometry, alternately
        mask = cv2.warpAffine(np.full(fin_g.shape[1:], 255, np.uint8), A, (ww, hh)) > 0
        offs, pairs = [], []
        for j in rec_js:
            c = round((rec_t[j] - D) * ffps); w = round((1.5 if it == 0 else 0.3) * ffps)
            lo, hi = max(0, c - w), min(len(fin_g), c + w + 1)
            if hi <= lo: continue
            rj = rec_g[j].astype(np.int16)
            errs = [np.abs(cv2.warpAffine(fin_g[i], A, (ww, hh)).astype(np.int16) - rj)[mask].mean() for i in range(lo, hi)]
            k = int(np.argmin(errs)); offs.append((rec_t[j] - fin_t[lo + k], errs[k])); pairs.append((j, lo + k))
        if not offs: raise SystemExit("could not match the recording to the final in time")
        D = float(np.median([o for o, _ in offs]))
        good = [p for p, (o, _) in zip(pairs, offs) if abs(o - D) < 0.1]
        src, dst = [], []                                           # pooled feature matches of the time-matched pairs
        for j, i in good:
            kf, df = feats(fin_g[i]); kr, dr = feats(rec_g[j])
            if df is None or dr is None: continue
            for x in bf.match(df, dr): src.append(kf[x.queryIdx].pt); dst.append(kr[x.trainIdx].pt)
        if len(src) >= 12:
            A2, inl = cv2.estimateAffinePartial2D(np.float32(src), np.float32(dst), method=cv2.RANSAC, ransacReprojThreshold=2.0)
            if A2 is not None: A = similarity(A2); best = (int(inl.sum()),) + best[1:]
    # sub-pixel polish: intensity alignment (ECC) on the time-matched pairs
    ecc = []
    fh, fw = fin_g.shape[1:]
    for j, i in good[:5]:            # recording pulled into final coordinates, then the small residual warp W found by ECC
        R = cv2.warpAffine(rec_g[j], A, (fw, fh), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)      # R(x) = rec(A·x)
        vis = cv2.warpAffine(np.full((hh, ww), 255, np.uint8), A, (fw, fh), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST)
        vis = cv2.erode(vis, np.ones((7, 7), np.uint8))            # final pixels that are on screen in the recording
        try:
            _, W = cv2.findTransformECC(fin_g[i].astype(np.float32), R.astype(np.float32), np.eye(2, 3, dtype=np.float32),
                                        cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6), vis, 5)
            ecc.append(similarity((np.vstack([A, [0, 0, 1]]) @ np.vstack([W, [0, 0, 1]]))[:2]))   # rec(A·W·x) ≈ final(x)
        except cv2.error: pass
    if ecc: A = np.median(np.stack(ecc), axis=0).astype(np.float32)
    err = float(np.median([e for _, e in offs]))
    S = float(A[0, 0]) * m / r; X, Y = float(A[0, 2]) / r, float(A[1, 2]) / r
    res = dict(offset=D, scale=S, shift=(X, Y), inliers=best[0], error=err)
    if verbose:
        print(f"video in recording: scale {S:.4f}, shift {X:.1f},{Y:.1f} px ({best[0]} feature inliers, {len(ecc)} ECC refinements)")
        print(f"time offset: rec_t = video_t + {D:.3f} s   (match error {err:.1f} grey levels; "
              f"spread {np.ptp([o for o, _ in offs]) * 1000:.0f} ms over {len(offs)} frames)")
    return res


def even(v): return int(round(v / 2)) * 2


def render(a, final, rec, D, S, X, Y):
    fi, ri = probe(final), probe(rec)
    fn, fd = fi["fps_n"], fi["fps_d"]; fps = fn / fd
    OW, OH = (tuple(int(v) for v in a.size.lower().split("x")) if a.size else (fi["width"], fi["height"]))
    k = OW / fi["width"]                                            # final px → output px
    K = k / S                                                       # recording px → output px
    RW, RH = even(ri["width"] * K), even(ri["height"] * K)
    xa, ya = X * K, Y * K                                           # final's top-left in the scaled recording
    PX = even(max(0, -xa, xa + OW - RW, (OW - RW) / 2) + 4); PY = even(max(0, -ya, ya + OH - RH, (OH - RH) / 2) + 4)
    XA, YA = PX + xa, PY + ya                                       # crop at exact alignment
    XF, YF = PX + (RW - OW) / 2, PY + (RH - OH) / 2                 # crop centred (before the glide)
    cut = a.cut if a.cut is not None else max(0.0, ri["duration"] - D - 0.2)   # final time of the switch
    tcut = cut + D; T0 = tcut - a.xfade - a.glide; T1 = tcut - a.xfade
    if T0 < 0 or tcut > ri["duration"] + 0.01:
        raise SystemExit(f"switch at {tcut:.2f} s of the recording is outside it (length {ri['duration']:.2f} s); pick another --cut")
    ease = f"(st(0,clip((t-{T0:.4f})/{max(a.glide, 1e-3):.4f},0,1))*0+ld(0)*ld(0)*(3-2*ld(0)))"   # smoothstep
    cx, cy = f"{XF:.2f}+({XA - XF:.2f})*{ease}", f"{YF:.2f}+({YA - YF:.2f})*{ease}"
    dfr = round(D * fps)
    lead = f"tpad=start={dfr}:color=black" if dfr >= 0 else f"trim=start_frame={-dfr},setpts=PTS-STARTPTS"
    aled = f"adelay={D * 1000:.0f}:all=1" if D >= 0 else f"atrim=start={-D:.4f},asetpts=PTS-STARTPTS"
    scale_m = "" if k == 1 else f"scale={OW}:{OH}:flags=lanczos,"
    fc = (f"[0:v]fps={fn}/{fd},format=rgba,scale={RW}:{RH}:flags=lanczos,pad={RW + 2 * PX}:{RH + 2 * PY}:{PX}:{PY}:color=black@0,"
          f"crop={OW}:{OH}:'{cx}':'{cy}',trim=0:{tcut:.4f},fade=t=out:st={T1:.4f}:d={a.xfade}:alpha=1,setpts=PTS-STARTPTS[w];"
          f"[1:v]setpts=PTS-STARTPTS,{scale_m}{lead}[m];"
          f"[m][w]overlay=eof_action=pass:format=auto,format=yuv420p[v];"
          f"[1:a]asetpts=PTS-STARTPTS,afade=t=in:d=0.3,{aled}[a]")
    if a.t0 is not None or a.t1 is not None:
        t0 = a.t0 or 0.0; t1 = a.t1 if a.t1 is not None else 1e9
        fc = fc.replace("format=yuv420p[v]", f"format=yuv420p,trim={t0}:{t1},setpts=PTS-STARTPTS[v]")
        fc = fc.replace("[a]", "[a0]") + f";[a0]atrim={t0}:{t1},asetpts=PTS-STARTPTS[a]"
    out = Path(a.out).expanduser() if a.out else final.with_name(final.stem + ("_intro_test" if a.t0 is not None or a.t1 is not None else "_intro") + ".mp4")
    tmp = out.with_suffix(".part.mp4")
    cmd = ["nice", "-n", "10", "ffmpeg", "-v", "error", "-stats", "-y", "-i", str(rec), *HWDEC, "-i", str(final),
           "-filter_complex", fc, "-map", "[v]", "-map", "[a]", *HEVC, "-b:v", a.bitrate,
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
           "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(tmp)]
    print(f"switch at final {cut:.3f} s = output {tcut:.3f} s · glide {T0:.2f}–{T1:.2f} s · crossfade {T1:.2f}–{tcut:.2f} s · D {D:.3f} s")
    subprocess.run(cmd, check=True); tmp.rename(out); print(f"[intro] → {out}")


def main():
    ap = argparse.ArgumentParser(description="Screen-recording intro that turns seamlessly into the final video.")
    ap.add_argument("final"); ap.add_argument("cmd", choices=["measure", "render"])
    ap.add_argument("--rec", required=True, help="screen recording that shows the final (or its source) playing")
    ap.add_argument("--offset", type=float, help="D in rec_t = video_t + D (s)")
    ap.add_argument("--scale", type=float, help="video px → recording px"); ap.add_argument("--shift", help="X,Y of the video's top-left in the recording (px)")
    ap.add_argument("--cut", type=float, help="final-video time (s) where the final takes over (default: end of the recording)")
    ap.add_argument("--glide", type=float, default=1.0); ap.add_argument("--xfade", type=float, default=0.27)
    ap.add_argument("--from", dest="t0", type=float); ap.add_argument("--to", dest="t1", type=float)
    ap.add_argument("--size", help="output WxH (default: the final's size)")
    ap.add_argument("--bitrate", default="60M"); ap.add_argument("--out")
    a = ap.parse_args()
    final, rec = Path(a.final).expanduser().resolve(), Path(a.rec).expanduser().resolve()
    given = [a.offset is not None, a.scale is not None, a.shift is not None]
    if a.cmd == "measure" or not all(given):
        if any(given) and not all(given): raise SystemExit("give all of --offset, --scale and --shift, or none (then they are measured)")
        r = measure(final, rec)
        X, Y = r["shift"]
        print(f"\nuv run pipeline/intro.py {a.final} render --rec {a.rec} --offset {r['offset']:.4f} --scale {r['scale']:.5f} --shift {X:.1f},{Y:.1f}")
        if a.cmd == "measure": return
        D, S = r["offset"], r["scale"]
    else:
        D, S = a.offset, a.scale; X, Y = (float(v) for v in a.shift.split(","))
    render(a, final, rec, D, S, X, Y)


if __name__ == "__main__":
    main()
