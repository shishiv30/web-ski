# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["opencv-python-headless", "numpy", "pillow"]
# ///
"""
Optional colour grade for snow footage (same length and timing as the source; no crop, no effects).

  uv run pipeline/grade.py VIDEO scan                 lighting scan → VIDEO.light.json (needed by still / render)
  uv run pipeline/grade.py VIDEO still 50 260 320     before / after stills → VIDEO_grade_parts/
  uv run pipeline/grade.py VIDEO render               graded master → VIDEO_graded.mp4 (resumable 60 s parts)
  then:  uv run pipeline/composite.py VIDEO --base VIDEO_graded.mp4

From the per-second snow white point:
  white balance  partial removal of the cast so snow reads neutral (shade keeps a slight cool tone)
  exposure       snow brought towards a common level, soft highlight shoulder so nothing clips
  smoothing      gains Gaussian-smoothed over time (σ 1.5 s) so changes glide instead of jumping
then the same mild contrast / saturation for the whole run. Audio is not touched (composite.py adds it).
"""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from skiviz import probe, default_size, HWDEC, HEVC
# ---- set by setup() from the video ----
SRC = OUT = PARTS = LIGHT = None
FPS_N, FPS_D, FPS, N, OW, OH = 30000, 1001, 30000 / 1001, 0, 3840, 2160


def setup(video, out=None, size=None):
    global SRC, OUT, PARTS, LIGHT, FPS_N, FPS_D, FPS, N, OW, OH
    SRC = Path(video).expanduser().resolve(); p = probe(SRC)
    FPS_N, FPS_D, N = p["fps_n"], p["fps_d"], p["frames"]; FPS = FPS_N / FPS_D
    OW, OH = size or default_size(p["width"], p["height"])
    OUT = Path(out).expanduser() if out else SRC.with_name(f"{SRC.stem}_graded.mp4")
    PARTS = SRC.with_name(f"{SRC.stem}_grade_parts"); LIGHT = SRC.with_suffix(".light.json")


def scan():
    """Lighting scan, 1 sample per second → VIDEO.light.json (per second: luma, snow white point, cast, clipping; sun/shade segments)."""
    W, H = 320, 180
    p = subprocess.Popen(["nice", "-n", "10", "ffmpeg", "-v", "error", *HWDEC, "-i", str(SRC), "-an",
                          "-vf", f"fps=1,scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    rows = []
    while True:
        raw = p.stdout.read(W * H * 3)
        if len(raw) < W * H * 3: break
        im = np.frombuffer(raw, np.uint8).reshape(H, W, 3).astype(np.float32)
        y = (0.114 * im[..., 0] + 0.587 * im[..., 1] + 0.299 * im[..., 2])
        low = im[H // 3:]; ly = y[H // 3:]
        snow = low[ly >= np.percentile(ly, 75)].reshape(-1, 3).mean(0)
        b, g, r = snow
        rows.append(dict(t=len(rows), luma=round(float(y.mean()), 1), snow=round(float(snow.mean()), 1),
                         cast_br=round(float(b - r), 1), cast_g=round(float(g - (r + b) / 2), 1),
                         clip=round(float((y > 250).mean() * 100), 2)))
    p.wait()
    # segment: break where the 5 s smoothed snow brightness or cast moves by more than a threshold from the segment start
    L = np.array([r["snow"] for r in rows]); C = np.array([r["cast_br"] for r in rows])
    k = np.ones(5) / 5
    Ls, Cs = np.convolve(np.pad(L, 2, mode="edge"), k, "valid"), np.convolve(np.pad(C, 2, mode="edge"), k, "valid")
    segs, s0 = [], 0
    for t in range(1, len(rows)):
        if (abs(Ls[t] - Ls[s0]) > 18 or abs(Cs[t] - Cs[s0]) > 10) and t - s0 >= 8:
            segs.append((s0, t)); s0 = t
    segs.append((s0, len(rows)))
    out = dict(src=str(SRC), per_second=rows,
               segments=[dict(t0=a, t1=b, snow=round(float(L[a:b].mean()), 1), cast_br=round(float(C[a:b].mean()), 1),
                              luma=round(float(np.mean([r["luma"] for r in rows[a:b]])), 1)) for a, b in segs])
    LIGHT.write_text(json.dumps(out, indent=1))
    for s in out["segments"]:
        print(f"{s['t0']:4d}-{s['t1']:4d}s  snow {s['snow']:6.1f}  luma {s['luma']:6.1f}  cast b-r {s['cast_br']:+6.1f}")
    print(len(rows), "s scanned")
    print("→", LIGHT)



WB_AMOUNT = 0.5          # share of the colour cast removed (more turns sunlit parts orange)
SNOW_TARGET = 198.0      # common snow level (sunny parts already sit here)
EXP_AMOUNT = 0.8
KNEE = 0.80              # highlight shoulder starts here (0..1)
CONTRAST = 1.04
SAT = 1.06
CHUNK = 1800             # frames per resumable part (~60 s)


def snow_bgr(r):
    s3 = 3 * r["snow"]; rb = (s3 - r["cast_g"]) / 1.5; g = s3 - rb
    return np.array([(rb + r["cast_br"]) / 2, g, (rb - r["cast_br"]) / 2])


def gains():
    """Per-frame BGR gains, shape (N, 3)."""
    rows = json.loads(LIGHT.read_text())["per_second"]
    G = []
    for r in rows:
        c = np.maximum(snow_bgr(r), 20)
        wb = 1 + (c.mean() / c - 1) * WB_AMOUNT
        lvl = float((c * wb).mean())
        ex = 1 + (SNOW_TARGET / lvl - 1) * EXP_AMOUNT
        G.append(np.clip(wb * np.clip(ex, 0.9, 1.3), 0.75, 1.5))
    G = np.array(G)
    # Gaussian smoothing over time (σ = 1.5 samples = 1.5 s), edge-padded
    sig = 1.5; rad = int(sig * 3); w = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sig) ** 2); w /= w.sum()
    Gs = np.stack([np.convolve(np.pad(G[:, k], rad, mode="edge"), w, "valid") for k in range(3)], 1)
    ts = np.arange(len(rows)) + 0.5                       # sample k covers second k (frame taken at its start by fps=1 → ~k+0.5)
    tf = np.arange(N) / FPS
    return np.stack([np.interp(tf, ts, Gs[:, k]) for k in range(3)], 1)


_x = np.arange(256, dtype=np.float32) / 255


def lut(g):
    """One 256×1×3 LUT: gain → soft shoulder → contrast around mid-grey."""
    ch = []
    for k in range(3):
        u = _x * g[k]
        hi = u > KNEE
        u = np.where(hi, KNEE + (1 - KNEE) * np.tanh((u - KNEE) / (1 - KNEE)), u)
        u = (u - 0.5) * CONTRAST + 0.5
        ch.append(np.clip(u * 255 + 0.5, 0, 255))
    return np.stack(ch, 1).astype(np.uint8).reshape(256, 1, 3)


def saturate(img):
    if abs(SAT - 1) < 1e-3: return img
    gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(img, SAT, gray, 1 - SAT, 0)


def grade_frame(img, g): return saturate(cv2.LUT(img, lut(g)))


def decoder(f0, n, w=None, h=None):
    w, h = w or OW, h or OH
    return subprocess.Popen(["nice", "-n", "10", "ffmpeg", "-v", "error", *HWDEC, "-ss", f"{f0 / FPS:.4f}", "-i", str(SRC),
                             "-frames:v", str(n), "-an", "-sn", "-dn", "-vf", f"scale={w}:{h}:flags=lanczos", "-f", "rawvideo",
                             "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, bufsize=w * h * 3)


def still(ts, outdir):
    G = gains(); outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    for t in ts:
        f = int(float(t) * FPS); p = decoder(f, 1, 1920, 1080); raw = p.stdout.read(1920 * 1080 * 3); p.wait()
        img = np.frombuffer(raw, np.uint8).reshape(1080, 1920, 3)
        both = np.vstack([img, grade_frame(img, G[f])])
        cv2.imwrite(str(outdir / f"grade_{t}.jpg"), cv2.resize(both, (960, 1080)), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{t}s gains BGR {np.round(G[f], 3)} → {outdir / f'grade_{t}.jpg'}")


def render():
    G = gains(); PARTS.mkdir(parents=True, exist_ok=True); fb = OW * OH * 3; t_start = time.time(); done = 0
    names = []
    for c0 in range(0, N, CHUNK):
        n = min(CHUNK, N - c0); part = PARTS / f"g{c0 // CHUNK:02d}.mp4"; names.append(part)
        if part.exists(): print("skip", part.name); continue
        tmp = part.with_suffix(".part.mp4")
        dec = decoder(c0, n)
        enc = subprocess.Popen(["nice", "-n", "10", "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OW}x{OH}",
                                "-r", f"{FPS_N}/{FPS_D}", "-i", "-", *HEVC, "-b:v", "70M",
                                "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                                str(tmp)], stdin=subprocess.PIPE)
        k = 0
        while k < n:
            raw = dec.stdout.read(fb)
            if len(raw) < fb: break
            img = np.frombuffer(raw, np.uint8).reshape(OH, OW, 3)
            enc.stdin.write(grade_frame(img, G[c0 + k]).tobytes()); k += 1; done += 1
            if done % 300 == 0:
                el = time.time() - t_start
                print(f"  {c0 + k}/{N} · {done / el:.1f} fps", flush=True)
        last = img
        while k < n: enc.stdin.write(grade_frame(last, G[c0 + k]).tobytes()); k += 1     # pad a short tail (keeps timing exact)
        dec.wait(); enc.stdin.close(); enc.wait(); tmp.rename(part)
        print(f"[grade] {part.name} done ({(time.time() - t_start) / 60:.1f} min)", flush=True)
    lst = PARTS / "list.txt"; lst.write_text("".join(f"file '{p}'\n" for p in names))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-tag:v", "hvc1",
                    "-movflags", "+faststart", str(OUT)], check=True)
    print(f"[grade] → {OUT}")



if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Colour grade snow footage.")
    ap.add_argument("video"); ap.add_argument("cmd", choices=["scan", "still", "render"]); ap.add_argument("times", nargs="*")
    ap.add_argument("--out"); ap.add_argument("--size", help="WxH (default: source size, max 3840 wide)")
    a = ap.parse_args()
    setup(a.video, a.out, tuple(int(v) for v in a.size.lower().split("x")) if a.size else None)
    if a.cmd == "scan": scan()
    elif a.cmd == "still": still(a.times or ["50", "260", "320"], PARTS)
    else: render()
