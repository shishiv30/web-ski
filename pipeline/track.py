# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["ultralytics>=8.3", "opencv-python-headless", "numpy"]
# ///
"""
Follow one person (the skier you film) through a video → <video>.track.json, used by pose.py to know where to look.

  uv run pipeline/track.py VIDEO --box 2431,862,134,174@236.0        seed: x,y,w,h (source pixels) @ time in seconds
  uv run pipeline/track.py VIDEO                                      seeds = the boxes you drew in the analyzer page
                                                                      (annotations.boxes in VIDEO.json)

Every 1/5 s: YOLO finds all people → the target is the one that looks most like the seed (colour histogram of the
clothes) and is where the target should be (continuity with the last position). Several seeds (e.g. boxes drawn on the
page at the hard moments) re-anchor the track; the appearance model adapts slowly while the match is confident.
Model weights download once into ~/.cache/web-ski (never into the repository).
"""
import argparse, json, math, platform, subprocess, sys
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from skiviz import probe

CACHE = Path.home() / ".cache" / "web-ski"
SAMPLE_FPS = 5
DEC_W = 1920                        # decode width for detection (height follows the aspect ratio)
HW = ["-hwaccel", "videotoolbox"] if platform.system() == "Darwin" else []


def frames(path, fps, dw, dh):
    """Every step-th source frame (exact index → exact time), scaled to dw × dh, BGR."""
    step = max(1, round(fps / SAMPLE_FPS))
    p = subprocess.Popen(["ffmpeg", "-v", "error", *HW, "-i", str(path), "-an", "-sn", "-dn",
                          "-vf", f"select=not(mod(n\\,{step})),scale={dw}:{dh}", "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=dw * dh * 6)
    n = dw * dh * 3; k = 0
    while True:
        b = p.stdout.read(n)
        if len(b) < n: break
        yield k * step, k * step / fps, np.frombuffer(b, np.uint8).reshape(dh, dw, 3)
        k += 1
    p.wait()


def hist(img, box):
    """Hue–saturation histogram of the clothes (centre 70 % of the box, bright snow / dark shadow pixels ignored)."""
    x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0
    xa, xb, ya, yb = int(x0 + w * .15), int(x1 - w * .15), int(y0 + h * .05), int(y1 - h * .1)
    crop = img[max(0, ya):max(0, yb), max(0, xa):max(0, xb)]
    if crop.size < 30: return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 2] > 35) & ~((hsv[..., 1] < 40) & (hsv[..., 2] > 170))).astype(np.uint8)
    hh = cv2.calcHist([hsv], [0, 1], mask, [30, 32], [0, 180, 0, 256])
    return cv2.normalize(hh, hh, 1, 0, cv2.NORM_L1)


def sim(a, b): return 0.0 if a is None or b is None else 1 - cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA)


def main():
    ap = argparse.ArgumentParser(description="Track the target skier with YOLO + appearance.")
    ap.add_argument("video"); ap.add_argument("--meta", help="analyzer metadata with your boxes (default: VIDEO.json)")
    ap.add_argument("--box", action="append", default=[], help="seed x,y,w,h@seconds (source pixels); repeatable")
    ap.add_argument("--model", default="yolo11s.pt"); ap.add_argument("--out")
    ap.add_argument("--to", type=float, help="stop at this time (s) — for a trial run")
    ap.add_argument("--min-score", type=float, default=0.45, help="below this the frame is left empty (pose.py interpolates)")
    a = ap.parse_args()
    path = Path(a.video).expanduser().resolve(); info = probe(path)
    W, H, fps = info["width"], info["height"], info["fps_n"] / info["fps_d"]
    dw = min(DEC_W, W); dh = round(H * dw / W) // 2 * 2; k = W / dw
    seeds = []                                                        # (frame, xyxy in decode px)
    for s in a.box:
        xywh, t = s.split("@"); x, y, w, h = map(float, xywh.split(","))
        seeds.append((round(float(t) * fps), [x / k, y / k, (x + w) / k, (y + h) / k]))
    mp = Path(a.meta).expanduser() if a.meta else path.with_suffix(".json")
    if mp.exists():
        m = json.loads(mp.read_text())
        for b in (m.get("annotations") or {}).get("boxes", []):        # annotation boxes are always x, y, w, h
            x, y, w, h = b["box"]; seeds.append((b["i"], [x / k, y / k, (x + w) / k, (y + h) / k]))
    if not seeds: raise SystemExit("no seed: pass --box x,y,w,h@seconds, or draw a box on the skier in the analyzer page and export first")
    seeds.sort()
    print(f"{len(seeds)} seed box(es) · decoding {dw}x{dh} at {SAMPLE_FPS}/s")

    from ultralytics import YOLO
    CACHE.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(CACHE / a.model))
    dev = "mps" if platform.system() == "Darwin" else None
    app = None; last = None; last_f = None; out = []; si = 0
    for f, t, img in frames(path, fps, dw, dh):
        if a.to is not None and t > a.to: break
        while si < len(seeds) and seeds[si][0] <= f + max(1, round(fps / SAMPLE_FPS)) // 2:   # re-anchor on a seed
            sb = seeds[si][1]; hs = hist(img, sb) if abs(seeds[si][0] - f) <= fps / SAMPLE_FPS else None
            app = hs if app is None else (app if hs is None else cv2.normalize(app * 0.3 + hs * 0.7, None, 1, 0, cv2.NORM_L1))
            last, last_f = sb, f; si += 1
        r = model.predict(img, imgsz=1280, classes=[0], conf=0.2, verbose=False, **({"device": dev} if dev else {}))[0]
        boxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
        best, bs = None, 0.0
        for b in boxes:
            ap_s = sim(app, hist(img, b))
            if last is not None:
                lh = max(8, last[3] - last[1]); gap = max(1, (f - last_f) / (fps / SAMPLE_FPS))
                d = math.hypot((b[0] + b[2] - last[0] - last[2]) / 2, (b[1] + b[3] - last[1] - last[3]) / 2) / lh
                cont = math.exp(-d / (0.8 * gap)); size = math.exp(-abs(math.log(max(1, b[3] - b[1]) / lh)) * 1.5)
                s = 0.5 * ap_s + 0.35 * cont + 0.15 * size
            else: s = ap_s
            if s > bs: best, bs = b, s
        rec = dict(i=f, t=round(t, 4), box=None, score=round(bs, 3))
        if best is not None and bs >= a.min_score:
            rec["box"] = [round(float(v) * k, 1) for v in best]; last, last_f = list(map(float, best)), f
            if bs > 0.7: app = cv2.normalize(app * 0.95 + hist(img, best) * 0.05, None, 1, 0, cv2.NORM_L1) if app is not None else hist(img, best)
        out.append(rec)
        if len(out) % 150 == 0: print(f"  {t:7.1f}s  found {sum(1 for o in out if o['box'])}/{len(out)}", flush=True)
    dst = Path(a.out).expanduser() if a.out else path.with_suffix(".track.json")
    dst.write_text(json.dumps(dict(format="ski-track", version=1, sample_fps=SAMPLE_FPS, timing="exact", boxFormat="xyxy",
                                   video=dict(width=W, height=H, fps=fps), frames=out), separators=(",", ":")))
    print(f"done → {dst}  ({sum(1 for o in out if o['box'])}/{len(out)} samples with the target)")


if __name__ == "__main__":
    main()
