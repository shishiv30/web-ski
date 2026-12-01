# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["mediapipe>=0.10.14", "opencv-python-headless", "numpy", "ultralytics>=8.3"]
# ///
"""
Per-frame pose metadata for a long / high-resolution video (faster than analysing in the browser), same format as the
analyzer page's "Export metadata (JSON)".

  uv run pipeline/pose.py VIDEO                 whole video
  uv run pipeline/pose.py VIDEO 0 300           frames 0–300 only (trial run → VIDEO_0-300.pose.json)
  uv run pipeline/pose.py VIDEO --person NAME   use NAME's own skeleton model (record/NAME/training/model.pt, made by
                                                pipeline/train_person.py or the page's 🏋 Train), MediaPipe as fallback

Where to look: VIDEO.track.json (pipeline/track.py) + the boxes you drew in the analyzer page (they win).
Per frame: crop a square around the skier from a half-resolution decode → MediaPipe Pose → 33 landmarks in source pixels.
Output: VIDEO.json if it does not exist yet, otherwise VIDEO.pose.json (your annotations, telemetry and camera motion
are copied into it; your VIDEO.json is never overwritten) → import it in the page and export to save.
The MediaPipe model downloads once into ~/.cache/web-ski.
"""
import json, subprocess, sys, urllib.request
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import cv2
import platform
HW = ["-hwaccel", "videotoolbox"] if platform.system() == "Darwin" else []

CACHE = Path.home() / ".cache" / "web-ski"
MODEL = CACHE / "pose_landmarker_full.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
MIN_ID = 0.65
SMALL_FRAC = 0.05          # person height < 5% of frame is marked small (the analyzer interpolates instead)
PERSON_HEIGHT = 1.75       # skier height (m); the analyzer uses it to convert speed; change it on the page
CORE = [11, 12, 23, 24, 25, 26, 27, 28]


def probe(path):
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                                   "stream=width,height,avg_frame_rate,nb_read_packets:format=duration", "-of", "json", str(path)],
                                  capture_output=True, text=True, check=True).stdout)
    s = j["streams"][0]; a, b = s["avg_frame_rate"].split("/")
    return dict(width=s["width"], height=s["height"], fps=int(a) / int(b), fps_n=int(a), fps_d=int(b),
                frames=int(s["nb_read_packets"]), duration=float(j["format"]["duration"]))


def track_samples(path, info):
    """Target boxes from track.py → [(t, xyxy source px)] (None where the target was not found)."""
    p = path.with_suffix(".track.json")
    if not p.exists(): return []
    d = json.loads(p.read_text())
    return [(f["t"], f["box"]) for f in d["frames"]]


def box_at(samples, ts, t):
    """Linear interpolation between neighbouring detections; hold for 0.15 s when only one side exists"""
    i = int(np.searchsorted(ts, t))
    a = samples[i - 1] if i > 0 else None; b = samples[i] if i < len(samples) else None
    if a and b and a[1] and b[1] and b[0] - a[0] < 0.45:
        w = (t - a[0]) / max(1e-6, b[0] - a[0])
        return [a[1][j] + (b[1][j] - a[1][j]) * w for j in range(4)]
    for s in (a, b):
        if s and s[1] and abs(s[0] - t) <= 0.15: return s[1]
    return None


def ann_boxes(meta_path, fps):
    """Manual target boxes from the analyzer page (xywh, source pixels) → [(t, xyxy)], for frames where the person is too small / missed"""
    if not meta_path.exists(): return []
    try: m = json.loads(meta_path.read_text())
    except Exception: return []
    out = []
    for b in (m.get("annotations") or {}).get("boxes", []):      # annotation boxes are always x, y, w, h
        x, y, w, h = b["box"]; out.append((b["i"] / fps, [x, y, x + w, y + h]))
    return sorted(out)


def ann_at(anns, t):
    """Linear interpolation between box keyframes (≤3 s apart); a lone box is held ±0.7 s"""
    if not anns: return None
    ts = [a[0] for a in anns]; i = int(np.searchsorted(ts, t))
    a = anns[i - 1] if i > 0 else None; b = anns[i] if i < len(anns) else None
    if a and b and b[0] - a[0] <= 3:
        w = (t - a[0]) / max(1e-6, b[0] - a[0]); return [a[1][j] + (b[1][j] - a[1][j]) * w for j in range(4)]
    for s in (a, b):
        if s and abs(s[0] - t) <= 0.7: return s[1]
    return None


def lm_box(lm):
    pts = np.array([[x, y] for x, y, v in lm if v >= 0.3])
    if len(pts) < 5: return None
    x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    return [float(x0), float(y0), float(x1), float(y1)]


def center_dist(a, b):
    return np.hypot((a[0] + a[2]) / 2 - (b[0] + b[2]) / 2, (a[1] + a[3]) / 2 - (b[1] + b[3]) / 2)


def main(path, f_from=None, f_to=None, person=None):
    path = Path(path).expanduser().resolve(); name = path.stem
    info = probe(path)
    W, H, FPS = info["width"], info["height"], info["fps"]
    DW, DH = W // 2 // 2 * 2, H // 2 // 2 * 2   # half-res decode: a skier 50–300 px tall is still enough to detect
    samples = track_samples(path, info); ts = np.array([s[0] for s in samples])
    anns = ann_boxes(path.with_suffix(".json"), FPS)
    if anns: print(f"using {len(anns)} manual boxes")
    if not samples and not anns:
        raise SystemExit("no target: run pipeline/track.py first, or draw boxes on the skier in the analyzer page and export")
    if not MODEL.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print("downloading pose model…"); urllib.request.urlretrieve(MODEL_URL, MODEL)
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    pm = None
    if person:
        pmodel = Path(__file__).resolve().parent.parent / "record" / person / "training" / "model.pt"
        if not pmodel.exists(): raise SystemExit(f"no trained model for {person}: {pmodel} (train it first)")
        from ultralytics import YOLO
        import torch
        pm = YOLO(str(pmodel)); pdev = "mps" if torch.backends.mps.is_available() else ("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"using {person}'s model ({pmodel.relative_to(pmodel.parents[3])}), MediaPipe as fallback")
    lmk = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)), running_mode=vision.RunningMode.IMAGE, num_poses=1,
        min_pose_detection_confidence=0.3, min_pose_presence_confidence=0.3, min_tracking_confidence=0.3))

    N = info["frames"]
    a = int(f_from or 0); b = min(N, int(f_to)) if f_to else N
    cmd = ["ffmpeg", "-v", "error", *HW, "-ss", f"{max(0, (a - 0.25) / FPS):.4f}", "-i", str(path),
           "-frames:v", str(b - a), "-an", "-sn", "-dn", "-vf", f"scale={DW}:{DH}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=DW * DH * 3)
    nbytes = DW * DH * 3
    frames, prev = [], None
    stats = dict(det=0, small=0, none=0); used = dict(person=0, mediapipe=0)
    for n in range(a, b):
        raw = p.stdout.read(nbytes)
        if len(raw) < nbytes: break
        img = np.frombuffer(raw, np.uint8).reshape(DH, DW, 3)
        t = n / FPS
        det = box_at(samples, ts, t)
        an = ann_at(anns, t)
        if an is not None and (det is None or center_dist(an, det) > 0.8 * max(an[3] - an[1], 1)): det = an   # manual boxes win
        # prefer the previous frame's pose box (tighter), but it must agree with the detection so we do not latch onto someone else
        guide = None
        if prev is not None and (det is None or center_dist(prev, det) < 0.8 * max(det[3] - det[1], 1)):
            guide = prev
        elif det is not None:
            guide = det
        rec = dict(i=n, t=round(t, 4), src="none")
        if guide is not None:
            x0, y0, x1, y1 = [v / 2 for v in guide]
            s = max(x1 - x0, y1 - y0) * 1.7; s = max(s, 64)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; sx, sy = cx - s / 2, cy - s / 2
            k = 384 / s
            M = np.float32([[k, 0, -sx * k], [0, k, -sy * k]])        # affine the square region straight to 384×384, black outside the frame
            crop = cv2.warpAffine(img, M, (384, 384), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR, borderValue=(0, 0, 0))
            cands = []
            if pm is not None:       # the skier's own model first
                pr = pm.predict(crop, imgsz=384, conf=0.4, verbose=False, device=pdev)[0]
                if pr.keypoints is not None and len(pr.boxes):
                    j = int(pr.boxes.conf.argmax()); xy = pr.keypoints.xy[j].cpu().numpy()
                    kc = pr.keypoints.conf[j].cpu().numpy() if pr.keypoints.conf is not None else np.ones(len(xy))
                    cands.append(("person", [[round(float(sx + x / k) * 2, 1), round(float(sy + y / k) * 2, 1), round(float(c), 2)] for (x, y), c in zip(xy, kc)]))
            for src_model, lm in cands + [("mediapipe", None)]:
                if lm is None:
                    r = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
                    if not r.pose_landmarks: break
                    lm = [[round((sx + l.x * s) * 2, 1), round((sy + l.y * s) * 2, 1), round(float(l.visibility), 2)] for l in r.pose_landmarks[0]]
                if True:
                    score = float(np.mean([lm[i][2] for i in CORE]))
                    pb = lm_box(lm)
                    ok = score >= 0.4 and pb is not None
                    if ok and det is not None and center_dist(pb, det) > 0.8 * max(det[3] - det[1], 1): ok = False
                    if ok:
                        hpx = pb[3] - pb[1]
                        rec.update(src="small" if hpx < SMALL_FRAC * H else "det", lm=lm, box=[round(v) for v in pb], score=round(score, 2))
                        if pm is not None: rec["model"] = src_model; used[src_model] += 1
                        pad = 0.12 * max(pb[2] - pb[0], hpx)
                        prev = [pb[0] - pad, pb[1] - pad, pb[2] + pad, pb[3] + pad]
                        break
            if rec["src"] == "none":
                prev = None
                if det is not None: rec["box"] = [round(v) for v in det]
        stats[rec["src"]] += 1
        frames.append(rec)
        if (n - a) % 300 == 0: print(f"  {n}/{b}  det {stats['det']}  small {stats['small']}  none {stats['none']}", flush=True)
    p.stdout.close(); p.kill(); p.wait()

    meta = dict(format="ski-telemetry", version=1, createdAt=datetime.now(timezone.utc).isoformat(),
                video=dict(name=name, width=W, height=H, duration=info["duration"], fps=FPS, frames=N),
                settings=dict(height=PERSON_HEIGHT, ambient=2, minFrac=SMALL_FRAC * 100, step=1, manualSlope=None, lock=None),
                landmarkNames="MediaPipe Pose 33 landmarks, source-video pixel coords [x,y,visibility]", boxFormat="xyxy",
                frames=frames if a == 0 and b == N else frames)
    main_p = path.with_suffix(".json")
    if a or b != N: dst = path.with_name(f"{name}_{a}-{b}.pose.json")
    else: dst = path.with_suffix(".pose.json") if main_p.exists() else main_p
    if main_p.exists():   # keep your annotations / telemetry / camera motion; the existing VIDEO.json itself is never touched
        try:
            old = json.loads(main_p.read_text())
            for k in ("ego", "tele", "annotations"):
                if k in old: meta[k] = old[k]
        except Exception: pass
    dst.write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
    print(f"done → {dst}  frames {len(frames)}  det {stats['det']}  small {stats['small']}  none {stats['none']}"
          + (f"  · {person}'s model {used['person']}, MediaPipe {used['mediapipe']}" if pm is not None else ""))


if __name__ == "__main__":
    argv = sys.argv[1:]; person = None
    if "--person" in argv:
        k = argv.index("--person"); person = argv[k + 1] if k + 1 < len(argv) else None; del argv[k:k + 2]
        if not person: raise SystemExit("--person needs a name")
    main(*argv[:3], person=person)
