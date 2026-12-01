# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["ultralytics>=8.3", "mediapipe>=0.10.14", "opencv-python-headless", "numpy", "onnx>=1.16", "onnxslim", "onnxruntime>=1.18"]
# ///
"""
Train a skeleton (pose) model for one skier from the keyframes you corrected in the analyzer page.

  uv run pipeline/train_person.py --person NAME --video video/ski.MP4 --json video/ski.json
        [--frames 120,480,733 | --frames-file list.txt]      default: every skeleton keyframe in the json
        [--epochs 80] [--imgsz 256] [--model yolo11n-pose.pt]
  uv run pipeline/train_person.py --person NAME --eval-only     re-export model.onnx + re-evaluate the existing model.pt

The analyzer page's 🏋 Train button runs this for you (npm start). Steps:
 1. Labels: your skeleton keyframes (annotations.pose). Joints you did not set come from the solved skeleton
    (frames[i].pose) with a lower visibility.
 2. Grabs those frames from the video at full resolution and cuts a square crop tight around the skier (1.25 × the skeleton's
    bounding box, black outside the frame), resized to --imgsz: record/NAME/training/crops/F000123.jpg.
    record/NAME/training/metadata.json lists every crop with its source box and normalized keypoints.
 3. Fine-tunes Ultralytics YOLO11-pose with all 33 MediaPipe landmarks (kpt_shape [33,3]) on those crops.
    The held-out set is every 5th 3-second block of the run, so neighbouring frames never land in both sets.
 4. Evaluates the new model and MediaPipe on the held-out keyframes, with the same 384 px crop pipeline/pose.py uses, and
    writes record/NAME/training/report.json. The model is saved as record/NAME/training/model.pt and model.onnx (the
    analyzer page runs the .onnx next to MediaPipe and fuses both, see web/js/fuse.js);
    use it from Python with: uv run pipeline/pose.py VIDEO --person NAME
 5. eval_candidates.json: both models' raw predictions on the held-out keyframes, cut exactly like the page does, with your
    labels: node tools/eval_fusion.mjs record/NAME/training/eval_candidates.json tunes / checks the fusion against them.
"""
import argparse, json, shutil, subprocess, sys, time, urllib.request
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pose import probe, HW, CACHE, MODEL as MP_MODEL, MODEL_URL as MP_URL   # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / "record"
NK = 33
# MediaPipe left/right pairs (same as SWAP in web/js/solver.js) → flip_idx for horizontal-flip augmentation
SWAP = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
FLIP = list(range(NK))
for a, b in SWAP: FLIP[a], FLIP[b] = b, a
FEET = [27, 28, 29, 30, 31, 32]
PAD = 1.25            # training crop side = PAD × the skeleton's bounding box
EVAL_PAD, EVAL_SIZE = 1.7, 384   # MediaPipe crop in the page / pose.py: 1.7 × the tracked box, 384 px
BOX_PAD = 1.24                   # tracked box = landmark box + 12 % each side (lmBox in web/js/app.js)
MIN_JOINTS = 12
BLOCK_S, VAL_EVERY = 3.0, 5


def log(*a): print(*a, flush=True)


def labels(meta, frames_sel):
    """→ [(i, t, kpts[33,3] source px, n_user)] ; v = 2 set by you, 1 solved skeleton, 0 unknown"""
    fps = meta["video"]["fps"]
    by_i = {f["i"]: f for f in meta["frames"]}
    ann = {e["i"]: e for e in (meta.get("annotations") or {}).get("pose", []) if e.get("p")}
    want = sorted(set(frames_sel)) if frames_sel else sorted(ann)
    out, skipped = [], []
    for i in want:
        k = np.zeros((NK, 3), np.float32)
        e, f = ann.get(i), by_i.get(i)
        solved = (f or {}).get("pose")
        if solved:
            for j, p in enumerate(solved[:NK]):
                if p is not None: k[j] = (p[0], p[1], 1)
        nu = 0
        for j, p in ((e or {}).get("p") or {}).items():
            j = int(j)
            if 0 <= j < NK and p is not None: k[j] = (p[0], p[1], 2); nu += 1
        if nu == 0 or (k[:, 2] > 0).sum() < MIN_JOINTS: skipped.append(i); continue
        out.append((i, i / fps, k, nu))
    return out, skipped


def square(k, pad, min_side=64.0):
    v = k[:, 2] > 0
    x0, y0 = k[v, :2].min(0); x1, y1 = k[v, :2].max(0)
    s = max(x1 - x0, y1 - y0, 1.0) * pad; s = max(s, min_side)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return float(cx - s / 2), float(cy - s / 2), float(s)


def warp(img, sx, sy, s, size):
    """square region (source px) → size×size, black outside the frame (same affine as pipeline/pose.py)"""
    k = size / s
    M = np.float32([[k, 0, -sx * k], [0, k, -sy * k]])
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR, borderValue=(0, 0, 0))


def clusters(idx, gap=90, most=40):
    """sorted frame numbers → runs of nearby frames (≤ gap apart, ≤ most per run); each run costs one seek"""
    out = []
    for i in idx:
        if out and i - out[-1][-1] <= gap and len(out[-1]) < most: out[-1].append(i)
        else: out.append([i])
    return out


def grab_frames(video, info, idx):
    """yield (i, RGB frame at source resolution) for the sorted frame indices idx.
    One accurate seek per cluster of nearby frames; ffmpeg's select passes only the wanted frames through the pipe."""
    W, H, fps = info["width"], info["height"], info["fps"]
    nbytes = W * H * 3
    for run in clusters(idx):
        a = run[0]
        sel = "+".join(f"eq(n,{i - a})" for i in run)
        p = subprocess.Popen(["ffmpeg", "-v", "error", *HW, "-ss", f"{max(0, (a - 0.25) / fps):.4f}", "-i", str(video), "-frames:v", str(len(run)),
                              "-an", "-sn", "-dn", "-vf", f"select='{sel}'", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             stdout=subprocess.PIPE, bufsize=nbytes)
        try:
            for i in run:
                raw = p.stdout.read(nbytes)
                if len(raw) < nbytes: break
                yield i, np.frombuffer(raw, np.uint8).reshape(H, W, 3)
        finally:
            p.stdout.close(); p.kill(); p.wait()


def torso(k):
    sh = (k[11, :2] + k[12, :2]) / 2; hp = (k[23, :2] + k[24, :2]) / 2
    return max(float(np.hypot(*(sh - hp))), 1.0)


def score(pred, gt):
    """pred [33,2] source px or None, gt [33,3] → per-joint error / torso length (nan = joint unknown, inf = no skeleton found)"""
    e = np.full(NK, np.nan)
    v = gt[:, 2] > 0
    if pred is None: e[v] = np.inf; return e
    e[v] = np.hypot(*(pred[v] - gt[v, :2]).T) / torso(gt)
    return e


def summarize(errs, found):
    """mean error over found skeletons (all joints, feet); PCK counts the joints of a frame with no skeleton as misses"""
    E = np.array(errs); known = E[~np.isnan(E)]; fin = known[np.isfinite(known)]
    F = E[:, FEET]; F = F[np.isfinite(F)]
    den = max(1, known.size)
    return dict(err=float(fin.mean()) if fin.size else None, feetErr=float(F.mean()) if F.size else None,
                pck05=float((known < 0.05).sum() / den), pck10=float((known < 0.10).sum() / den), found=float(np.mean(found)) if found else 0.0)


def main():
    ap = argparse.ArgumentParser(description="Train a skeleton model for one skier from annotated keyframes.")
    ap.add_argument("--person", required=True); ap.add_argument("--video"); ap.add_argument("--json")
    ap.add_argument("--eval-only", action="store_true", help="re-export model.onnx and re-evaluate the existing model.pt")
    ap.add_argument("--frames"); ap.add_argument("--frames-file")
    ap.add_argument("--epochs", type=int, default=80); ap.add_argument("--imgsz", type=int, default=256)
    ap.add_argument("--model", default="yolo11n-pose.pt"); ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()

    pdir = RECORD / a.person
    if not (pdir / "profile.json").exists(): raise SystemExit(f"no skier profile: {pdir}/profile.json (create the skier on the page first)")
    profile = json.loads((pdir / "profile.json").read_text())
    T = pdir / "training"; T.mkdir(parents=True, exist_ok=True)
    if a.eval_only:
        if not (T / "model.pt").exists(): raise SystemExit(f"no model yet: {T / 'model.pt'}")
        md = json.loads((T / "metadata.json").read_text())
        export_onnx(T, md["imgsz"])
        last = (md.get("runs") or [{}])[-1]
        evaluate(T, md, a.person, {k: last[k] for k in ("model", "epochs", "run") if k in last})
        return
    if not a.video or not a.json: raise SystemExit("--video and --json are required (or --eval-only)")
    video, jpath = Path(a.video).expanduser().resolve(), Path(a.json).expanduser().resolve()
    sel = []
    if a.frames: sel += [int(x) for x in a.frames.split(",") if x.strip()]
    if a.frames_file: sel += [int(x) for x in Path(a.frames_file).read_text().split() if x.strip()]

    # ---- 1. labels ----
    meta = json.loads(jpath.read_text())
    if meta.get("format") != "ski-telemetry": raise SystemExit(f"{jpath} is not analyzer metadata")
    info = probe(video)
    if (info["width"], info["height"]) != (meta["video"]["width"], meta["video"]["height"]):
        raise SystemExit(f"{jpath.name} is for a {meta['video']['width']}×{meta['video']['height']} video, {video.name} is {info['width']}×{info['height']}")
    samples, skipped = labels(meta, sel)
    log(f"[1/4] labels: {len(samples)} keyframes" + (f" · skipped {len(skipped)} with < {MIN_JOINTS} known joints" if skipped else ""))
    if len(samples) < 5: raise SystemExit("need at least 5 usable keyframes")

    # ---- 2. crops ----
    for d in ("crops", "eval", "dataset"): shutil.rmtree(T / d, ignore_errors=True)
    for d in ("crops", "dataset/images/train", "dataset/images/val", "dataset/labels/train", "dataset/labels/val"): (T / d).mkdir(parents=True)
    blocks = sorted({int(t // BLOCK_S) for _, t, _, _ in samples})
    val_blocks = {b for n, b in enumerate(blocks) if n % VAL_EVERY == VAL_EVERY // 2}
    if not val_blocks or len(blocks) < VAL_EVERY: val_blocks = None      # too few blocks → every 5th sample instead
    by_i = {s[0]: s for s in samples}
    recs, t0, S = [], time.time(), a.imgsz
    for n, (i, img) in enumerate(grab_frames(video, info, sorted(by_i))):
        _, t, k, nu = by_i[i]
        split = "val" if (int(t // BLOCK_S) in val_blocks if val_blocks is not None else n % VAL_EVERY == VAL_EVERY // 2) else "train"
        sx, sy, s = square(k, PAD)
        crop = warp(img, sx, sy, s, S)
        name = f"F{i:06d}"
        cv2.imwrite(str(T / "crops" / f"{name}.jpg"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        kn = k.copy(); kn[:, 0] = (k[:, 0] - sx) / s; kn[:, 1] = (k[:, 1] - sy) / s
        out = (kn[:, 0] < 0) | (kn[:, 0] > 1) | (kn[:, 1] < 0) | (kn[:, 1] > 1)
        kn[out | (kn[:, 2] == 0)] = 0
        v = kn[:, 2] > 0
        x0, y0 = kn[v, :2].min(0); x1, y1 = kn[v, :2].max(0); m = 0.04
        x0, y0, x1, y1 = max(0, x0 - m), max(0, y0 - m), min(1, x1 + m), min(1, y1 + m)
        line = f"0 {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f} " + " ".join(f"{p[0]:.6f} {p[1]:.6f} {int(p[2])}" for p in kn)
        (T / f"dataset/labels/{split}/{name}.txt").write_text(line + "\n")
        (T / f"dataset/images/{split}/{name}.jpg").symlink_to(Path("../../../crops") / f"{name}.jpg")   # relative: survives renaming the skier folder
        rec = dict(frame=i, t=round(t, 4), file=f"crops/{name}.jpg", split=split, userJoints=nu, srcBox=[round(sx, 1), round(sy, 1), round(s, 1)],
                   scale=round(S / s, 5), kpts=[[round(float(p[0]), 5), round(float(p[1]), 5), int(p[2])] for p in kn])
        recs.append(rec)
        if n % 25 == 0: log(f"[2/4] crops {n + 1}/{len(by_i)}  ({time.time() - t0:.0f}s)")
    if len(recs) < len(by_i): log(f"  ! only {len(recs)} of {len(by_i)} frames could be read from the video")
    ntr = sum(r["split"] == "train" for r in recs); nva = len(recs) - ntr
    log(f"[2/4] crops done: {ntr} train · {nva} held-out → {T / 'crops'}")
    if not ntr or not nva: raise SystemExit("not enough keyframes for a train / held-out split")

    old_runs = []
    try: old_runs = json.loads((T / "metadata.json").read_text()).get("runs", [])
    except Exception: pass
    md = dict(format="web-ski-training", version=1, person=profile, video=str(video.relative_to(ROOT)) if video.is_relative_to(ROOT) else str(video),
              json=str(jpath.relative_to(ROOT)) if jpath.is_relative_to(ROOT) else str(jpath), videoSize=[info["width"], info["height"]], fps=info["fps"],
              createdAt=datetime.now(timezone.utc).isoformat(), imgsz=S, pad=PAD, evalPad=EVAL_PAD, evalSize=EVAL_SIZE,
              split=dict(blockSeconds=BLOCK_S, valEvery=VAL_EVERY), landmarkNames="MediaPipe Pose 33 landmarks; kpts = [x, y, v] normalized to the crop, v 2 = set by you, 1 = solved skeleton, 0 = unknown",
              samples=recs, runs=old_runs)
    (T / "metadata.json").write_text(json.dumps(md, ensure_ascii=False, indent=1))
    data = T / "dataset" / "data.yaml"
    data.write_text(f"path: {T / 'dataset'}\ntrain: images/train\nval: images/val\nkpt_shape: [{NK}, 3]\nflip_idx: {FLIP}\nnames:\n  0: skier\n")

    # ---- 3. train ----
    import torch
    from ultralytics import YOLO
    CACHE.mkdir(parents=True, exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else (0 if torch.cuda.is_available() else "cpu")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log(f"[3/4] training {a.model} · {a.epochs} epochs · {S}px · device {dev}")
    kw = dict(data=str(data), epochs=a.epochs, imgsz=S, batch=a.batch, project=str(T / "runs"), name=stamp, exist_ok=True,
              mosaic=0.0, fliplr=0.5, degrees=10, scale=0.3, translate=0.05, patience=max(20, a.epochs // 3), workers=2, plots=False, verbose=True)
    try:
        model = YOLO(str(CACHE / a.model)); model.train(device=dev, **kw)
    except Exception as e:
        if dev == "cpu": raise
        log(f"  ! training on {dev} failed ({e}); retrying on cpu")
        model = YOLO(str(CACHE / a.model)); model.train(device="cpu", **kw)
    run_dir = Path(model.trainer.save_dir)
    best = run_dir / "weights" / "best.pt"
    if not best.exists(): best = run_dir / "weights" / "last.pt"
    shutil.copy2(best, T / "model.pt")
    log(f"[3/4] model → {T / 'model.pt'}")

    export_onnx(T, S)
    evaluate(T, md, a.person, dict(model=a.model, epochs=a.epochs, run=str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT) else str(run_dir)))


def export_onnx(T, S):
    """model.pt → model.onnx (fixed S×S input) for the analyzer page (onnxruntime-web)"""
    from ultralytics import YOLO
    out = YOLO(str(T / "model.pt")).export(format="onnx", imgsz=S, opset=17, simplify=True, dynamic=False, verbose=False)
    if Path(out) != T / "model.onnx": shutil.move(out, T / "model.onnx")
    log(f"[3/4] browser model → {T / 'model.onnx'}")


class Personal:
    """the skier's model through onnxruntime, decoded exactly like web/js/personal.js does in the page"""
    def __init__(self, path):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        i = self.sess.get_inputs()[0]; self.name, self.size = i.name, i.shape[-1]

    def __call__(self, crop):
        x = (crop.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        o = self.sess.run(None, {self.name: x})[0][0]          # (4 + 1 + 33·3, anchors): cx cy w h, score, kpts x y v (input px)
        j = int(o[4].argmax())
        return float(o[4, j]), o[5:, j].reshape(NK, 3)


def evaluate(T, md, person, info):
    """held-out keyframes, cut the way the page does: tracked box = landmark box + 12 %; MediaPipe gets 1.7 × that box at 384 px,
    the skier's model gets a crop like its training crops (PAD × the landmark box) at its own size"""
    log("[4/4] evaluating on held-out keyframes (page-style crops)")
    if not MP_MODEL.exists(): urllib.request.urlretrieve(MP_URL, MP_MODEL)
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    lmk = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MP_MODEL)), running_mode=vision.RunningMode.IMAGE, num_poses=1,
        min_pose_detection_confidence=0.3, min_pose_presence_confidence=0.3, min_tracking_confidence=0.3))
    pm = Personal(T / "model.onnx"); S = pm.size
    val = [r for r in md["samples"] if r["split"] == "val"]
    gt_by = {}
    for r in val:     # labels back in source pixels
        sx, sy, s = r["srcBox"]; k = np.array(r["kpts"], np.float32)
        k[:, 0] = sx + k[:, 0] * s; k[:, 1] = sy + k[:, 1] * s; gt_by[r["frame"]] = k
    video = (ROOT / md["video"]) if not Path(md["video"]).is_absolute() else Path(md["video"])
    vinfo = probe(video)
    E = {"person": ([], []), "mediapipe": ([], [])}
    cands = []
    for n, (i, img) in enumerate(grab_frames(video, vinfo, sorted(gt_by))):
        gt = gt_by[i]
        bx, by, bs = square(gt, 1.0, 1.0)                          # landmark box (square side = its longer edge)
        gs = bs * BOX_PAD                                          # tracked box side
        cx, cy = bx + bs / 2, by + bs / 2
        # MediaPipe, as detectAround() in the page
        ms = max(gs * EVAL_PAD, 96); mx, my = cx - ms / 2, cy - ms / 2
        mr = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(warp(img, mx, my, ms, EVAL_SIZE))))
        mpp = [[float(mx + l.x * ms), float(my + l.y * ms), float(l.visibility)] for l in mr.pose_landmarks[0]] if mr.pose_landmarks else None
        # the skier's model, crop like its training crops
        ps = max(gs * PAD / BOX_PAD, 64); px, py = cx - ps / 2, cy - ps / 2
        sc, kp = pm(warp(img, px, py, ps, S))
        pmp = [[float(px + x * ps / S), float(py + y * ps / S), float(v)] for x, y, v in kp] if sc >= 0.25 else None
        for key, pred in (("mediapipe", mpp), ("person", pmp)):
            E[key][0].append(score(None if pred is None else np.array(pred)[:, :2], gt)); E[key][1].append(pred is not None)
        cands.append(dict(i=i, torso=round(torso(gt), 2), gt=[[round(float(x), 1), round(float(y), 1), int(v)] for x, y, v in gt],
                          mp=None if mpp is None else [[round(x, 1), round(y, 1), round(v, 3)] for x, y, v in mpp],
                          pm=None if pmp is None else [[round(x, 1), round(y, 1), round(v, 3)] for x, y, v in pmp], pmScore=round(sc, 3)))
        if n % 40 == 0: log(f"[4/4] {n + 1}/{len(gt_by)}")
    metrics = {k: summarize(*v) for k, v in E.items()}
    (T / "eval_candidates.json").write_text(json.dumps(dict(person=person, fps=vinfo["fps"], note="held-out keyframes: gt = your labels, mp = MediaPipe, pm = skier model; source px [x, y, conf]", frames=cands)))
    report = dict(createdAt=datetime.now(timezone.utc).isoformat(), person=person, imgsz=S, samples=dict(train=len(md["samples"]) - len(val), val=len(val)),
                  crops="page-style: MediaPipe 1.7 × tracked box @384; skier model 1.25 × landmark box @%d" % S,
                  metrics=metrics, note="errors are joint distance / torso length on held-out keyframes; lower is better. PCK = share of joints within 5 % / 10 % of torso length.", **info)
    try:     # the fused result (web/js/fuse.js), when node is available
        r = subprocess.run(["node", str(ROOT / "tools" / "eval_fusion.mjs"), str(T / "eval_candidates.json"), "--json"], capture_output=True, text=True, timeout=120)
        if r.returncode == 0:
            fz = json.loads(r.stdout)
            report["metrics"]["fused"] = {k: fz["best"][k] for k in ("err", "feetErr", "pck05", "pck10", "found")}
            report["fusion"] = fz["fusion"]          # this skier's default bias / agree on the page
            log(f"  fusion tuned on held-out keyframes: bias {fz['fusion']['bias']} · agree {fz['fusion']['agree']}")
        else: log(f"  ! fusion check failed: {r.stderr.strip()[:300]}")
    except Exception: pass
    (T / "report.json").write_text(json.dumps(report, indent=1))
    md["runs"] = md.get("runs", []) + [dict(createdAt=report["createdAt"], imgsz=S, train=report["samples"]["train"], val=len(val), metrics=report["metrics"], **info)]
    (T / "metadata.json").write_text(json.dumps(md, ensure_ascii=False, indent=1))
    f = lambda v, pct=False: "--" if v is None else (f"{100 * v:.1f}%" if pct else f"{v:.3f}")
    for k, m in report["metrics"].items():
        log(f"  {k:9s} err {f(m['err'])}  feet {f(m['feetErr'])}  PCK@0.1 {f(m['pck10'], True)}  PCK@0.05 {f(m['pck05'], True)}  found {f(m['found'], True)}")
    log(f"done → {T / 'report.json'}")


if __name__ == "__main__":
    main()
