# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["opencv-python-headless", "numpy", "pillow"]
# ///
"""
Telemetry overlay as a separate transparent video layer, at the video's own frame rate and (by default) its own size,
ready to be laid over the original with composite.py.

  uv run pipeline/overlay.py VIDEO [--meta VIDEO.json] [--lang zh] [--panel] [-j 6] [--from 130 --to 160]
  uv run pipeline/overlay.py VIDEO --dry-run          which chunks would be (re)drawn
  uv run pipeline/overlay.py VIDEO --test 130         one composited still at 130 s (quick look) + draw time

Output: <video folder>/<name>_overlay_<lang>[_panel]/c###_<hash>.mov  (qtrle ARGB, or --codec prores → ProRes 4444)

Why it is fast:
  * no video decoding at all: the layer depends only on the metadata, so it is drawn on empty canvases;
  * only the skier region and the dashboard are drawn, the rest of the frame stays empty (compresses to almost nothing);
  * the run is cut into chunks (10 s) drawn in parallel, one process + one encoder per core (-j, default cores − 2);
  * each chunk file is named by a hash of everything it is drawn from (its frames ± the trail / chart look-around,
    run stats, settings, language, size, renderer code). After you edit annotations and re-export the metadata, only
    chunks whose data changed are redrawn; the others are reused.
Transparency: every element is drawn once on black and once on white; alpha = 1 − (white − black)/255, colour = black / alpha.
(The drawing code blends with what is underneath — frosted dashboard, glows — so this gives exact edges and soft shadows.)
"""
import argparse, hashlib, json, os, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skiviz as mf

RENDER_VERSION = 2
CHUNK_S = 10                          # seconds per chunk (small = more parallel, less to redraw after an edit)
LOOK_S = 6                            # frames around a chunk that its drawing reads (CoM trail 0.5 s, speed chart ±5 s)


# ---------------- layer ----------------
def skier_roi(run, si, S, k):
    """Region (output px) that the skier overlay can touch in frame si, or None."""
    pts = []
    f = run.frames[si]; L = run.L[si]
    if f.get("box"):
        b = f["box"]; pts += [(b[0], b[1]), (b[0] + b[2], b[1] + b[3])]
    if L is not None: pts += [tuple(p[:2]) for p in L]
    for j in range(max(0, si - int(mf.FPS * 0.5)), si + 1):
        c = run.m[j].get("com")
        if c and c[0] is not None: pts.append(tuple(c[:2]))
    if not pts: return None
    a = np.array(pts, float) * S
    bp = (run.m[si].get("bp") or (a[:, 1].max() - a[:, 1].min()) / S) * S
    side = max(40 * k, bp * 0.7)
    x0, y0 = a[:, 0].min() - side, a[:, 1].min() - max(380 * k, bp * 0.4)
    x1, y1 = a[:, 0].max() + max(side, 620 * k), a[:, 1].max() + max(40 * k, bp * 0.2)
    x0, y0, x1, y1 = int(max(0, x0)), int(max(0, y0)), int(min(mf.OW, x1)), int(min(mf.OH, y1))
    return (x0, y0, x1, y1) if x1 - x0 > 4 and y1 - y0 > 4 else None


def unmatte(b, w):
    """Black / white renders → straight-alpha BGRA (float32)."""
    b = b.astype(np.float32); w = w.astype(np.float32)
    a = np.clip(1 - (w - b).mean(axis=2, keepdims=True) / 255, 0, 1)
    c = np.clip(b / np.maximum(a, 1 / 255), 0, 255)
    return np.concatenate([c, a * 255], 2)


def over(dst, src):
    """Straight-alpha src over straight-alpha dst (float32 BGRA, same size), in place."""
    sa, da = src[..., 3:] / 255, dst[..., 3:] / 255
    oa = sa + da * (1 - sa)
    dst[..., :3] = (src[..., :3] * sa + dst[..., :3] * da * (1 - sa)) / np.maximum(oa, 1e-6)
    dst[..., 3:] = oa * 255


class Layer:
    def __init__(self, panel=False):
        self.run = mf.Run(); self.dash = mf.Dash(self.run); self.panel_only = panel
        self.DX, self.DY = self.dash.x, self.dash.y; self.dash.x = self.dash.y = 0      # dashboard drawn on its own canvas
        self.S = mf.OW / mf.SRC_W; self.k = mf.OW / 3840
        self.size = (self.dash.W, self.dash.H) if panel else (mf.OW, mf.OH)
        self.buf = np.zeros((mf.OH, mf.OW, 4), np.uint8); self.dirty = []   # reused frame; only drawn areas are cleared

    def _two(self, h, w, draw):
        rend = []
        for bg in (0, 255):
            cv = np.full((h, w, 3), bg, np.uint8); T = mf.Texts(); draw(cv, T); rend.append(T.render(cv))
        return unmatte(*rend)

    def panel(self, si):
        return self._two(self.dash.H, self.dash.W, lambda cv, T: self.dash.draw(cv, si, T)).round().astype(np.uint8)

    def frame(self, si):
        """Full-size straight-alpha BGRA (uint8) for frame si. The returned buffer is reused by the next call."""
        if self.panel_only: return self.panel(si)
        out = self.buf
        for y0, y1, x0, x1 in self.dirty: out[y0:y1, x0:x1] = 0
        self.dirty = []
        r = skier_roi(self.run, si, self.S, self.k)
        if r:
            x0, y0, x1, y1 = r; S = self.S
            tf = lambda px, py: (px * S - x0, py * S - y0)
            out[y0:y1, x0:x1] = self._two(y1 - y0, x1 - x0, lambda cv, T: mf.draw_skier(cv, self.run, si, tf, T, bounds=(-x0, -y0, mf.OW - x0, mf.OH - y0))).round().astype(np.uint8)
            self.dirty.append((y0, y1, x0, x1))
        d = self._two(self.dash.H, self.dash.W, lambda cv, T: self.dash.draw(cv, si, T))
        ys, xs = slice(self.DY, self.DY + self.dash.H), slice(self.DX, self.DX + self.dash.W)
        reg = out[ys, xs].astype(np.float32); over(reg, d); out[ys, xs] = reg.round().astype(np.uint8)
        self.dirty.append((ys.start, ys.stop, xs.start, xs.stop))
        return out


# ---------------- chunks ----------------
def chunk_len(): return max(1, round(CHUNK_S * mf.FPS))


def out_dir(args):
    if args.out_dir: return Path(args.out_dir).expanduser()
    return mf.OUT / f"{(mf.VIDEO or mf.META).stem}_overlay_{mf.LANG}{'_panel' if args.panel else ''}"


def chunk_hashes(panel):
    """hash per chunk of everything its frames are drawn from."""
    meta = json.loads(mf.META.read_text()); fr = meta["frames"]; N = len(fr)
    code = hashlib.sha1((Path(mf.__file__).read_bytes() + Path(__file__).read_bytes())).hexdigest()
    common = json.dumps([RENDER_VERSION, code, mf.LANG, panel, mf.OW, mf.OH, mf.SRC_W, mf.SRC_H, mf.FPS_N, mf.FPS_D,
                         meta.get("settings"), meta.get("stats")], sort_keys=True, default=str)
    CL, look = chunk_len(), round(LOOK_S * mf.FPS); out = []
    for c0 in range(0, N, CL):
        c1 = min(N, c0 + CL); h = hashlib.sha1(common.encode())
        for f in fr[max(0, c0 - look):min(N, c1 + look)]:
            h.update(json.dumps([f.get("pose"), f.get("lm") if not f.get("pose") else None, f.get("box"), f.get("q"), f.get("metrics")],
                                separators=(",", ":")).encode())
        out.append((c0 // CL, c0, c1, h.hexdigest()[:10]))
    return out


def chunk_path(d, k, h): return d / f"c{k:03d}_{h}.mov"


def chunk_list(d, panel, F0=0, F1=None):
    """[(k, c0, c1, path, exists)] for the chunks overlapping frames [F0, F1)."""
    res = []
    for k, c0, c1, h in chunk_hashes(panel):
        if F1 is not None and (c1 <= F0 or c0 >= F1): continue
        p = chunk_path(d, k, h); res.append((k, c0, c1, p, p.exists()))
    return res


_LAY = None


def _init(cfg):
    global _LAY
    try: os.nice(10)
    except Exception: pass
    mf.LANG = cfg["lang"]
    mf.configure(video=cfg["video"], meta=cfg["meta"], out_dir=cfg["out"], size=cfg["size"], check=False)
    _LAY = Layer(panel=cfg["panel"])


def _render_chunk(k, c0, c1, path, codec):
    lay = _LAY; W, H = lay.size; tmp = path.with_suffix(".part.mov")
    vc = ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"] if codec == "prores" else ["-c:v", "qtrle", "-pix_fmt", "argb"]
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}",
                            "-r", f"{mf.FPS_N}/{mf.FPS_D}", "-i", "-", *vc, str(tmp)], stdin=subprocess.PIPE)
    t0 = time.time()
    for si in range(c0, c1): enc.stdin.write(lay.frame(si).tobytes())
    enc.stdin.close(); enc.wait()
    if enc.returncode: raise RuntimeError(f"encoder failed on {path.name}")
    tmp.rename(path)
    return k, c1 - c0, time.time() - t0


def overlay(args):
    d = out_dir(args); d.mkdir(parents=True, exist_ok=True)
    N = len(json.loads(mf.META.read_text())["frames"])
    F0 = round(float(args.t0) * mf.FPS) if args.t0 is not None else 0
    F1 = min(N, round(float(args.t1) * mf.FPS)) if args.t1 is not None else N
    chunks = chunk_list(d, args.panel, F0, F1)
    todo = [c for c in chunks if not c[4]]
    keep = {c[3].name for c in chunk_list(d, args.panel)}
    stale = [p for p in d.glob("c*.mov") if p.name not in keep]
    print(f"[overlay] {mf.OW}x{mf.OH} @ {mf.FPS_N}/{mf.FPS_D} · {len(chunks)} chunks in range · {len(chunks) - len(todo)} up to date · "
          f"{len(todo)} to draw · {len(stale)} stale file(s) → {d}")
    if args.dry_run:
        for k, c0, c1, p, _ in todo: print(f"  draw  {p.name}  frames {c0}-{c1 - 1}  ({c0 / mf.FPS:.1f}-{c1 / mf.FPS:.1f} s)")
        for p in stale: print(f"  remove {p.name}")
        return
    for p in stale: p.unlink()
    for p in d.glob("*.part.mov"): p.unlink()
    if not todo: print("[overlay] nothing to draw"); return
    jobs = max(1, min(args.jobs or max(1, (os.cpu_count() or 4) - 2), len(todo)))
    cfg = dict(video=str(mf.VIDEO) if mf.VIDEO else None, meta=str(mf.META), out=str(mf.OUT), size=(mf.OW, mf.OH), lang=mf.LANG, panel=args.panel)
    t0 = time.time(); total = sum(c[2] - c[1] for c in todo); done = 0
    with ProcessPoolExecutor(jobs, initializer=_init, initargs=(cfg,)) as ex:
        futs = [ex.submit(_render_chunk, k, c0, c1, p, args.codec) for k, c0, c1, p, _ in todo]
        for fu in as_completed(futs):
            k, n, dt = fu.result(); done += n; el = time.time() - t0
            print(f"  chunk {k:03d} done ({n / dt:.1f} fps in its worker) · {done}/{total} frames · {done / el:.1f} fps overall · "
                  f"~{(total - done) / max(done / el, 1e-6) / 60:.1f} min left", flush=True)
    print(f"[overlay] {total} frames in {(time.time() - t0) / 60:.1f} min with {jobs} workers ({total / (time.time() - t0):.1f} fps)")


def test(args):
    lay = Layer(panel=args.panel); si = int(float(args.test) * mf.FPS)
    src = args.base or mf.VIDEO
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{si / mf.FPS:.4f}", "-i", str(src), "-frames:v", "1",
                        "-vf", f"scale={mf.OW}:{mf.OH}:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True)
    bg = np.frombuffer(p.stdout, np.uint8).reshape(mf.OH, mf.OW, 3).astype(np.float32)
    t0 = time.time(); o = lay.frame(si).copy(); ms = (time.time() - t0) * 1000
    if args.panel:
        full = np.zeros((mf.OH, mf.OW, 4), np.uint8); full[lay.DY:lay.DY + lay.dash.H, lay.DX:lay.DX + lay.dash.W] = o; o = full
    a = o[..., 3:].astype(np.float32) / 255
    img = (bg * (1 - a) + o[..., :3] * a).astype(np.uint8)
    d = out_dir(args); d.mkdir(parents=True, exist_ok=True)
    out = d / f"test_{args.test}s.jpg"; cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"{out}  (layer {ms:.0f} ms)")


def cli(argv=None):
    ap = argparse.ArgumentParser(description="Draw the telemetry overlay layer (transparent video) for composite.py.")
    ap.add_argument("video", help="source video (its size / fps are used); pass --meta if the json is not next to it")
    ap.add_argument("--meta", help="metadata exported by the analyzer page (default: VIDEO.json)")
    ap.add_argument("--lang", default="en", help="overlay labels: en | zh")
    ap.add_argument("--panel", action="store_true", help="dashboard only (no skeleton / skier box)")
    ap.add_argument("--size", help="output WxH (default: source size, max 3840 wide)")
    ap.add_argument("--out-dir", help="chunk folder (default: <video folder>/<name>_overlay_<lang>)")
    ap.add_argument("-j", "--jobs", type=int, help="parallel workers (default: cores − 2)")
    ap.add_argument("--from", dest="t0", help="only chunks overlapping this range (seconds)")
    ap.add_argument("--to", dest="t1")
    ap.add_argument("--codec", choices=["qtrle", "prores"], default="qtrle")
    ap.add_argument("--dry-run", action="store_true", help="list the chunks that would be drawn / removed")
    ap.add_argument("--test", help="write one composited still at this time (s) and exit")
    ap.add_argument("--base", help="--test: background video (default: the source)")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = cli(); mf.LANG = a.lang
    mf.configure(video=a.video, meta=a.meta, size=tuple(int(v) for v in a.size.lower().split("x")) if a.size else None)
    test(a) if a.test else overlay(a)
