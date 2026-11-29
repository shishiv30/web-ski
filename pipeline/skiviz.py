# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["opencv-python-headless", "numpy", "pillow"]
# ///
"""
web-ski core: metadata loading (Run), telemetry overlay drawing (skier box / skeleton / CoM trail / floating label,
dashboard, title card) and the beat-synced edit (plan / render). Used by overlay.py, edit.py, composite.py.

Nothing here is tied to one video: call configure(video=..., meta=...) first. Source size and frame rate come from the
metadata (exported by the analyzer page) and are checked against the video with ffprobe; the output size defaults to
the source size (or 3840 wide when the source is larger than 4K, e.g. GoPro 5.3K).
"""
import json, math, random, subprocess, sys, time
from functools import lru_cache
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

import platform
from fractions import Fraction

HERE = Path(__file__).resolve().parent
# ---- set by configure() ----
VIDEO = MUSIC = META = BEATS = None
OUT = Path.cwd()                  # where outputs go (default: next to the video)
FPS_N, FPS_D = 30000, 1001
FPS = FPS_N / FPS_D
OW, OH = 3840, 2160               # output size
SRC_W, SRC_H = 5312, 2988         # source video size (metadata pixel coords)
H_MIN = 1620                      # tightest crop height for the edit (≤1.33× upscale)
MAC = platform.system() == "Darwin"
HWDEC = ["-hwaccel", "videotoolbox"] if MAC else []
HEVC = ["-c:v", "hevc_videotoolbox", "-tag:v", "hvc1"] if MAC else ["-c:v", "libx265", "-preset", "medium", "-tag:v", "hvc1"]


def probe(path):
    """ffprobe → dict(width, height, fps_n, fps_d, frames, duration)."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate,nb_frames,duration:format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True)
    j = json.loads(out.stdout); s = j["streams"][0]
    fr = Fraction(s["r_frame_rate"]); dur = float(s.get("duration") or j.get("format", {}).get("duration") or 0)
    n = int(s["nb_frames"]) if s.get("nb_frames", "N/A") not in ("N/A", None) else round(dur * fr)
    return dict(width=int(s["width"]), height=int(s["height"]), fps_n=fr.numerator, fps_d=fr.denominator, frames=n, duration=dur)


def default_size(w, h):
    """Output size: the source size, or 3840 wide (even numbers) when the source is wider than 4K."""
    if w <= 3840: return w - w % 2, h - h % 2
    oh = round(h * 3840 / w); return 3840, oh - oh % 2


def configure(video=None, meta=None, music=None, beats=None, out_dir=None, size=None, check=True):
    """Point the module at one video + its metadata; sets source / output size and the exact frame rate."""
    global VIDEO, MUSIC, META, BEATS, OUT, FPS_N, FPS_D, FPS, OW, OH, SRC_W, SRC_H, H_MIN, HUD_SCALE
    VIDEO = Path(video).expanduser() if video else None
    META = Path(meta).expanduser() if meta else (VIDEO.with_suffix(".json") if VIDEO else None)
    if META is None or not META.exists(): raise SystemExit(f"metadata not found: {META} (export it from the analyzer page)")
    MUSIC = Path(music).expanduser() if music else None
    BEATS = Path(beats).expanduser() if beats else (MUSIC.with_suffix(".beats.json") if MUSIC else None)
    OUT = Path(out_dir).expanduser() if out_dir else (VIDEO.parent if VIDEO else META.parent)
    mv = json.loads(META.read_text()).get("video") or {}
    SRC_W, SRC_H = int(mv.get("width") or 0), int(mv.get("height") or 0)
    fr = Fraction(mv["fps"]).limit_denominator(1001) if mv.get("fps") else Fraction(30000, 1001)
    if VIDEO and check:
        p = probe(VIDEO); vf = Fraction(p["fps_n"], p["fps_d"])
        if SRC_W and (p["width"], p["height"]) != (SRC_W, SRC_H):
            raise SystemExit(f"metadata is for {SRC_W}x{SRC_H} but {VIDEO.name} is {p['width']}x{p['height']}")
        if abs(float(vf) - float(fr)) > 1e-3:
            raise SystemExit(f"metadata fps {float(fr):.3f} ≠ video fps {float(vf):.3f}")
        if mv.get("frames") and abs(p["frames"] - mv["frames"]) > 2:
            raise SystemExit(f"metadata has {mv['frames']} frames, video has {p['frames']}")
        SRC_W, SRC_H, fr = p["width"], p["height"], vf
    if not SRC_W: raise SystemExit("metadata has no video size; pass the video too")
    FPS_N, FPS_D = fr.numerator, fr.denominator; FPS = FPS_N / FPS_D
    OW, OH = size or default_size(SRC_W, SRC_H)
    H_MIN = SRC_H * 0.542
    HUD_SCALE = 2.2 * OW / 3840
FRAC = {0: 0.085, 1: 0.095, 2: 0.11, 3: 0.12}   # skier body height / crop height by music level (bigger = closer)
HERO_FRAC = 0.13
BEATS_PER_SHOT = {0: 4, 1: 4, 2: 4, 3: 2}
N_HERO = 5
HUD_SCALE = 2.2                   # dashboard: page CSS px → output px (scaled with the output width)
BITRATE = "45M"

# page colours (BGR for OpenCV, RGB for PIL)
HEX = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
BGR = lambda h: HEX(h)[::-1]
C_SPEED, C_SLOPE, C_WIND, C_LEAN, C_G = "#22d3ee", "#a3e635", "#c084fc", "#fb923c", "#f472b6"
C_DET, C_INTERP, C_NONE = "#22d3ee", "#fbbf24", "#ef4444"
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
         (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32), (0, 11), (0, 12)]
JOINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32]
RADAR = ["Slope", "Turn", "Snow hardness", "Complexity", "Crouch", "Fore-aft", "Lean", "Stability"]
QNAME = {"det": "Detected", "interp": "Interp", "hold": "Hold", "none": "None", "pend": "Pending"}
# labels saved by the earlier Chinese UI
LEGACY = {"直滑": "Straight", "小回转": "Short turn", "中回转": "Medium turn", "大回转": "Long turn", "软雪/粉雪": "Soft/powder",
          "压雪": "Groomed", "硬雪": "Hardpack", "冰面/搓板": "Ice/chatter", "简单": "Simple", "一般": "Moderate", "复杂": "Complex",
          "非常复杂": "Very complex"}

# ---- language (--lang zh): overlay labels + opening title ----
LANG = "en"
ZH = {"TELEMETRY": "遥测", "PEAK": "峰值", "AVG": "平均", "NOW": "现在", "TERRAIN": "地形", "POSTURE": "姿态", "— Current": "— 当前",
      "··· Run average": "··· 全程平均", "Slope": "坡度", "Wind": "风速", "Distance": "距离", "Source": "来源", "Turn": "弯型",
      "Snow hardness": "雪面硬度", "Complexity": "复杂度", "Crouch": "下蹲", "Fore-aft": "前后偏移", "Lean": "内倾", "Stability": "稳定性",
      "CoM": "重心高", "R": "右", "L": "左", "Stable": "稳", "Fair": "一般", "Wobbly": "晃动", "Straight": "直滑", "Short turn": "小回转",
      "Medium turn": "中回转", "Long turn": "大回转", "Soft/powder": "软雪/粉雪", "Groomed": "压雪", "Hardpack": "硬雪", "Ice/chatter": "冰面/搓板",
      "Simple": "简单", "Moderate": "一般", "Complex": "复杂", "Very complex": "非常复杂", "Detected": "识别", "Interp": "补间", "Hold": "外推",
      "None": "无", "Pending": "未分析", "SPD": "速度", "SLP": "坡度", "LEAN": "倾角", "Interpolated": "补间估算", "LOCK": "锁定"}
TITLE = {"en": ("{trail}", "Peak {peak:.0f} km/h · {km:.1f} km"), "zh": ("{trail}", "最高 {peak:.0f} km/h · {km:.1f} km")}
TITLE_TEXT = None                 # (main, sub) override, e.g. from edit.py --title
MUSIC_LEN = None                  # cut the music to this many seconds (edit.py --length)


def tr(s): return ZH.get(s, s) if LANG == "zh" and s is not None else s


# ======================= Data =======================
def gsmooth(x, sig):
    """Gaussian smoothing that ignores NaN gaps (output NaN where no data nearby)."""
    if sig < 0.5: return x.copy()
    r = int(sig * 3); w = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
    ok = np.isfinite(x); v = np.where(ok, x, 0.0)
    num = np.convolve(np.pad(v, r), w, "valid"); den = np.convolve(np.pad(ok.astype(float), r), w, "valid")
    out = num / np.maximum(den, 1e-9); out[den < 0.15 * w.sum()] = np.nan
    return out


def fill(x):
    ok = np.isfinite(x)
    if not ok.any(): return np.zeros_like(x)
    i = np.arange(len(x)); return np.interp(i, i[ok], x[ok])


class Run:
    def __init__(self):
        meta = json.loads(META.read_text())
        self.frames = meta["frames"]; self.N = len(self.frames)
        st = meta.get("settings") or {}
        self.trail = str(st.get("trail") or "").split(" (")[0]
        self.a0 = int(st.get("startF") or 0); self.a1 = int(min(self.N - 1, st.get("endF") or self.N - 1))
        if not any(f.get("pose") for f in self.frames):
            print("! metadata has no solved skeleton (\"pose\"): re-export it from the ski-analyzer page. Using raw detections.")
        N = self.N
        self.q = [f.get("q") or "none" for f in self.frames]
        self.L = [np.array(f["pose"], float) if f.get("pose") else (np.array(f["lm"], float) if f.get("lm") else None) for f in self.frames]
        self.m = []
        for f in self.frames:
            m = dict(f.get("metrics") or {})
            for k in ("turnType", "hardType", "cxType"):
                if m.get(k) in LEGACY: m[k] = LEGACY[m[k]]
            self.m.append(m)
        cx, cy, bp = np.full(N, np.nan), np.full(N, np.nan), np.full(N, np.nan)
        for i, f in enumerate(self.frames):
            m, L = self.m[i], self.L[i]
            if L is not None:
                c = L[[11, 12, 23, 24], :2].mean(0); cx[i], cy[i] = c
            elif m.get("com") and m["com"][0] is not None:
                cx[i], cy[i] = m["com"]
            elif f.get("box"):
                b = f["box"]; cx[i], cy[i] = b[0] + b[2] / 2, b[1] + b[3] * 0.48
            if m.get("bp"): bp[i] = m["bp"]
        # virtual camera: heavily smoothed so the crop glides
        self.cx = fill(gsmooth(fill(gsmooth(cx, FPS * 0.15)), FPS * 0.5))
        self.cy = fill(gsmooth(fill(gsmooth(cy, FPS * 0.15)), FPS * 0.6))
        self.bp = fill(gsmooth(bp, FPS * 1.0))
        good = np.array([1.0 if q == "det" else 0.45 if q in ("interp", "hold") else 0.0 for q in self.q])
        size = np.clip((np.nan_to_num(bp, nan=0) - 40) / 140, 0.15, 1.0)
        self.good = fill(gsmooth(good * size, FPS * 1.5))
        self.speed = np.array([m.get("speed") if m.get("speed") is not None else np.nan for m in self.m])
        self.lean = np.array([m.get("lean") if m.get("lean") is not None else np.nan for m in self.m])
        s = meta.get("stats") or {}
        sp = self.speed[self.a0:self.a1 + 1]
        self.peak = s.get("peak") or float(np.nanmax(sp)); self.avg = s.get("avg") or float(np.nanmean(sp))
        self.radar_avg = s.get("radarAvg") or list(np.nanmean([radar_vals(m) for m in self.m if m], 0))


def radar_vals(m):
    cl = lambda v: max(0.0, min(100.0, v))
    g = lambda k: m.get(k) if m.get(k) is not None else 0
    return [cl(g("slope") / 40 * 100), g("turn"), g("hard"), g("complex"), g("crouch"),
            cl(abs(g("offX")) / 25 * 100), cl(abs(g("lean")) / 30 * 100), g("stab")]


# ======================= Planning =======================
def level_at(music, t):
    for s in music["sections"]:
        if s["t0"] - 1e-3 <= t < s["t1"]: return s["level"]
    return 0


def build_slots(music):
    beats = music["beats"]; bt = [b["t"] for b in beats]; dur = music["duration"]
    ph = music["downbeat_phase"]
    sec_starts = sorted({min(range(len(bt)), key=lambda i: abs(bt[i] - s["t0"])) for s in music["sections"]})
    first = ph + 8
    slots = [dict(t0=0.0, t1=bt[first])]
    i, pat = first, 0
    while i < len(bt):
        lvl = level_at(music, bt[i] + 1e-3); n = BEATS_PER_SHOT[lvl]
        if lvl == 2: n = [4, 4, 2, 2][pat % 4]; pat += 1
        nxt = [s for s in sec_starts if s > i]
        j = min(i + n, nxt[0] if nxt and nxt[0] - i >= 2 else 10 ** 9, len(bt))
        slots.append(dict(t0=bt[i], t1=bt[j] if j < len(bt) else dur, level=lvl, downbeat=beats[i]["downbeat"],
                          accent=beats[i]["accent"], section_start=i in sec_starts))
        i = j
    slots[0].update(level=0, downbeat=True, accent=False, section_start=True)
    if slots[-1]["t1"] - slots[-1]["t0"] < 1.0:
        slots[-2]["t1"] = slots[-1]["t1"]; slots.pop()
    slots[-1]["t1"] = dur
    return slots


def ramp_speed(p):
    """Highlight speed ramp: normal for the first 30%, then easing down to 0.35× slow motion."""
    if p < 0.3: return 1.0
    q = min(1, (p - 0.3) / 0.15)
    return 1.0 - 0.65 * (q * q * (3 - 2 * q))


def ramp_src_len(out_d, n=200):
    return sum(ramp_speed(i / n) for i in range(n)) / n * out_d


def choose_fx(j, s, prev, hero):
    lvl = s["level"]
    if j == 0: return ["fadein"]
    if hero: return ["flash", "shake", "slowmo"]
    plvl = prev["level"]
    if s["section_start"] and lvl == 3: return ["flash", "glitch", "shake", "punch", "pulse"]
    if s["section_start"] and lvl > plvl: return ["whip", "punch"]
    if lvl == 0: return ["dissolve", "kenburns"] if plvl <= 1 else ["flash", "kenburns"]
    if lvl == 1: return [["whip"], ["dissolve"]][j % 2] + ["kenburns"]
    if lvl == 2:
        if s["accent"]: return ["flash", "punch"]
        if s["downbeat"] and j % 3 == 0: return ["whip"]
        return ["punch"] if s["downbeat"] else ["cut"]
    fx = ["punch", "pulse"]
    if s["accent"]: fx += ["glitch", "shake"]
    elif s["downbeat"] and j % 4 == 0: fx = ["whip", "pulse"]
    elif j % 5 == 0: fx += ["glitch"]
    return fx


def plan(run=None):
    run = run or Run()
    music = json.loads(BEATS.read_text())
    if MUSIC_LEN and MUSIC_LEN < music["duration"]:            # cut the music (and the edit) to this length
        L = MUSIC_LEN; music["duration"] = L
        music["beats"] = [b for b in music["beats"] if b["t"] < L - 0.5]
        music["sections"] = [dict(x, t1=min(x["t1"], L)) for x in music["sections"] if x["t0"] < L]
    slots = build_slots(music)
    # highlights: climax section starts first, then accents inside climaxes; each swallows the next slot
    cand = [k for k, s in enumerate(slots) if s.get("level") == 3 and k + 1 < len(slots)]
    order = [k for k in cand if slots[k]["section_start"]] + [k for k in cand if slots[k]["accent"]] + cand[::3]
    hero = []
    for k in order:
        if k not in hero and all(abs(k - h) > 4 for h in hero): hero.append(k)
        if len(hero) >= N_HERO: break
    for k in sorted(hero, reverse=True):
        slots[k]["t1"] = slots[k + 1]["t1"]; slots.pop(k + 1)
    hero_set = {k - sum(1 for h in hero if h < k) for k in hero}
    for k, s in enumerate(slots):
        s["hero"] = k in hero_set
        s["src_len"] = ramp_src_len(s["t1"] - s["t0"]) if s["hero"] else s["t1"] - s["t0"]

    # map output time → run time through the cumulative "watchability" so good stretches get more screen time
    a0, a1 = run.a0, run.a1
    w = run.good[a0:a1 + 1] ** 1.5 + 0.02
    cw = np.concatenate([[0], np.cumsum(w)]); cw /= cw[-1]
    T = music["duration"]; total_src = sum(s["src_len"] for s in slots)
    if total_src > (a1 - a0) / FPS * 0.97:
        raise SystemExit(f"run ({(a1 - a0) / FPS:.0f}s) is shorter than the cut needs ({total_src:.0f}s): pass --length to cut the music shorter")
    starts = []
    for s in slots:
        mid = (s["t0"] + s["t1"]) / 2 / T
        c = a0 + float(np.interp(mid, cw, np.arange(len(cw))))
        if s["hero"]:      # land the slow part on the most leaned-over, well-seen moment within ±3 s
            r = int(FPS * 3); lo, hi = int(max(a0, c - r)), int(min(a1, c + r))
            score = np.nan_to_num(np.abs(run.lean[lo:hi])) * run.good[lo:hi] + 0.15 * np.nan_to_num(run.speed[lo:hi])
            pk = lo + int(np.argmax(score)) if hi > lo else c
            starts.append(pk / FPS - s["src_len"] * 0.55)
        else:
            starts.append(c / FPS - s["src_len"] / 2)
    # keep shooting order without overlap, inside the run
    t_min, t_max = a0 / FPS + 0.05, a1 / FPS - 0.05
    for k in range(len(slots)):
        lo = t_min if k == 0 else starts[k - 1] + slots[k - 1]["src_len"]
        starts[k] = max(starts[k], lo)
    for k in range(len(slots) - 1, -1, -1):
        hi = t_max - slots[k]["src_len"] if k == len(slots) - 1 else starts[k + 1] - slots[k]["src_len"]
        starts[k] = min(starts[k], hi)
    shots, prev = [], None
    for j, (s, st) in enumerate(zip(slots, starts)):
        s["fx"] = choose_fx(j, s, prev, s["hero"]); prev = s
        shots.append(dict(k=j, out_t0=round(s["t0"], 3), out_t1=round(s["t1"], 3), f0=round(s["t0"] * FPS), f1=round(s["t1"] * FPS),
                          level=s["level"], src_t0=round(st, 3), src_len=round(s["src_len"], 3), hero=s["hero"], fx=s["fx"]))
    edl = dict(fps=FPS, size=[OW, OH], video=str(VIDEO), music=str(MUSIC), duration=T, tempo=music["tempo"], shots=shots)
    (OUT / f"{VIDEO.stem}_edl.json").write_text(json.dumps(edl, indent=1))
    return edl, music, run


# ======================= Framing / decoding =======================
def window(run, ts, frac, zoom=1.0):
    i = int(min(run.N - 1, max(0, round(ts * FPS))))
    H = min(SRC_H, max(H_MIN, run.bp[i] / frac)) / zoom
    H = max(H, 1080.0); W = H * OW / OH
    x0 = min(max(0, run.cx[i] - W / 2), SRC_W - W); y0 = min(max(0, run.cy[i] - H * 0.55), SRC_H - H)
    return x0, y0, W, H


class Reader:
    """Sequentially decode a fixed crop over [n0, n1]; keep only the latest 2 frames."""
    def __init__(self, n0, n1, box):
        self.x, self.y, self.w, self.h = box
        ss = (n0 - 0.25) / FPS
        cmd = ["nice", "-n", "5", "ffmpeg", "-v", "error", *HWDEC, "-ss", f"{max(0, ss):.4f}", "-i", str(VIDEO),
               "-frames:v", str(n1 - n0 + 2), "-an", "-sn", "-dn",
               "-vf", f"crop={self.w}:{self.h}:{self.x}:{self.y}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=self.w * self.h * 3)
        self.n = self.w * self.h * 3; self.idx = -1; self.buf = {}; self.last = None

    def get(self, i):
        while self.idx < i:
            raw = self.p.stdout.read(self.n)
            if len(raw) < self.n: break
            self.idx += 1
            self.buf[self.idx] = np.frombuffer(raw, np.uint8).reshape(self.h, self.w, 3)
            self.buf.pop(self.idx - 2, None); self.last = self.buf[self.idx]
        return self.buf.get(i, self.last)

    def close(self):
        try: self.p.stdout.close()
        except Exception: pass
        self.p.kill(); self.p.wait()


# ======================= Effects / grade =======================
def warp(img, z=1.0, tx=0.0, ty=0.0):
    if abs(z - 1) < 1e-3 and abs(tx) < 0.5 and abs(ty) < 0.5: return img
    M = np.float32([[z, 0, (1 - z) * OW / 2 + tx], [0, z, (1 - z) * OH / 2 + ty]])
    return cv2.warpAffine(img, M, (OW, OH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def hblur(img, k):
    k = int(k); return img if k < 3 else cv2.blur(img, (k, 1))


def glitch(img, amt, rng):
    if amt <= 0.05: return img
    d = int(36 * amt); out = img.copy()
    out[:, :, 2] = np.roll(img[:, :, 2], d, axis=1); out[:, :, 0] = np.roll(img[:, :, 0], -d, axis=1)
    for _ in range(int(6 * amt)):
        y = rng.randint(0, OH - 80); hgt = rng.randint(16, 120); s = rng.randint(-160, 160)
        out[y:y + hgt] = np.roll(out[y:y + hgt], int(s * amt), axis=1)
    return out


def ease_out(p): return 1 - (1 - p) ** 3


def wb_gain(img):
    """Brightest 25% of snow in the lower 2/3 as white reference → BGR gains (limited, keeps a slight cool tone)."""
    small = cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA)[60:]
    lum = small.mean(axis=2); ref = small[lum >= np.percentile(lum, 75)].reshape(-1, 3).astype(np.float32).mean(axis=0)
    g = ref.mean() / np.maximum(ref, 1); g = 1 + (g - 1) * 0.85
    bright = np.clip(235 / max(1.0, float((ref * g).mean())), 1.0, 1.35)
    return np.clip(g * bright, 0.6, 1.8).astype(np.float32)


_ramp = np.arange(256, dtype=np.float32)


def grade(img, gain, vig):
    """White balance + contrast 1.06 via one LUT per channel, then vignette."""
    lut = np.stack([np.clip((_ramp * gain[c] - 128) * 1.06 + 128, 0, 255) for c in range(3)], 1).astype(np.uint8).reshape(256, 1, 3)
    return cv2.multiply(cv2.LUT(img, lut), vig, scale=1 / 255)


def make_vignette():
    y, x = np.mgrid[0:OH, 0:OW].astype(np.float32)
    r = np.hypot((x - OW / 2) / (OW / 2), (y - OH / 2) / (OH / 2)) / math.sqrt(2)
    v = (255 * (1 - 0.32 * np.clip(r, 0, 1) ** 2.2)).astype(np.uint8)
    return cv2.merge([v, v, v])


# ======================= Drawing helpers =======================
FONT_DIR = Path("/System/Library/Fonts")
# non-macOS fallbacks (any of these that exists is used for every style)
FALLBACK_FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf",
                  "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "C:/Windows/Fonts/arial.ttf"]


@lru_cache(None)
def font(kind, size):
    size = max(6, int(round(size)))
    try:
        if kind == "mono": f = ImageFont.truetype(str(FONT_DIR / "SFNSMono.ttf"), size); f.kind = kind; return f
        if kind == "monob": f = ImageFont.truetype(str(FONT_DIR / "Menlo.ttc"), size, index=1); f.kind = kind; return f
        if kind == "sansb": f = ImageFont.truetype(str(FONT_DIR / "HelveticaNeue.ttc"), size, index=1)
        elif kind in ("cjk", "cjkb"): f = ImageFont.truetype(str(FONT_DIR / "Hiragino Sans GB.ttc"), size, index=1 if kind == "cjkb" else 0)
        else: f = ImageFont.truetype(str(FONT_DIR / "HelveticaNeue.ttc"), size, index=0)
    except Exception:
        for p in FALLBACK_FONTS:
            if Path(p).exists():
                f = ImageFont.truetype(p, size); f.kind = kind; return f
        return ImageFont.load_default(size)
    f.kind = kind
    return f


def has_cjk(s): return any("\u2e80" <= ch <= "\u9fff" or "\uff00" <= ch <= "\uffef" for ch in s)


ALIGN = {"left": "ls", "right": "rs", "center": "ms"}


def cjk_font(s, f):
    """Swap to the Chinese font (same size, bold if the original was bold) when the text has CJK characters."""
    if not has_cjk(s): return f
    return font("cjkb" if getattr(f, "kind", "") in ("monob", "sansb") else "cjk", f.size)


class Texts:
    """Collect text draws (canvas-style: x, baseline y, textAlign) and render them in one PIL pass."""
    def __init__(self): self.items = []
    def add(self, x, y, s, f, rgb, a=1.0, align="left"):
        s = str(s); self.items.append((x, y, s, cjk_font(s, f), rgb, a, align))
    def width(self, s, f): return cjk_font(str(s), f).getlength(str(s))
    def render(self, img, x0=0, y0=0):
        """Draw onto img (whose top-left sits at x0, y0 in frame coords); only the area the text covers is converted."""
        if not self.items: return img
        H, W = img.shape[:2]; bx0, by0, bx1, by1 = W, H, 0, 0
        for x, y, s, f, rgb, a, al in self.items:
            l, t, r, b = f.getbbox(s, anchor=ALIGN[al])
            bx0, by0 = min(bx0, int(x - x0 + l) - 2), min(by0, int(y - y0 + t) - 2)
            bx1, by1 = max(bx1, int(x - x0 + r) + 3), max(by1, int(y - y0 + b) + 3)
        bx0, by0, bx1, by1 = max(0, bx0), max(0, by0), min(W, bx1), min(H, by1)
        if bx1 <= bx0 or by1 <= by0: return img
        pil = Image.fromarray(cv2.cvtColor(img[by0:by1, bx0:bx1], cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(pil, "RGBA")
        for x, y, s, f, rgb, a, al in self.items:
            d.text((x - x0 - bx0, y - y0 - by0), s, font=f, fill=tuple(rgb) + (int(255 * a),), anchor=ALIGN[al])
        img[by0:by1, bx0:bx1] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        return img


SH = 4                    # cv2 sub-pixel shift (coordinates × 16)
P = lambda x, y: (int(round(x * 16)), int(round(y * 16)))


def line(img, a, b, col, w): cv2.line(img, P(*a), P(*b), col, max(1, int(round(w))), cv2.LINE_AA, SH)


def dline(img, a, b, col, w, dash):
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    if L < 1e-6 or dash <= 0: return
    n = max(1, int(L / (dash * 2)))
    for k in range(n):
        p0, p1 = k * 2 * dash / L, min(1, (k * 2 + 1) * dash / L)
        line(img, (a[0] + (b[0] - a[0]) * p0, a[1] + (b[1] - a[1]) * p0), (a[0] + (b[0] - a[0]) * p1, a[1] + (b[1] - a[1]) * p1), col, w)


def dot(img, c, r, col): cv2.circle(img, P(*c), int(round(r * 16)), col, -1, cv2.LINE_AA, SH)


def arc(img, c, r, a0, a1, col, w):
    """Canvas-style arc (radians, clockwise in image coords)."""
    if a1 <= a0: return
    n = max(2, int((a1 - a0) / 0.03)); t = np.linspace(a0, a1, n)
    pts = np.stack([c[0] + np.cos(t) * r, c[1] + np.sin(t) * r], 1)
    cv2.polylines(img, [np.round(pts * 16).astype(np.int32)], False, col, max(1, int(round(w))), cv2.LINE_AA, SH)


def blend(dst, src, a, mask=None):
    """dst ← dst·(1−a) + src·a (optionally only where mask)."""
    if mask is None: cv2.addWeighted(src, a, dst, 1 - a, 0, dst); return dst
    out = cv2.addWeighted(src, a, dst, 1 - a, 0); np.copyto(dst, out, where=mask[..., None] > 0); return dst


def mix(c1, c2, t): return tuple(int(round(a + (b - a) * t)) for a, b in zip(c1, c2))


def fx1(v, d=1): return "--" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{d}f}"


def rrect_mask(w, h, r):
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (r, 0), (w - r, h), 255, -1); cv2.rectangle(m, (0, r), (w, h - r), 255, -1)
    for cx, cy in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)): cv2.circle(m, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return m


# ======================= Overlay on the skier (moves with the picture) =======================
def draw_skier(img, run, si, tf, T, bounds=None):
    """Skeleton + lock box + CoM trail + floating SPD/SLP/LEAN label, like the analyzer page. tf maps source px → canvas px.
    bounds: the output frame's edges in canvas coords (x0, y0, x1, y1) when img is only a region of the frame."""
    FX0, FY0, FX1, FY1 = bounds or (0, 0, OW, OH); CH, CW = img.shape[:2]
    L, m, q = run.L[si], run.m[si], run.q[si]
    lw = OW / 500; LN = 3; PT = 3.5
    fs = OW / 80
    f = run.frames[si]
    box = f.get("box")
    if box is None and L is not None:
        xs, ys = L[:, 0], L[:, 1]; box = [xs.min(), ys.min(), xs.max() - xs.min(), ys.max() - ys.min()]
    ov = img.copy(); dirty = False
    if box is not None:      # lock box: alpha 0.2, ~2 css px
        x0, y0 = tf(box[0], box[1]); x1, y1 = tf(box[0] + box[2], box[1] + box[3])
        w, h = x1 - x0, y1 - y0; l = min(w, h) * 0.22; col = BGR(C_DET if q == "det" else C_INTERP); bw = 5
        for a, b, c in (((x0, y0 + l), (x0, y0), (x0 + l, y0)), ((x1 - l, y0), (x1, y0), (x1, y0 + l)),
                        ((x1, y1 - l), (x1, y1), (x1 - l, y1)), ((x0 + l, y1), (x0, y1), (x0, y1 - l))):
            line(ov, a, b, col, bw); line(ov, b, c, col, bw)
        blend(img, ov, 0.2); T.add(x0, y0 - fs * 0.35, tr("LOCK"), font("monob", fs * 0.75), HEX(C_DET if q == "det" else C_INTERP), 0.2)
        ov = img.copy()
    # CoM trail (last 0.5 s; longer trails smear across camera pans)
    r = int(FPS * 0.5)
    for j in range(max(1, si - r), si + 1):
        a, b = run.m[j - 1].get("com"), run.m[j].get("com")
        if not a or not b or a[0] is None or b[0] is None: continue
        t = (1 - (si - j) / r) * 0.9
        line(ov, tf(*a), tf(*b), mix((0, 0, 0), BGR(C_SPEED), 1), LN); dirty = True
    if L is None:
        if dirty: blend(img, ov, 0.5)
        return
    interp = q != "det"; col = BGR(C_INTERP) if interp else (255, 255, 255)
    vis = L[:, 2] if L.shape[1] > 2 else np.ones(len(L))
    for a, b in BONES:
        if vis[a] < .25 or vis[b] < .25: continue
        (dline if interp else lambda im, p, q2, c, w: line(im, p, q2, c, w))(ov, tf(*L[a, :2]), tf(*L[b, :2]), col, LN, *([LN * 3] if interp else []))
    for j in JOINTS:
        if vis[j] >= .25: dot(ov, tf(*L[j, :2]), PT, BGR(C_INTERP) if interp else BGR(C_DET))
    com = L[[11, 12, 23, 24], :2].mean(0); ank = L[[27, 28], :2].mean(0)
    bp = m.get("bp") or float(np.linalg.norm(L[0, :2] - ank))
    skx = sky = 0.0
    if m.get("ski") is not None:                      # smoothed ski axis from the analyzer (degrees)
        skx, sky = math.cos(math.radians(m["ski"])), math.sin(math.radians(m["ski"]))
    else:
        for hh, tt in ((29, 31), (30, 32)):
            ux, uy = L[tt, 0] - L[hh, 0], L[tt, 1] - L[hh, 1]
            if ux < 0: ux, uy = -ux, -uy
            skx += ux; sky += uy
    sl = math.hypot(skx, sky) or 1; ln = bp * 0.55
    line(ov, tf(ank[0] - skx / sl * ln, ank[1] - sky / sl * ln), tf(ank[0] + skx / sl * ln, ank[1] + sky / sl * ln), BGR(C_SLOPE), LN)
    A, Cm = tf(*ank), tf(*com); R = abs(tf(ank[0] + bp * 0.55, 0)[0] - A[0])
    dline(ov, A, (A[0], A[1] - R * 1.25), (255, 255, 255), LN, LN * 3)
    line(ov, A, Cm, BGR(C_LEAN), LN)
    if m.get("lean") is not None:
        a0 = -math.pi / 2; a1 = a0 + math.radians(m["lean"]); arc(ov, A, R * 0.45, min(a0, a1), max(a0, a1), BGR(C_LEAN), LN)
    dot(ov, Cm, PT, BGR(C_LEAN))
    blend(img, ov, 0.55)
    # floating label (alpha 0.8)
    top = min(tf(*L[j, :2])[1] for j in (0, 11, 12, 15, 16))
    rows = [(tr("SPD"), f"{fx1(m.get('speed'))} km/h" if m.get("speed") is not None else "--", C_SPEED),
            (tr("SLP"), f"{fx1(m.get('slope'))}°", C_SLOPE), (tr("LEAN"), f"{fx1(m.get('lean'))}°", C_LEAN)]
    bw, bh = fs * 9.5, fs * 1.35 * len(rows) + fs * 0.6
    bx = min(Cm[0] + fs * 1.5, FX1 - bw - 6); by = max(FY0 + 6, top - bh - fs * 0.4)
    x0, y0, x1, y1 = int(bx), int(by), int(bx + bw), int(by + bh)
    if x1 <= max(0, FX0) or y1 <= max(0, FY0) or x0 >= min(CW, FX1) or y0 >= min(CH, FY1): return
    cx0, cy0 = max(0, x0), max(0, y0); roi = img[cy0:min(CH, y1), cx0:min(CW, x1)]
    full = rrect_mask(x1 - x0, y1 - y0, int(fs * 0.35))[cy0 - y0:cy0 - y0 + roi.shape[0], cx0 - x0:cx0 - x0 + roi.shape[1]]
    panel = roi.copy(); blend(panel, np.full_like(roi, (16, 10, 5)), 0.75, full)
    cv2.rectangle(panel, (x0 - cx0, y0 - cy0), (x1 - cx0 - 1, y1 - cy0 - 1), BGR(C_INTERP if interp else C_DET), 2, cv2.LINE_AA)
    blend(roi, panel, 0.8, full)
    for k, (kk, vv, cc) in enumerate(rows):
        yy = by + fs * 1.25 + k * fs * 1.35
        T.add(bx + fs * 0.5, yy, kk, font("monob", fs), (255, 255, 255), 0.55 * 0.8)
        T.add(bx + fs * 3.3, yy, vv, font("monob", fs), HEX(cc), 0.8)
    if interp: T.add(bx, by - fs * 0.3, tr("Interpolated"), font("sansb", fs * 0.8), HEX(C_INTERP), 0.8)


# ======================= Dashboard (fixed, top-right) =======================
class Dash:
    def __init__(self, run):
        self.run = run; s = HUD_SCALE; self.d = d = s
        self.pad = (int(7 * s), int(9 * s), int(6 * s))
        self.W = int(390 * s); self.cw = self.W - 2 * self.pad[1]
        self.hh = int(16 * s); self.sh = int(self.cw / 1.55); self.dh = int(36 * s); self.rh = int(self.cw / 1.12)
        self.H = self.pad[0] + self.hh + self.sh + self.dh + self.rh + self.pad[2]
        self.x = OW - int(OW * 0.014) - self.W; self.y = int(OH * 0.02)
        self.mask = rrect_mask(self.W, self.H, int(12 * s))
        # background gradient rgba(8,18,30,.58) → rgba(4,10,18,.42) at 160°
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        t = np.clip((xx * math.sin(math.radians(160)) - yy * math.cos(math.radians(160))) / (self.W * 0.34 + self.H * 0.94), 0, 1)
        self.bg = np.stack([30 + (18 - 30) * t, 18 + (10 - 18) * t, 8 + (4 - 8) * t], -1).astype(np.uint8)
        self.bga = (0.58 + (0.42 - 0.58) * t)[..., None].astype(np.float32)

    def draw(self, img, si, T):
        x, y, W, H, d = self.x, self.y, self.W, self.H, self.d
        roi = img[y:y + H, x:x + W]; base = roi.copy()
        panel = (roi.astype(np.float32) * (1 - self.bga) + self.bg.astype(np.float32) * self.bga).astype(np.uint8)
        # (backdrop blur of the page approximated by a light blur under the panel)
        panel = cv2.GaussianBlur(panel, (0, 0), 3)
        cv2.rectangle(panel, (0, 0), (W - 1, H - 1), mix((0, 0, 0), (255, 200, 120), 0.22), 1, cv2.LINE_AA)
        run, m = self.run, self.run.m[si]
        px, py = self.pad[1], self.pad[0]
        # header
        T.add(x + px, y + py + 11 * d, tr("TELEMETRY"), font("sansb", 10 * d), HEX(C_SPEED))
        T.add(x + W - px, y + py + 11 * d, f"F {si} · {si / FPS:.2f}s", font("mono", 10 * d), (255, 255, 255), align="right")
        oy = py + self.hh
        self.speed(panel, x + px, y + oy, px, oy, si, T)
        oy += self.sh
        # stats row
        for yy in (oy + 3 * d, oy + self.dh - 3 * d): cv2.line(panel, (px, int(yy)), (W - px, int(yy)), mix((20, 15, 10), (255, 200, 120), 0.14), 1)
        q = run.q[si]
        items = [(tr("Slope"), f"{fx1(m.get('slope'))}°", "", C_SLOPE), (tr("Wind"), fx1(m.get("wind")), "m/s", C_WIND),
                 ("G", (("+" if m["g"] >= 0 else "") + f"{m['g']:.2f}") if m.get("g") is not None else "--", "", C_G),
                 (tr("Distance"), fx1(m.get("dist"), 0), "m", "#e6f1ff"), (tr("Source"), tr(QNAME.get(q, "--")), "", None)]
        n = len(items); cwid = self.cw / n
        for k, (lab, val, unit, col) in enumerate(items):
            cx = x + px + (k * (self.cw - cwid) / (n - 1) if k else 0)
            al = "left" if k == 0 else "right" if k == n - 1 else "left"
            ax = x + W - px if k == n - 1 else cx
            T.add(ax, y + oy + 14 * d, lab, font("sans", 9 * d), (200, 225, 255), 0.6, align=al)
            if col is None:
                qc = {"det": C_DET, "interp": C_INTERP, "hold": C_INTERP}.get(q, "#f87171")
                tw = T.width(val, font("monob", 10 * d)); bx0 = int(ax - tw - 8 * d - x); by0 = int(oy + 18 * d)
                sub = panel[by0:by0 + int(14 * d), max(0, bx0):int(ax - x)]
                if sub.size: blend(sub, np.full_like(sub, BGR(qc)), 0.15)
                T.add(ax - 4 * d, y + oy + 29 * d, val, font("monob", 10 * d), HEX(qc), align="right")
            else:
                T.add(ax, y + oy + 29 * d, val, font("monob", 11 * d), HEX(col), align=al)
                if unit: T.add(ax + T.width(val, font("monob", 11 * d)) + 2 * d, y + oy + 29 * d, unit, font("sans", 8 * d), (200, 225, 255), 0.6)
        oy += self.dh
        self.radar(panel, x + px, y + oy, px, oy, si, T)
        # compose: panel inside the rounded rect, whole dashboard at 0.95
        np.copyto(roi, panel, where=self.mask[..., None] > 0)
        Tl = Texts(); Tl.items = [it for it in T.items if it[0] >= x and it[1] >= y and it[0] <= x + W and it[1] <= y + H]
        T.items = [it for it in T.items if it not in Tl.items]
        roi[:] = Tl.render(roi, x, y)
        cv2.addWeighted(roi, 0.95, base, 0.05, 0, roi)

    def speed(self, c, X0, Y0, ox, oy, si, T):
        run, d = self.run, self.d; W, H = self.cw, self.sh
        spd = run.m[si].get("speed"); peak = run.peak or 0; avg = run.avg
        mx = next((v for v in (10, 20, 40, 60, 80, 100, 140) if v >= peak * 1.1), 140)
        cx, R = W / 2, min(W * 0.27, H * 0.33); cy = 8 * d + R + 6 * d
        a0, a1 = math.pi * 0.8, math.pi * 2.2
        A = lambda v: a0 + (a1 - a0) * max(0, min(1, v / mx))
        o = lambda px_, py_: (ox + px_, oy + py_)
        arc(c, o(cx, cy), R, a0, a1, mix((20, 15, 10), (220, 170, 120), 0.16), 9 * d)
        for k in range(21):
            v = mx * k / 20; a = A(v); big = k % 5 == 0; r0, r1 = R + 7 * d, R + (14 if big else 10) * d
            col = mix((20, 15, 10), (255, 225, 200), 0.75 if big else 0.25)
            line(c, o(cx + math.cos(a) * r0, cy + math.sin(a) * r0), o(cx + math.cos(a) * r1, cy + math.sin(a) * r1), col, (1.6 if big else 1) * d)
            if big: T.add(X0 + cx + math.cos(a) * (R + 22 * d), Y0 + cy + math.sin(a) * (R + 22 * d) + 3 * d, f"{v:g}", font("mono", 8.5 * d), (200, 225, 255), 0.7, "center")
        if spd is not None:
            stops = [(0, HEX("#0e7490")), (0.5, HEX(C_SPEED)), (0.78, HEX(C_G)), (1, HEX(C_G))]
            def grad(t):
                for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
                    if t <= p1: return mix(c0, c1, (t - p0) / (p1 - p0))
                return stops[-1][1]
            ae = A(spd); n = max(1, int((ae - a0) / 0.04))
            glow = c.copy(); arc(glow, o(cx, cy), R, a0, ae, BGR(C_SPEED), 16 * d); blend(c, cv2.GaussianBlur(glow, (0, 0), 6 * d), 0.35)
            for k in range(n):
                s0 = a0 + (ae - a0) * k / n; s1 = a0 + (ae - a0) * (k + 1) / n
                arc(c, o(cx, cy), R, s0, s1 + 0.01, grad((s0 - a0) / (2 * math.pi))[::-1], 9 * d)
            dot(c, o(cx + math.cos(a0) * R, cy + math.sin(a0) * R), 4.5 * d, grad(0)[::-1])
            dot(c, o(cx + math.cos(ae) * R, cy + math.sin(ae) * R), 4.5 * d, grad((ae - a0) / (2 * math.pi))[::-1])
            line(c, o(cx + math.cos(ae) * R * 0.55, cy + math.sin(ae) * R * 0.55), o(cx + math.cos(ae) * (R + 4 * d), cy + math.sin(ae) * (R + 4 * d)), (255, 255, 255), 2 * d)
        for v, col in ((peak, C_G), (avg, "#fbbf24")):
            if v:
                a = A(v); line(c, o(cx + math.cos(a) * (R - 7 * d), cy + math.sin(a) * (R - 7 * d)), o(cx + math.cos(a) * (R + 7 * d), cy + math.sin(a) * (R + 7 * d)), BGR(col), 2.5 * d)
        T.add(X0 + cx, Y0 + cy + R * 0.14, f"{spd:.1f}" if spd is not None else "--", font("monob", R * 0.5), (255, 255, 255), align="center")
        T.add(X0 + cx, Y0 + cy + R * 0.14 + 13 * d, "km/h", font("sans", 9 * d), (200, 225, 255), 0.65, "center")
        T.add(X0 + 2 * d, Y0 + 12 * d, tr("PEAK"), font("mono", 9 * d), HEX(C_G))
        T.add(X0 + 2 * d, Y0 + 26 * d, f"{peak:.1f}" if peak else "--", font("monob", 12 * d), HEX(C_G))
        T.add(X0 + W - 2 * d, Y0 + 12 * d, tr("AVG"), font("mono", 9 * d), HEX("#fbbf24"), align="right")
        T.add(X0 + W - 2 * d, Y0 + 26 * d, f"{avg:.1f}" if avg is not None else "--", font("monob", 12 * d), HEX("#fbbf24"), align="right")
        # ±5 s timeline
        tT = cy + R * 0.62 + 12 * d; tB = H - 12 * d; th = tB - tT; padX = 2 * d; iw = W - 2 * padX
        span = round(FPS * 5); i0, i1 = si - span, si + span
        lo, hi = max(0, i0), min(run.N - 1, i1)
        win = run.speed[lo:hi + 1]; wmax = float(np.nanmax(win)) if np.isfinite(win).any() else 0
        tmax = max(1, math.ceil(wmax * 1.25 * 2) / 2)
        Xf = lambda j: padX + (j - i0) / (i1 - i0) * iw; Yf = lambda v: tT + (1 - min(1, v / tmax)) * th
        sub = c[int(oy + tT):int(oy + tB), int(ox + padX):int(ox + W - padX)]; blend(sub, np.full_like(sub, 255), 0.03)
        gc = mix((20, 15, 10), (255, 225, 200), 0.08)
        for k in range(1, 4): line(c, o(padX, tT + th * k / 4), o(W - padX, tT + th * k / 4), gc, 1)
        for s in range(-4, 5):
            if s: line(c, o(Xf(si + s * FPS), tT), o(Xf(si + s * FPS), tB), gc, 1)
        fut = c[int(oy + tT):int(oy + tB), int(ox + Xf(si)):int(ox + W - padX)]; blend(fut, np.zeros_like(fut), 0.25)
        bw = max(1, iw / (i1 - i0)) + 0.5
        for j in range(lo, hi + 1):
            qq = run.q[j]; col = (C_SPEED, 0.55) if qq == "det" else ("#fbbf24", 0.6) if qq in ("interp", "hold") else (C_NONE, 0.35)
            x0_ = int(ox + Xf(j)); r_ = c[int(oy + tB + 2 * d):int(oy + tB + 4.5 * d), x0_:x0_ + int(math.ceil(bw))]
            if r_.size: blend(r_, np.full_like(r_, BGR(col[0])), col[1])
        pts = [(j, run.speed[j]) for j in range(lo, hi + 1)]
        for future in (False, True):
            segs, cur = [], []
            for j, v in pts:
                if not np.isfinite(v) or (j < si if future else j > si): (segs.append(cur) if cur else None); cur = []; continue
                cur.append((j, v))
            if cur: segs.append(cur)
            for s in segs:
                if len(s) < 2: continue
                poly = np.array([o(Xf(j), Yf(v)) for j, v in s] + [o(Xf(s[-1][0]), tB), o(Xf(s[0][0]), tB)], np.float32)
                lay = c.copy(); cv2.fillPoly(lay, [np.round(poly * 16).astype(np.int32)], BGR(C_SPEED), cv2.LINE_AA, SH)
                blend(c, lay, 0.22 * (0.3 if future else 1))
                ln = np.array([o(Xf(j), Yf(v)) for j, v in s], np.float32)
                lay = c.copy(); cv2.polylines(lay, [np.round(ln * 16).astype(np.int32)], False, BGR(C_SPEED), int(1.8 * d), cv2.LINE_AA, SH)
                blend(c, lay, 0.3 if future else 1)
        if np.isfinite(win).any():
            k = lo + int(np.nanargmax(win)); dot(c, o(Xf(k), Yf(run.speed[k])), 2.5 * d, BGR(C_G))
        xh = Xf(si); yh = Yf(spd) if spd is not None else tB
        dline(c, o(cx, cy + R * 0.14 + 18 * d), o(xh, tT), mix((20, 15, 10), (255, 255, 255), 0.35), 1 * d, 2.5 * d)
        line(c, o(xh, tT), o(xh, tB), mix((20, 15, 10), (255, 255, 255), 0.85), 1.2 * d)
        if spd is not None: dot(c, o(xh, yh), 3.5 * d, (255, 255, 255))
        T.add(X0 + padX + 1 * d, Y0 + tB - 3 * d, "-5s", font("mono", 8 * d), (200, 225, 255), 0.55)
        T.add(X0 + W - padX - 1 * d, Y0 + tB - 3 * d, "+5s", font("mono", 8 * d), (200, 225, 255), 0.55, "right")
        T.add(X0 + padX + 1 * d, Y0 + tT + 9 * d, f"{tmax:g} km/h", font("mono", 8 * d), (200, 225, 255), 0.55)
        T.add(X0 + xh, Y0 + H - 1 * d, tr("NOW"), font("mono", 8 * d), (255, 255, 255), align="center")

    def radar(self, c, X0, Y0, ox, oy, si, T):
        run, d = self.run, self.d; W, H = self.cw, self.rh; m = run.m[si]; n = len(RADAR)
        cx, cy, R = W / 2, H / 2 + 4 * d, min(W * 0.29, H * 0.33)
        A = lambda k: -math.pi / 2 + (k + 0.5) * 2 * math.pi / n
        Pt = lambda k, v: (ox + cx + math.cos(A(k)) * R * v / 100, oy + cy + math.sin(A(k)) * R * v / 100)
        CT, CP = C_SLOPE, C_LEAN; grp = lambda k: CT if k < 4 else CP
        for s, e, col in ((-math.pi / 2, math.pi / 2, CT), (math.pi / 2, math.pi * 1.5, CP)):
            lay = c.copy(); t = np.linspace(s, e, 40)
            poly = np.array([(ox + cx, oy + cy)] + [(ox + cx + math.cos(a) * R * 1.08, oy + cy + math.sin(a) * R * 1.08) for a in t], np.float32)
            cv2.fillPoly(lay, [np.round(poly * 16).astype(np.int32)], BGR(col), cv2.LINE_AA, SH); blend(c, lay, 0.08)
        line(c, (ox + cx, oy + cy - R * 1.12), (ox + cx, oy + cy + R * 1.12), mix((20, 15, 10), (255, 225, 200), 0.25), 1 * d)
        for r in range(1, 5):
            pts = np.array([Pt(k % n, r * 25) for k in range(n + 1)], np.float32)
            cv2.polylines(c, [np.round(pts * 16).astype(np.int32)], False, mix((20, 15, 10), (255, 225, 200), 0.28 if r == 4 else 0.1), max(1, int(d)), cv2.LINE_AA, SH)
        for k in range(n): line(c, (ox + cx, oy + cy), Pt(k, 100), mix((20, 15, 10), (255, 225, 200), 0.1), 1)

        def poly(vals, fill=None, stroke=None, lw=1.0, a=1.0, dashed=False):
            pts = np.array([Pt(k, max(3, v)) for k, v in enumerate(vals)], np.float32)
            if fill is not None:
                lay = c.copy(); cv2.fillPoly(lay, [np.round(pts * 16).astype(np.int32)], fill, cv2.LINE_AA, SH); blend(c, lay, 0.3)
            if stroke is not None:
                lay = c.copy()
                for k in range(n):
                    (dline if dashed else lambda im, p, q, col, w, *_: line(im, p, q, col, w))(lay, tuple(pts[k]), tuple(pts[(k + 1) % n]), stroke, lw * d, 3 * d)
                blend(c, lay, a)
        if run.radar_avg: poly(run.radar_avg, stroke=BGR(C_G), lw=1.1, a=0.75, dashed=True)
        back = round(FPS * 0.6); step = max(1, round(back / 5))
        for j in range(si - back, si, step):
            if 0 <= j < run.N and run.m[j]: poly(radar_vals(run.m[j]), stroke=BGR(C_SPEED), lw=1, a=(1 - (si - j) / back) * 0.35)
        vals = None
        if m:
            vals = radar_vals(m); poly(vals, fill=BGR(C_SPEED), stroke=(255, 247, 230), lw=1.6)
            for k, v in enumerate(vals): dot(c, Pt(k, max(3, v)), 3 * d, BGR(grp(k)))
        raw = []
        if m:
            g = lambda k: m.get(k)
            stab = g("stab")
            raw = [f"{fx1(g('slope'))}°", tr(g("turnType")) or "--", tr(g("hardType")) or "--", tr(g("cxType")) or "--",
                   f"{tr('CoM')} {fx1(g('offY'), 0)}cm", f"{'+' if (g('offX') or 0) >= 0 else ''}{fx1(g('offX'))}cm",
                   f"{tr('R' if (g('lean') or 0) >= 0 else 'L')} {fx1(abs(g('lean')) if g('lean') is not None else None)}°",
                   "--" if stab is None else tr("Stable" if stab > 70 else "Fair" if stab > 40 else "Wobbly")]
        for k in range(n):
            a = A(k); co = math.cos(a)
            xx = X0 + cx + co * (R + 9 * d); yy = Y0 + cy + math.sin(a) * (R + 12 * d) + (6 * d if math.sin(a) > 0 else -2 * d)
            al = "left" if co > 0.15 else "right" if co < -0.15 else "center"
            T.add(xx, yy, tr(RADAR[k]) + (f" {vals[k]:.0f}" if vals else ""), font("sansb", 9.5 * d), HEX(grp(k)), align=al)
            if vals: T.add(xx, yy + 11 * d, raw[k], font("mono", 8.5 * d), (220, 235, 255), 0.75, al)
        T.add(X0 + W - 2 * d, Y0 + 11 * d, tr("TERRAIN"), font("sansb", 9 * d), HEX(CT), align="right")
        T.add(X0 + 2 * d, Y0 + 11 * d, tr("POSTURE"), font("sansb", 9 * d), HEX(CP))
        T.add(X0 + 2 * d, Y0 + H - 3 * d, tr("— Current"), font("sans", 8.5 * d), (220, 235, 255), 0.7)
        T.add(X0 + 2 * d + T.width(tr("— Current") + "   ", font("sans", 8.5 * d)), Y0 + H - 3 * d, tr("··· Run average"), font("sans", 8.5 * d), HEX(C_G))


# ======================= Opening title =======================
def title_card(img, out_t, run, dash, T):
    """Opening title over the first shot (trail name from the metadata settings): fades in at 0.8 s, out by 6.6 s, upper left."""
    if LANG not in TITLE and not TITLE_TEXT: return
    a = min(1, max(0, (out_t - 0.8) / 0.8)) * min(1, max(0, (6.6 - out_t) / 0.8))
    if a <= 0: return
    main, sub = TITLE_TEXT or TITLE.get(LANG, TITLE["en"])
    kw = dict(trail=run.trail, peak=run.peak, km=(run.m[run.a1].get("dist") or 0) / 1000)
    main, sub = main.format(**kw), sub.format(**kw)
    if not main.strip(): return
    x0 = OW * 0.045; cy = OH * 0.16                                       # upper left, over the sky, clear of the skier and dashboard
    rise = (1 - min(1, max(0, (out_t - 0.8) / 0.8))) * 30 * OW / 3840                  # slides up a little while fading in
    k = OW / 3840; fm, fsub = font("cjkb", 150 * k), font("cjk", 62 * k)
    wm = T.width(main, fm); ws = T.width(sub, fsub)
    # soft dark shade behind the text, fading out to the right and at top/bottom
    y0, y1 = int(cy - 170 * k), int(cy + 170 * k); x1 = int(min(dash.x - 40 * k, x0 + max(wm, ws) + 260 * k))
    band = img[y0:y1, :x1].astype(np.float32)
    vy = np.linspace(0, 1, y1 - y0)[:, None]; vy = (np.minimum(vy, 1 - vy) * 2) ** 0.6
    vx = np.clip((x1 - np.arange(x1)) / (260 * k), 0, 1)[None, :]
    img[y0:y1, :x1] = (band * (1 - 0.40 * a * vy * vx)[..., None]).astype(np.uint8)
    for dx, dy, col, aa in ((5 * k, 6 * k, (0, 0, 0), 0.45 * a), (0, 0, (255, 255, 255), a)):
        T.add(x0 + dx, cy + rise + dy, main, fm, col, aa)
    line(img, (x0, cy + rise + 42 * k), (x0 + wm * min(1, max(0, (out_t - 1.0) / 1.0)), cy + rise + 42 * k), BGR(C_SPEED), 6 * k)
    for dx, dy, col, aa in ((3 * k, 4 * k, (0, 0, 0), 0.45 * a), (0, 0, (220, 240, 255), 0.95 * a)):
        T.add(x0 + dx, cy + rise + 120 * k + dy, sub, fsub, col, aa)


# ======================= Rendering =======================
def render(t_from=None, t_to=None):
    edl, music, run = plan()
    beat_frames = [round(b["t"] * FPS) for b in music["beats"]]
    total = round(edl["duration"] * FPS)
    F0 = 0 if t_from is None else round(float(t_from) * FPS)
    F1 = total if t_to is None else min(total, round(float(t_to) * FPS))
    sfx = "" if LANG == "en" else f"_{'cn' if LANG == 'zh' else LANG}"
    out = OUT / (f"{VIDEO.stem}_edit{sfx}.mp4" if t_from is None else f"{VIDEO.stem}_edit{sfx}_preview.mp4")
    afade_st = (F1 - F0) / FPS - 3
    enc = subprocess.Popen(["nice", "-n", "5", "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OW}x{OH}",
                            "-r", f"{FPS_N}/{FPS_D}", "-i", "-", "-ss", f"{F0 / FPS:.4f}", "-t", f"{(F1 - F0) / FPS:.4f}", "-i", str(MUSIC),
                            "-map", "0:v", "-map", "1:a", *HEVC, "-b:v", BITRATE,
                            "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                            "-c:a", "aac", "-b:a", "256k", "-af", f"afade=t=in:d=0.3,afade=t=out:st={max(0, afade_st):.3f}:d=3",
                            "-shortest", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    vig = make_vignette(); dash = Dash(run)
    TAIL = 12
    tail = []; written = F0; rng = random.Random(3); t_start = time.time()

    def emit(fr):
        nonlocal written
        enc.stdin.write(np.ascontiguousarray(fr).tobytes()); written += 1
        if written % 150 == 0:
            el = time.time() - t_start; done = written - F0
            print(f"  {done}/{F1 - F0} frames · {done / el:.1f} fps · ~{(F1 - written) / max(0.1, done / el) / 60:.0f} min left", flush=True)

    shots = edl["shots"]
    for j, sh in enumerate(shots):
        f0, f1 = sh["f0"], sh["f1"]
        if f1 <= F0 or f0 >= F1: continue
        fx = sh["fx"]; lvl = sh["level"]; n_out = f1 - f0
        pre = 10 if "dissolve" in fx and tail else 0
        src_t = []; t = sh["src_t0"] - pre / FPS
        for i in range(-pre, n_out):
            src_t.append(t); p = max(0, i) / max(1, n_out)
            t += (ramp_speed(p) if sh["hero"] else 1.0) / FPS
        frac = HERO_FRAC if sh["hero"] else FRAC[lvl]
        wins = [window(run, ts, frac, 1 + 0.07 * max(0, i - pre) / max(1, n_out) if "kenburns" in fx else 1.0) for i, ts in enumerate(src_t)]
        n0 = int(math.floor(src_t[0] * FPS)); n1 = int(math.ceil(src_t[-1] * FPS)) + 1
        ux0 = int(max(0, min(w[0] for w in wins))) // 2 * 2; uy0 = int(max(0, min(w[1] for w in wins))) // 2 * 2
        ux1 = int(min(SRC_W, math.ceil(max(w[0] + w[2] for w in wins)) + 2)); uy1 = int(min(SRC_H, math.ceil(max(w[1] + w[3] for w in wins)) + 2))
        uw, uh = (ux1 - ux0) // 2 * 2, (uy1 - uy0) // 2 * 2
        rd = Reader(n0, n1, (ux0, uy0, uw, uh))
        sbeats = [b for b in beat_frames if f0 < b < f1]
        gain = None; lo = max(0, F0 - f0); hi_k = n_out - max(0, f1 - F1)
        head = []        # first `pre` frames, blended into the previous tail
        buf = []         # rolling buffer: last TAIL frames are held back for the next shot's transition
        flushed_tail = False
        for i, (ts, w) in enumerate(zip(src_t, wins)):
            k = i - pre
            if k >= 0 and (k < lo or k >= hi_k):
                if k >= hi_k: break
                continue
            fi = ts * FPS - n0; a0_ = int(math.floor(fi)); a = fi - a0_
            img = rd.get(a0_)
            if img is None: img = np.zeros((uh, uw, 3), np.uint8)
            if sh["hero"] and a > 0.15:
                nb = rd.get(a0_ + 1)
                if nb is not None and nb.shape == img.shape: img = cv2.addWeighted(img, 1 - a, nb, a, 0)
            x0, y0, W, H = w
            cx0 = int(round(x0 - ux0)); cy0 = int(round(y0 - uy0))
            cw_ = min(int(round(W)), uw - cx0); ch_ = min(int(round(H)), uh - cy0)
            crop = img[max(0, cy0):cy0 + ch_, max(0, cx0):cx0 + cw_]
            frame = cv2.resize(crop, (OW, OH), interpolation=cv2.INTER_AREA if cw_ > OW else cv2.INTER_LINEAR)
            gnow = wb_gain(frame); gain = gnow if gain is None else gain * 0.92 + gnow * 0.08
            frame = grade(frame, gain, vig)
            # skier overlay moves with the picture
            sx, sy = OW / W, OH / H
            tf = lambda px_, py_, x0=x0, y0=y0, sx=sx, sy=sy: ((px_ - x0) * sx, (py_ - y0) * sy)
            si = int(min(run.N - 1, max(0, round(ts * FPS))))
            T = Texts(); draw_skier(frame, run, si, tf, T); frame = T.render(frame)
            # cut effects on the picture
            z, tx, ty, blur, fl, gl = 1.0, 0.0, 0.0, 0, 0.0, 0.0
            if k >= 0:
                if "punch" in fx and k < 7: z += 0.14 * (1 - ease_out(k / 7))
                if "pulse" in fx:
                    for b in sbeats:
                        if 0 <= f0 + k - b < 6: z += 0.04 * (1 - (f0 + k - b) / 6)
                if "whip" in fx and k < 5:
                    qq = 1 - k / 5; tx += 520 * qq * qq; blur = max(blur, 180 * qq)
                if "flash" in fx and k < 5: fl = 0.85 * (1 - k / 5) ** 1.5
                if "glitch" in fx and k < 5: gl = 1 - k / 5
                if "shake" in fx and k < 9:
                    qq = 1 - k / 9; tx += rng.uniform(-44, 44) * qq; ty += rng.uniform(-32, 32) * qq; z = max(z, 1.04)
            frame = warp(frame, z, tx, ty); frame = hblur(frame, blur)
            if fl > 0: frame = cv2.addWeighted(frame, 1 - fl, np.full_like(frame, 255), fl, 0)
            frame = glitch(frame, gl, rng)
            # dashboard stays put
            T = Texts(); dash.draw(frame, si, T); frame = T.render(frame)
            if k >= 0:
                T = Texts(); title_card(frame, (f0 + k) / FPS, run, dash, T); frame = T.render(frame)
            if k >= 0 and "fadein" in fx and k < 30: frame = cv2.convertScaleAbs(frame, alpha=k / 30)
            if k < 0: head.append(frame); continue
            if not flushed_tail:
                if head and tail:                              # dissolve: blend our lead-in into the previous tail
                    nn = min(len(head), len(tail))
                    for mm in range(nn):
                        aa = (mm + 1) / (nn + 1); idx = len(tail) - nn + mm
                        tail[idx] = cv2.addWeighted(tail[idx], 1 - aa, head[len(head) - nn + mm], aa, 0)
                if "whip" in fx and tail:
                    for mm in range(min(5, len(tail))):
                        qq = (mm + 1) / 5; idx = len(tail) - min(5, len(tail)) + mm
                        tail[idx] = hblur(warp(tail[idx], 1.0, -520 * qq * qq, 0), 180 * qq)
                for fr in tail: emit(fr)
                tail = []; head = []; flushed_tail = True
            buf.append(frame)
            if len(buf) > TAIL: emit(buf.pop(0))
        rd.close()
        if not flushed_tail:
            for fr in tail: emit(fr)
        tail = buf
        print(f"[render] shot {j + 1}/{len(shots)}  {sh['out_t0']:6.1f}s  src {sh['src_t0']:6.1f}s {'★' if sh['hero'] else ' '} {','.join(fx)}", flush=True)
    nfade = min(len(tail), 60) if F1 == total else 0
    for mm in range(nfade):
        idx = len(tail) - nfade + mm; tail[idx] = cv2.convertScaleAbs(tail[idx], alpha=1 - (mm + 1) / nfade)
    for fr in tail: emit(fr)
    while written < F1: emit(np.zeros((OH, OW, 3), np.uint8))
    enc.stdin.close(); enc.wait()
    print(f"[render] done → {out}  ({written - F0} frames, {(time.time() - t_start) / 60:.1f} min)")

