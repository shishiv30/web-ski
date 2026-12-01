# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["numpy"]
# ///
"""
Read GoPro built-in telemetry (GPMF: GPS 10 Hz, accelerometer/gyro ~200 Hz), align it to video frames, and write it to the metadata "tele" field.

  uv run pipeline/telemetry.py VIDEO [--meta VIDEO.json]   → adds the "tele" field to the metadata (a VIDEO.json.bak copy is kept first;
                                                         everything else in the file, your annotations included, is left as is)
  uv run pipeline/telemetry.py CLIP --source FULL.MP4 --offset SEC
        a clip cut from a GoPro video loses the telemetry track: read it from the original instead, CLIP frame 0 = SEC seconds into it
Only for cameras that record GPMF (GoPro HERO5 and later). Without it the analyzer estimates speed from the picture.

Per-frame fields (null where there is no data):
  gv     GPS 3D speed m/s (3D fix with DOP<5 only)
  alt    GPS altitude m
  gd     GPS cumulative horizontal distance m (integrated lat/lon)
  course heading ° (clockwise positive, unwrapped, no jumps)
  yaw    cumulative camera rotation about the vertical axis ° (gyro projected on gravity, right turn positive, drifts slowly; the analyzer uses only its high-frequency part)
  vib    body high-frequency vibration m/s² (RMS of accelerometer >4 Hz; larger on harder / bumpier snow)
"""
import json, math, shutil, struct, subprocess, sys
from pathlib import Path
import numpy as np

TYPES = {'b': ('b', 1), 'B': ('B', 1), 's': ('h', 2), 'S': ('H', 2), 'l': ('l', 4), 'L': ('L', 4), 'f': ('f', 4), 'd': ('d', 8), 'j': ('q', 8), 'J': ('Q', 8)}


def klv(buf, off, end):
    while off + 8 <= end:
        key = buf[off:off + 4]; t = chr(buf[off + 4]); sz = buf[off + 5]; rep = struct.unpack('>H', buf[off + 6:off + 8])[0]
        n = sz * rep; yield key, t, sz, rep, off + 8, n
        off += 8 + (n + 3) // 4 * 4


def values(buf, t, sz, rep, off, n):
    if t not in TYPES: return None
    c, w = TYPES[t]; cnt = n // w
    v = np.array(struct.unpack('>' + c * cnt, buf[off:off + cnt * w]), float)
    per = sz // w
    return v.reshape(rep, per) if per > 1 else v


def parse(buf):
    """→ {stream: [(second index, ndarray samples), …]}, GPS also carries fix status"""
    out = {'ACCL': [], 'GYRO': [], 'GPS5': []}
    sec = -1
    for key, t, sz, rep, off, n in klv(buf, 0, len(buf)):
        if key != b'DEVC': continue
        sec += 1
        for k2, t2, s2, r2, o2, n2 in klv(buf, off, off + n):
            if k2 != b'STRM': continue
            scal, data, name, fix, dop = 1.0, None, None, None, None
            for k3, t3, s3, r3, o3, n3 in klv(buf, o2, o2 + n2):
                if k3 == b'SCAL': scal = values(buf, t3, s3, r3, o3, n3)
                elif k3 == b'GPSF': fix = struct.unpack('>L', buf[o3:o3 + 4])[0]
                elif k3 == b'GPSP': dop = struct.unpack('>H', buf[o3:o3 + 2])[0] / 100
                elif k3 in (b'ACCL', b'GYRO', b'GPS5'): name = k3.decode(); data = values(buf, t3, s3, r3, o3, n3)
            if name and data is not None:
                data = data / scal
                out[name].append((sec, data, fix, dop))
    return out, sec + 1


def timeline(chunks):
    """One block per second, samples spread evenly within it → (time, samples)"""
    ts, vs = [], []
    for sec, d, *_ in chunks:
        k = len(d); ts.append(sec + np.arange(k) / k); vs.append(d)
    return np.concatenate(ts), np.concatenate(vs)


def probe_duration(p):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout.strip())


def main(path, meta_p=None, source=None, offset=0.0):
    path = Path(path).expanduser().resolve()
    src = Path(source).expanduser().resolve() if source else path
    meta_p = Path(meta_p).expanduser() if meta_p else path.with_suffix(".json")
    if not meta_p.exists(): raise SystemExit(f"{meta_p} not found: export the metadata from the analyzer page (or run pose.py) first")
    meta = json.loads(meta_p.read_text())
    fps, N = meta["video"]["fps"], meta["video"]["frames"]
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-map", "0:d:m:handler_name:GoPro MET", "-c", "copy", "-f", "data", "-"],
                         capture_output=True).stdout
    if not raw:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-map", "0:3", "-c", "copy", "-f", "data", "-"], capture_output=True).stdout
    if not raw: raise SystemExit(f"no GoPro GPMF telemetry track in {src.name}" + ("" if source else " (a cut clip? use --source ORIGINAL --offset SEC)"))
    S, nsec = parse(raw)
    dur = probe_duration(src) if source else meta["video"]["duration"]; k_t = dur / max(1, nsec)   # real seconds per telemetry block (≈1.001)
    tf = offset + np.arange(N) / fps                                     # this video's frames on the source's clock

    # ---- GPS ----
    good = [(s, d, f, p) for s, d, f, p in S['GPS5'] if f == 3 and (p or 99) < 5]
    gt, gv5 = timeline(good) if good else (np.array([]), np.zeros((0, 5)))
    gt = gt * k_t
    ok = (np.abs(gv5[:, 0]) > 1) & (np.abs(gv5[:, 1]) > 1) if len(gv5) else np.array([], bool)
    gt, gv5 = gt[ok], gv5[ok]
    # drop wild fixes (e.g. a first fix 1500 km away): more than 30 km from the track's median position
    if len(gv5) > 10:
        mlat, mlon = np.median(gv5[:, 0]), np.median(gv5[:, 1])
        far = np.hypot((gv5[:, 0] - mlat) * 111e3, (gv5[:, 1] - mlon) * 111e3 * math.cos(math.radians(mlat))) > 30e3
        gt, gv5 = gt[~far], gv5[~far]
    # drop position spikes (speed between neighbours > 40 m/s)
    lat, lon, alt, sp3 = gv5[:, 0], gv5[:, 1], gv5[:, 2], gv5[:, 4]
    R = 6371000.0
    if len(gt) > 2:
        dn = np.diff(lat) * math.pi / 180 * R; de = np.diff(lon) * math.pi / 180 * R * np.cos(lat[:-1] * math.pi / 180)
        step = np.hypot(dn, de); dt = np.maximum(np.diff(gt), 1e-3)
        keep = np.r_[True, step / dt < 40]
        gt, lat, lon, alt, sp3 = gt[keep], lat[keep], lon[keep], alt[keep], sp3[keep]
        dn = np.diff(lat) * math.pi / 180 * R; de = np.diff(lon) * math.pi / 180 * R * np.cos(lat[:-1] * math.pi / 180)
        gdist = np.r_[0, np.cumsum(np.hypot(dn, de))]
        # heading: from ±1 s displacement; unreliable when too slow
        course = np.full(len(gt), np.nan)
        for i in range(len(gt)):
            a = np.searchsorted(gt, gt[i] - 1.0); b = min(len(gt) - 1, np.searchsorted(gt, gt[i] + 1.0))
            n_ = (lat[b] - lat[a]) * math.pi / 180 * R; e_ = (lon[b] - lon[a]) * math.pi / 180 * R * math.cos(lat[i] * math.pi / 180)
            if math.hypot(n_, e_) > 3: course[i] = math.degrees(math.atan2(e_, n_))
        m = ~np.isnan(course)
        course[m] = np.degrees(np.unwrap(np.radians(course[m])))
    inside = (tf >= gt[0]) & (tf <= gt[-1]) if len(gt) else np.zeros(N, bool)
    interp = lambda y: np.where(inside, np.interp(tf, gt, y), np.nan)
    gv_f, alt_f, gd_f = interp(sp3), interp(alt), interp(gdist)
    m = ~np.isnan(course)
    course_f = np.where(inside, np.interp(tf, gt[m], course[m]), np.nan) if m.sum() > 2 else np.full(N, np.nan)

    # ---- IMU: gravity direction (low-passed accelerometer) → gyro projected on it gives the yaw rate about the vertical ----
    at, acc = timeline(S['ACCL']); yt, gyr = timeline(S['GYRO'])
    at, yt = at * k_t, yt * k_t
    fs_a = len(at) / dur
    win = max(3, int(fs_a * 1.0))
    ker = np.ones(win) / win
    grav = np.stack([np.convolve(acc[:, j], ker, mode='same') for j in range(3)], 1)
    up = grav / np.maximum(1e-6, np.linalg.norm(grav, axis=1, keepdims=True))      # at rest the accelerometer points "up"
    up_g = np.stack([np.interp(yt, at, up[:, j]) for j in range(3)], 1)
    w_up = np.sum(gyr * up_g, 1)                                                    # rad/s, counter-clockwise (left turn) positive
    yaw = -np.degrees(np.cumsum(w_up) * np.r_[0, np.diff(yt)])                       # right turn positive
    yaw_f = np.interp(tf, yt, yaw)
    # vibration: remove below ~4 Hz (body motion, turns), leaving bumps / chatter
    k2 = max(3, int(fs_a / 4))
    hp = acc - np.stack([np.convolve(acc[:, j], np.ones(k2) / k2, mode='same') for j in range(3)], 1)
    e = np.sum(hp ** 2, 1)
    k3 = max(3, int(fs_a * 0.2))
    vib = np.sqrt(np.convolve(e, np.ones(k3) / k3, mode='same'))
    vib_f = np.interp(tf, at, vib)

    r = lambda a, d: [None if not np.isfinite(x) else round(float(x), d) for x in a]
    meta["tele"] = dict(**({"source": src.name, "offset": offset} if source else {}), desc="GoPro built-in telemetry (GPMF), aligned to video frames: gv=GPS 3D speed m/s, alt=altitude m, gd=cumulative horizontal distance m, course=heading °, yaw=cumulative camera rotation about vertical ° (right positive, drifts), vib=body high-frequency vibration m/s²",
                        gps_from=float(gt[0]) if len(gt) else None, gps_to=float(gt[-1]) if len(gt) else None,
                        gv=r(gv_f, 3), alt=r(alt_f, 2), gd=r(gd_f, 2), course=r(course_f, 2), yaw=r(yaw_f, 2), vib=r(vib_f, 3))
    bak = meta_p.with_name(meta_p.name + ".bak")
    if not bak.exists(): shutil.copy2(meta_p, bak)
    fresh = json.loads(meta_p.read_text())             # re-read: only "tele" changes, even if the file was re-exported meanwhile
    fresh["tele"] = meta["tele"]; meta = fresh
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
    g = gv_f[~np.isnan(gv_f)]
    print(f"done → {meta_p}")
    gd_ok, al_ok = gd_f[~np.isnan(gd_f)], alt_f[~np.isnan(alt_f)]      # this video's frames only (a clip: its part of the source)
    print(f"  GPS {gt[0]:.1f}–{gt[-1]:.1f}s of {src.name}  distance {gd_ok[-1] - gd_ok[0]:.0f} m  speed integral {np.nansum(gv_f) / fps:.0f} m  avg {g.mean() * 3.6:.1f} km/h  max {g.max() * 3.6:.1f} km/h  drop {al_ok[0] - al_ok[-1]:.0f} m")
    print(f"  IMU {fs_a:.0f}Hz  yaw range {np.nanmin(yaw_f):.0f}~{np.nanmax(yaw_f):.0f}°  vib median {np.median(vib_f):.2f}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="GoPro GPMF telemetry → metadata 'tele' field.")
    ap.add_argument("video"); ap.add_argument("--meta")
    ap.add_argument("--source", help="read the telemetry from this original video (VIDEO is a clip cut from it)")
    ap.add_argument("--offset", type=float, default=0.0, help="with --source: seconds into the source where VIDEO's frame 0 is")
    a = ap.parse_args(); main(a.video, a.meta, a.source, a.offset)
