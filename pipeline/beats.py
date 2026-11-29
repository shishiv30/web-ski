# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["librosa>=0.10", "numpy", "soundfile"]
# ///
"""
Music analysis for the beat-synced edit (edit.py) → MUSIC.beats.json

  uv run pipeline/beats.py music.mp3

beats     every beat: time, downbeat (first beat of a 4/4 bar), accent (strong onset)
sections  8-bar blocks graded by loudness into levels 0 quiet · 1 build · 2 verse · 3 climax, neighbours with the same
          level merged; the edit uses longer, calmer shots in quiet parts and fast cuts + slow-motion highlights in climaxes.
"""
import json, sys
from pathlib import Path
import numpy as np
import librosa

path = Path(sys.argv[1]).expanduser()
y, sr = librosa.load(str(path), sr=22050, mono=True)
dur = len(y) / sr
onset = librosa.onset.onset_strength(y=y, sr=sr)
tempo, bf = librosa.beat.beat_track(onset_envelope=onset, sr=sr, units="frames")
bt = librosa.frames_to_time(bf, sr=sr)
strength = onset[np.clip(bf, 0, len(onset) - 1)]
phase = int(np.argmax([strength[p::4].mean() for p in range(4)]))     # bar start = the beat phase with the strongest onsets
acc_thr = np.percentile(strength, 90)
rms = librosa.feature.rms(y=y)[0]; rt = librosa.times_like(rms, sr=sr)
beats = [dict(t=round(float(t), 3), downbeat=bool((k - phase) % 4 == 0), accent=bool(s >= acc_thr)) for k, (t, s) in enumerate(zip(bt, strength))]
# sections: 8-bar (32-beat) blocks from the first downbeat, loudness quartiles → levels
edges = [0.0] + [float(bt[k]) for k in range(phase, len(bt), 32)][1:] + [dur]
loud = [float(rms[(rt >= a) & (rt < b)].mean()) if ((rt >= a) & (rt < b)).any() else 0.0 for a, b in zip(edges, edges[1:])]
q = np.quantile(loud, [0.3, 0.55, 0.8]) if len(loud) > 3 else [np.inf] * 3
lv = [int(np.searchsorted(q, v)) for v in loud]
lv[0] = min(lv[0], 1)                                                  # never open on a climax
secs = []
for a, b, l in zip(edges, edges[1:], lv):
    if secs and secs[-1]["level"] == l: secs[-1]["t1"] = round(b, 3)
    else: secs.append(dict(t0=round(a, 3), t1=round(b, 3), level=l))
out = dict(src=path.name, duration=round(dur, 3), tempo=round(float(np.atleast_1d(tempo)[0]), 1), downbeat_phase=phase, beats=beats, sections=secs)
dst = path.with_suffix(".beats.json"); dst.write_text(json.dumps(out, indent=1))
print(f"→ {dst}  tempo {out['tempo']} · {len(beats)} beats · " + " ".join(f"{s['t0']:.0f}-{s['t1']:.0f}s:L{s['level']}" for s in secs))
