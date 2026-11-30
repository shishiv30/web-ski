# web-ski

**English** · [中文](README.zh-CN.md)

Analyze a follow-cam ski video locally: detect the skier's skeleton frame by frame, correct it by hand where the detector
fails, compute speed / slope / lean / turn metrics, then render the video with a telemetry overlay (skeleton, skier box,
speed dashboard, radar chart).

Everything runs on your own machine. The browser page uploads nothing, and the repository never contains videos or
metadata (see [Privacy](#privacy)).

```
web/        analyzer page: open a video, detect, annotate, export metadata (no build step)
pipeline/   Python tools: tracking, pose for long 4K files, GoPro telemetry, overlay layer, composite, colour grade, music edit, intro, music mix
tools/      pose-rule report (learns from your annotations), held-out solver evaluation, repo clean check
```

## Requirements

| for | needs |
|---|---|
| analyzer page | Chrome or Edge (File System Access API for auto load/save next to the video; other browsers can import/export by hand) |
| pipeline | [ffmpeg](https://ffmpeg.org) ≥ 6 (with ffprobe), [uv](https://docs.astral.sh/uv/) (each script declares its own dependencies) |
| tools | Node.js ≥ 20 |

On macOS the pipeline uses VideoToolbox for hardware decode / HEVC encode; on other systems it falls back to software (libx265).

## Quick start

```bash
git clone https://github.com/shishiv30/web-ski.git && cd web-ski
```

```bash
npm start
```

That runs `python3 -m http.server -d web 8080`; open <http://localhost:8080>. The page has to be served over http
(ES modules, local files); `localhost` counts as a secure context, so folder access works.

## Workflow

### 1. Get the per-frame skeleton

**Short or ≤ 4K clips, in the browser:** *Open video* → *Select target* (drag a box around the skier) → *Analyze all*.
MediaPipe Pose runs in the page, every frame (or every n-th, see *Step*).

**Long / 5.3K files, with Python (faster):**

```bash
uv run pipeline/track.py ~/Videos/run.MP4 --box 2431,862,134,174@236
```

`--box x,y,w,h@seconds` is one box around the skier, in source pixels at that time. You can also skip `--box`: the
tracker then uses the boxes you drew on the page. It writes `run.track.json`: YOLO finds people 5× per second and keeps
the one that matches the seed's clothing colours and position.

```bash
uv run pipeline/pose.py ~/Videos/run.MP4
```

This crops around the tracked skier and runs MediaPipe Pose on every frame. It writes `run.json`, or `run.pose.json` if
`run.json` already exists (your file is never overwritten; its annotations are copied into the new one). Import that
file on the page and export to save. Model weights download once to `~/.cache/web-ski`.

**GoPro (HERO5+) telemetry**: GPS speed / altitude / distance and IMU vibration, aligned to frames:

```bash
uv run pipeline/telemetry.py ~/Videos/run.MP4
```

This adds the `tele` field to `run.json`, keeping a `run.json.bak` copy first.

### 2. Auto load / save next to the video

Click **📁 Grant video folder** once. After that, opening `run.MP4` loads `run.json` from the same folder, and *Export
metadata* overwrites it there. Annotations are also auto-saved in the browser, so an unsaved session is not lost.

### 3. Annotate, then tune

The detector is weakest on small, distant, back-facing skiers, especially feet. Your corrections are treated as ground
truth: the solver never moves them, it only bends the frames in between towards them.

- **Boxes**: draw a box where the skier was missed or a different person was picked. Boxes guide re-detection
  (*Re-detect in boxes*) and position the skeleton when there is no detection.
- **Skeleton keyframes**: 🦴 *Edit skeleton* (E), drag joints, arrow keys nudge, ⇄ *Swap L/R* when left and right are
  swapped. The edit spreads to neighbouring frames (*Influence ± s*).
- **Review list**: the timeline marks sudden jumps (pose, lean, left/right flips) and gaps without detection. Jump through
  them and fix the ones that are wrong.
- **Pose rules** (settings panel), applied to detected and in-between frames, never to your keyframes:
  - **Heel below toe** (on): seen from behind, the heel sits lower in the frame than the toe. Feet that break it are
    rebuilt from the ankle with your typical foot shape.
  - **Hip › knee › ankle** (on): a leg with its joints out of order on a raw detection is ignored for that frame.
  - **Side: facing side lower** (off): in side view, the side the skier faces is lower. It did not help in tests, see below.
  - **Final check** (on): runs the heel/toe rule again on the final smoothed skeleton.
- Export the metadata after each annotation session.

### 4. Make the annotations improve the solver

Your keyframes are labelled data. Two tools use them.

Check each rule against your annotations: how often it holds, how often the raw detector breaks it, how often you fixed
it. This also learns the typical heel/toe offsets from the ankle (the *pose prior*):

```bash
node tools/pose_rules.mjs ~/Videos/run.json --out run.prior.json
```

Load `run.prior.json` on the page (*Prior*), or learn from several videos at once and make the result the built-in default:

```bash
node tools/pose_rules.mjs a.json b.json --write-default
```

Measure whether the solver gets closer to you: hide some keyframes, re-solve, and compare the result with what you
annotated, for each rule configuration:

```bash
node tools/eval_pose.mjs ~/Videos/run.json --sparse 10
```

`--sparse 10` keeps every 10th keyframe, like a new video with few annotations. `--block` hides long contiguous
stretches; with no flag it does 5-fold hold-out.

Turn a rule on by default only if it lowers the held-out error. Results on the first annotated run (906 keyframes):

| rule | holds in your keyframes | raw detection breaks it | sparse hold-out error | long-gap hold-out |
|---|---|---|---|---|
| heel below toe (back view) | 88 % | 968 feet, you fixed 851 | −0.5 %, heel/toe order 77 % → 99 % | −0.5 %, order 28 % → 98 % |
| hip › knee › ankle | 100 % | 55 legs | ±0 | −2.1 % |
| side view: facing side lower | 80–85 % | 20–29 | +1.0 % (worse) | +0.6 % (worse) |

With dense keyframes (one every ~11 frames) none of the rules matter: the solver already follows you.

### 5. Render the video with the overlay

The overlay is drawn as its own transparent video at the source frame rate and size (max 3840 wide), then laid over the
original in one ffmpeg pass:

```bash
uv run pipeline/overlay.py ~/Videos/run.MP4 --lang en
```

This draws the overlay layer into 10 s chunks, in parallel.

```bash
uv run pipeline/composite.py ~/Videos/run.MP4 --from 130 --to 160 --preview 1280x720
```

This is a quick check clip.

```bash
uv run pipeline/composite.py ~/Videos/run.MP4 --bgm music.mp3 --bgm-vol 0.5 --cam-vol 0.5 --fade 3
```

This is the final video, `run_final_bgm.mp4`.

What makes it fast:

- **No video decoding** while drawing: the layer depends only on the metadata.
- **Parallel**: one worker and one encoder per core (`-j`). On 12 cores, a 5.3K GoPro run (346 s, 10374 frames,
  4K output) draws its layer in 9.2 min (18.8 fps), against ~5 fps drawing frames one by one inside the video loop.
  The composite then takes 3.3 min (1.7× real time).
- **Incremental**: each chunk is named by a hash of everything it is drawn from. After you fix a few keyframes and
  re-export, only the affected chunks are redrawn. `--dry-run` lists them; editing one frame redraws 2 of 35 chunks.
- **Cheap composite**: hardware decode and encode. The camera sound is copied untouched unless you mix music.

Other options:

- `--panel`: dashboard only.
- `--lang zh`: Chinese labels.
- `--codec prores`: ProRes 4444 layer, to edit in Final Cut / Resolve instead of compositing here.

Optional extras:

- Snow colour grade: `uv run pipeline/grade.py run.MP4 scan`, then `still 50 120` (before/after stills), then `render`.
  Then composite with `--base run_graded.mp4`.
- Beat-synced highlight edit with a virtual follow camera and slow motion: `uv run pipeline/beats.py music.mp3`, then
  `uv run pipeline/edit.py run.MP4 --music music.mp3 [--length 230] plan|render`.
- Screen-recording intro: record your screen while the analyzer page plays the run, then let the recording turn
  seamlessly into the final video. `measure` finds where the video sits in the recording and the time offset, then
  `render` glides the recording onto the final and crossfades:

  ```bash
  uv run pipeline/intro.py run_final.mp4 --rec screen.mov measure
  ```

  ```bash
  uv run pipeline/intro.py run_final.mp4 --rec screen.mov render --from 36 --to 42
  ```

  The second command writes a test clip of the switch; drop `--from` / `--to` for the whole thing (`run_final_intro.mp4`).
  `--cut` picks the moment of the switch (default: the end of the recording).
- Music onto any finished video (for example the intro version), with the camera sound back to 100 % after the music:

  ```bash
  uv run pipeline/mix.py run_final_intro.mp4 --bgm music.mp3 --bgm-vol 0.2 --cam-vol 0.8 --from 14 --fade 3
  ```

## Metadata format (`<video>.json`)

| field | content |
|---|---|
| `format`, `version` | `"ski-telemetry"`, 1 |
| `video` | `width`, `height`, `fps`, `frames`, `duration` of the source; renders refuse to run if they do not match the file |
| `settings` | trail name and length, skier height, physics limits, camera FOV, pose-rule switches, pose prior |
| `annotations` | your ground truth: `pose` (keyframes `{i, p:{joint:[x,y]}, swap, mv}`), `boxes` (`{i, box:[x,y,w,h]}`), `speed`, `slope`, `jumps` (reviewed) |
| `frames[]` | per frame: `src` (det / small / none), `q` (det / interp / hold / none), `box`, `lm` (raw 33 landmarks `[x,y,vis]`), `pose` (solved skeleton), `metrics` (speed, slope, lean, turn, crouch, CoM…) |
| `tele` | GoPro GPS / IMU per frame (optional) |
| `ego` | camera motion from optical flow per frame (optional) |
| `stats` | peak / average speed, run-average radar values |

Coordinates are source-video pixels. Joint indices follow MediaPipe Pose (11/12 shoulders, 23/24 hips, 25–28 knees and
ankles, 29/30 heels, 31/32 toes; odd = left).

## Privacy

`.gitignore` excludes every video, audio and image format, all `*.json` / `*.csv` (metadata, tracks, priors, edit
lists), model weights and render folders. Before pushing, run:

```bash
npm run check
```

It fails if anything that looks like footage, metadata or a file over 2 MB is tracked.

## Troubleshooting

- **"Cannot decode video" in the page**: HEVC / 5.3K files may not decode in Chrome. Convert a proxy
  (`ffmpeg -i run.MP4 -vf scale=1920:-2 -c:v libx264 -crf 18 run_1080.mp4`) or use `pipeline/pose.py`. Metadata
  coordinates are in the pixels of the file you analyzed.
- **"metadata is for WxH but the video is …" / fps mismatch**: the metadata belongs to another file or a re-encoded
  copy. Render from the same file you analyzed.
- **Overlay chunks "missing or out of date"** in composite: run `overlay.py` again with the same `--lang` / `--panel` /
  `--size`. Only stale chunks are redrawn.

## License

MIT
