# web-ski

**English** · [中文](README.zh-CN.md)

Analyze a follow-cam ski video locally: detect the skier's skeleton frame by frame, correct it by hand where the detector
fails, compute speed / slope / lean / turn metrics, then render the video with a telemetry overlay (skeleton, skier box,
speed dashboard, radar chart).

Everything runs on your own machine. The browser page uploads nothing, and the repository never contains videos or
metadata (see [Privacy](#privacy)).

```
web/        analyzer page: open a video, detect, annotate, export metadata (no build step)
server/     local server for the page (npm start): video/ folder, skier profiles, training jobs
pipeline/   Python tools: tracking, pose for long 4K files, GoPro telemetry, overlay layer, composite, colour grade, music edit, intro, music mix
tools/      pose-rule report (learns from your annotations), held-out solver evaluation, repo clean check
video/      your videos and their <name>.json metadata            (git-ignored)
record/     skier profiles and per-skier training data / models   (git-ignored)
```

## Requirements

| for | needs |
|---|---|
| analyzer page | Chrome or Edge (File System Access API for auto load/save next to the video; other browsers can import/export by hand) |
| pipeline | [ffmpeg](https://ffmpeg.org) ≥ 6 (with ffprobe), [uv](https://docs.astral.sh/uv/) (each script declares its own dependencies) |
| tools, local server (`npm start`) | Node.js ≥ 20 |

On macOS the pipeline uses VideoToolbox for hardware decode / HEVC encode; on other systems it falls back to software (libx265).

## Quick start

```bash
git clone https://github.com/shishiv30/web-ski.git && cd web-ski
```

```bash
npm start
```

That starts `server/server.mjs` (Node, no dependencies); open <http://localhost:8080>. It listens on 127.0.0.1 only.
Put your videos in `video/` (for example `video/run.MP4` with `video/run.json`). *Open video* lists that folder, and its
*Upload video…* button copies a local file into it. `npm run static` still serves only the page (no `video/`, profiles
or training; the page then reads and writes files next to the video through the browser, see step 2).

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

This adds the `tele` field to `run.json`, keeping a `run.json.bak` copy first. A clip cut from a GoPro video loses the
telemetry track; read it from the original, giving where the clip starts in it (seconds):

```bash
uv run pipeline/telemetry.py video/clip.mp4 --source video/full.MP4 --offset 60.027
```

**Speed without GPS.** The speed comes from, in this order:
1. camera GPS, as measured: whenever the video has GPS data it is always used and never rescaled by a slope length;
2. your **speed keyframes**: the skier's speed at a frame. Click the speed gauge in the telemetry panel, press **S**, or
   double-click the Speed track of the timeline. The current estimate is pre-filled; leave it empty to remove that frame's
   keyframe. Keyframes show as white diamonds on the Speed track;
3. as a fallback with no GPS, the **slope length** (Trail settings, in metres): how far the skier travels between Run range
   start and end, so the average is length / time. Your keyframes still correct it locally;
4. otherwise a 15 km/h guess, and the status line says so.

### 2. Auto load / save next to the video

With `npm start`, a video opened from `video/` loads `video/<name>.json` automatically, and *Export metadata* writes it
there (the previous version is kept as `<name>.json.bak`). Nothing else to set up.
The json always carries its video's name: switching videos clears the page and loads the new video's json. *Import
metadata* lists the jsons in `video/` and only imports one into the video it was made for (a json for another video
opens that video), and the server refuses to save one video's metadata under another video's name.

For a local file opened without the server: click **📁 Grant video folder** once. After that, opening `run.MP4` loads `run.json` from the same folder, and *Export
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

### 6. Skier profiles and a personal skeleton model

**＋ Skier** (header, `npm start`) creates a profile: name, gender, age, height, weight, ski or snowboard, ski/board
length, level, notes. It is saved as `record/<name>/profile.json`. The selected skier's height is what the page uses to turn body size into distance (there is no separate height field); with no skier selected it uses the height saved in the json, or 1.75 m.

**🏋 Train** (shown once a skier is selected) uses the skeleton keyframes you corrected as labels to train a pose model
for that skier:

1. Pick the video and its json in `video/`, then the keyframes (all, full skeletons only, every n-th; click a frame
   number to jump there). *Save page annotations first* writes your current annotations into the json before
   training reads it.
2. Each keyframe becomes a tight square crop of the skier (1.25 × the skeleton's bounding box, resized to the image size)
   in `record/<name>/training/crops/`, listed in `training/metadata.json` with its source box and normalized keypoints.
3. Ultralytics YOLO11-pose is fine-tuned with all 33 MediaPipe landmarks (Apple GPU / MPS when available). Every 5th
   3-second block is held out, so neighbouring frames never land in both sets.
4. The new model and MediaPipe are both scored on the held-out keyframes (error divided by torso length, feet, PCK).
   The table appears in the dialog and in `training/report.json`. The model is `training/model.pt`.

Then run pose detection with it (MediaPipe stays the fallback for frames the model is unsure about):

```bash
uv run pipeline/pose.py video/run.MP4 --person NAME
```

The dialog's *Run pose with this skier's model* does the same and offers to import the result. The same training from
the command line:

```bash
uv run pipeline/train_person.py --person NAME --video video/run.MP4 --json video/run.json --epochs 80
```

```
record/<name>/profile.json
record/<name>/training/metadata.json   crops + labels + run history
record/<name>/training/report.json     last held-out comparison with MediaPipe
record/<name>/training/model.pt        the skier's model
record/<name>/training/{crops,eval,dataset,runs}/
```

Compare the report before you rely on the model. With few keyframes or few epochs it is worse than MediaPipe.

#### Analyze all with a trained skier: MediaPipe + the skier's model, fused

There is still one **⚡ Analyze all** button. With no skier selected, or a skier without a trained model, it runs MediaPipe
exactly as before. With a trained skier selected, every frame also goes through the skier's model in the page
(`training/model.onnx`, onnxruntime-web on WebGPU), cropped like its training images, and the two detections are fused
(`web/js/fuse.js`):

- **Different people** (hip centres more than one torso apart): the detection that continues the previous frames' motion
  wins.
- **Left / right**: both are aligned to the previous frames, so MediaPipe's left/right flips are caught.
- **Per joint**: where the two agree (closer than τ × torso), they are averaged, weighted by confidence and the
  *MediaPipe ⟷ skier* bias. Where they disagree, the one nearer the predicted motion wins, and between τ and 2τ the
  result fades from the average to the winner.
- **Defaults**: bias and τ are tuned per skier on the held-out keyframes during training (`report.json` → `fusion`).
- **Staying on the right person** (every Analyze all, with or without a trained skier): the skier's clothing colours
  (torso colour histogram, learned from the first frames) must match, the hips must be on screen, and the body cannot jump
  far or change size abruptly between frames. After the skier has been lost for a while, re-acquiring needs a closer
  colour match. This keeps the tracker off people passing by, ghost skeletons in the trees and the camera operator's own
  shadow.

Both raw detections are kept per frame (`frames[].cand` in the json). The **Fusion** row in the skeleton panel re-fuses
instantly, with no re-detection: move the bias slider, change τ, *Show both detections* (MediaPipe blue, skier model
pink), or force *MediaPipe* / *Skier model* for the current frame ± influence. Your skeleton keyframes still win over
everything.

```bash
node tools/eval_fusion.mjs record/NAME/training/eval_candidates.json
node tools/eval_fusion.mjs video/run.json
```

The first command gives accuracy against your held-out labels. The second gives stability on a video analyzed with a
trained skier: jitter, bone-length consistency, left/right flips and jumps for MediaPipe only, the skier's model only and
the fusion, on identical crops. To export and re-evaluate an existing model without retraining:
`uv run pipeline/train_person.py --person NAME --eval-only`.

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
lists), model weights and render folders, plus the whole `video/` and `record/` folders (skier profiles, training
crops and models). Before pushing, run:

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
