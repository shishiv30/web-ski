/* Pose rules: body-orientation classifier + anatomical constraints learned from hand-annotated keyframes.
   Pure module (no DOM). Works on a "shape": 33 × [x, y, vis] relative to the hip centre, divided by body height in px
   (see shapeOf in solver.js) — the same numbers come out for any video size.

   Rules (switched on/off and tuned in the page: "Trail settings · Annotations" → Pose rules; checked with tools/eval_pose.mjs):
     R1 feet  — filmed from behind, the heel is lower in the frame than the toe (heel.y > toe.y). A foot that breaks it is rebuilt
                from its ankle with the typical heel / toe offsets of your annotated back-view keyframes (the prior).
     R3 legs  — hip above knee above ankle (held in every annotated keyframe). A leg that breaks it on a raw detection is not
                trusted for that frame: its knee / ankle / heel / toe get no weight and are filled from neighbouring frames.
     R2 side  — side view: the side the skier faces is lower (facing left → left shoulder + hip lower than right ones).
                Only used to settle the left/right labelling when the keyframes do not decide it. */
import { DEFAULT_PRIOR } from './pose_prior.default.js';

const clamp01 = x => Math.max(0, Math.min(1, x));
const FEET = [[27, 29, 31], [28, 30, 32]];          // ankle, heel, toe (left, right)

export const DEFAULT_RULES = {
  feet: { on: true, strength: 1, margin: 0.0 },     // margin: body heights the heel must be below the toe
  side: { on: false, minSide: 0.6 },
  legs: { on: true },
  post: true,                                        // also check the final (smoothed / interpolated) skeleton
};

/* orientation of one skeleton (pixels or shape units)
   side   0 = shoulders square to the camera … 1 = pure side view
   facing −1 = facing image-left, +1 = image-right (nose vs shoulder centre)
   back   +1 = seen from behind (left shoulder on the image-left), −1 = from the front */
export function orientOf(L, prior = DEFAULT_PRIOR){
  const sm = [(L[11][0] + L[12][0]) / 2, (L[11][1] + L[12][1]) / 2], hm = [(L[23][0] + L[24][0]) / 2, (L[23][1] + L[24][1]) / 2];
  const torso = Math.hypot(sm[0] - hm[0], sm[1] - hm[1]) || 1e-6;
  const r = (Math.abs(L[11][0] - L[12][0]) + Math.abs(L[23][0] - L[24][0]) * 0.6) / 1.6 / torso;
  const { sideLo, sideHi } = prior.orient;
  const side = clamp01((sideHi - r) / (sideHi - sideLo));
  const facing = L[0][0] < sm[0] ? -1 : 1;
  const back = (L[12][0] - L[11][0]) + (L[24][0] - L[23][0]) >= 0 ? 1 : -1;
  return { side, facing, back, ratio: r };
}
export const orientName = o => o.side > 0.5 ? (o.facing < 0 ? 'side-left' : 'side-right') : o.back > 0 ? 'back' : 'front';

/* R1: returns a new shape (or the same one) with feet that break "heel below toe" rebuilt from the ankle. */
export function ruleFeet(sh, o, cfg = DEFAULT_RULES.feet, prior = DEFAULT_PRIOR){
  if(!cfg?.on || o.back < 0) return sh;
  const w = clamp01(cfg.strength ?? 1) * clamp01((1 - o.side) * 2);       // fades out towards side views
  if(w <= 0) return sh;
  let out = sh;
  for(const [a, h, t] of FEET){
    if(sh[h][1] >= sh[t][1] + (cfg.margin ?? 0)) continue;
    if(out === sh) out = sh.map(p => p.slice());
    const ph = prior.foot[h], pt = prior.foot[t];
    for(const [j, p] of [[h, ph], [t, pt]]){
      out[j][0] += (sh[a][0] + p[0] - out[j][0]) * w;
      out[j][1] += (sh[a][1] + p[1] - out[j][1]) * w;
    }
  }
  return out;
}

/* R2: in a clear side view, does this labelling put the facing side lower? +1 yes, −1 no (swap would fix it), 0 undecided */
export function sideVote(sh, o, cfg = DEFAULT_RULES.side){
  if(!cfg?.on || o.side < (cfg.minSide ?? 0.6)) return 0;
  const d = (sh[11][1] - sh[12][1]) + (sh[23][1] - sh[24][1]);           // > 0: left side lower
  if(Math.abs(d) < 0.01) return 0;
  return (o.facing < 0) === (d > 0) ? 1 : -1;
}

/* R3: joints to ignore on this frame (legs whose hip → knee → ankle order is broken), or null */
export function legsReject(sh, cfg = DEFAULT_RULES.legs){
  if(!cfg?.on) return null;
  let bad = null;
  for(const [h, k, a, ...rest] of [[23, 25, 27, 29, 31], [24, 26, 28, 30, 32]])
    if(!(sh[h][1] < sh[k][1] && sh[k][1] < sh[a][1])) (bad ||= []).push(k, a, ...rest);
  return bad;
}
