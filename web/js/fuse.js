/* Fusing two skeleton detectors frame by frame (pure functions: used by the page and by tools/eval_fusion.mjs).
   A = MediaPipe Pose, B = the skier's own model (record/<name>/training/model.onnx). Both give 33 landmarks [x, y, confidence]
   in source pixels.

   Why both: measured on held-out keyframes, MediaPipe is the more precise one when it is right, but now and then it is badly
   wrong (another person, left/right flipped, a limb thrown off). The skier's model is rarely far off, but less precise.
   So: where the two agree, average them (weighted towards the precise one); where they disagree, the detection that continues
   the motion of the previous frames wins; when there is no history, the skier's model (the robust one) wins.

   Params
     bias   0 … 1   0 = MediaPipe only, 1 = the skier's model only; in between: weight of B in the average (default from training)
     agree  τ       two joints "agree" when they are closer than τ × torso length; between τ and 2τ the result fades from the
                    average to the winner
     minConf        landmarks below this confidence count as missing for that model
     groups  {face, torso, arms, legs, feet}: bias per body part, tuned on the skier's held-out keyframes (e.g. MediaPipe's feet
                    are often wrong, so feet lean on the skier's model); base = the global bias they were tuned at. Moving the
                    slider (bias) shifts every part by the same amount.
*/
export const GROUP_OF = Array.from({ length:33 }, (_, j) => j <= 10 ? 'face' : [11, 12, 23, 24].includes(j) ? 'torso' : j <= 22 ? 'arms' : j <= 28 ? 'legs' : 'feet');
export const GROUPS = ['face', 'torso', 'arms', 'legs', 'feet'];
const clamp01 = x => Math.max(0, Math.min(1, x));
// bias per joint: the part's tuned value, shifted by how far the slider moved from where it was tuned
export function biasPerJoint(p){
  const base = p.base ?? p.bias, d = p.bias - base;
  return GROUP_OF.map(g => clamp01((p.groups?.[g] ?? base) + d));
}
export const FUSE_DEFAULTS = { bias:0.35, agree:0.15, minConf:0.2 };
export const LR_PAIRS = [[1,4],[2,5],[3,6],[7,8],[9,10],[11,12],[13,14],[15,16],[17,18],[19,20],[21,22],[23,24],[25,26],[27,28],[29,30],[31,32]];
const SW = (() => { const m = Array.from({ length:33 }, (_, j) => j); for(const [a, b] of LR_PAIRS){ m[a] = b; m[b] = a; } return m; })();
const swap = L => L && SW.map(j => L[j]);
const mid = (L, a, b) => [(L[a][0] + L[b][0]) / 2, (L[a][1] + L[b][1]) / 2];
const d2 = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
const BODY = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];

export function torsoOf(L){
  if(!L) return null;
  const t = d2(mid(L, 11, 12), mid(L, 23, 24));
  return t > 1 ? t : null;
}
// mean distance over the body joints, in pixels
function poseDist(P, Q){ let s = 0; for(const j of BODY) s += d2(P[j], Q[j]); return s / BODY.length; }
// keep L as it is, or flip its left/right, whichever is closer to the reference pose
function alignLR(L, ref){
  if(!L || !ref) return L;
  const S = swap(L);
  return poseDist(S, ref) < poseDist(L, ref) * 0.8 ? S : L;      // only flip when clearly better (no flicker on side views)
}
// constant-velocity prediction from the two previous fused frames (null when there is no recent history)
export function predict(h1, h2, gap1 = 1, gap2 = 2){
  if(!h1) return null;
  if(!h2) return h1;
  const k = gap1 / Math.max(1, gap2 - gap1);
  return h1.map((p, j) => [p[0] + (p[0] - h2[j][0]) * k * 0.6, p[1] + (p[1] - h2[j][1]) * k * 0.6, p[2]]);   // damped
}

/* One frame. A, B: 33×[x,y,c] or null; ref: predicted pose from history (or null); force: 'mp' | 'pm' | null
   → { L, used:'both'|'mp'|'pm', agree: mean joint distance / torso (both present), pick: share of joints decided by a winner } */
export function fuseFrame(A, B, ref, P = FUSE_DEFAULTS, force = null){
  const p = { ...FUSE_DEFAULTS, ...P };
  if(force === 'mp' && A) return { L:alignLR(A, ref), used:'mp' };
  if(force === 'pm' && B) return { L:alignLR(B, ref), used:'pm' };
  if(!A && !B) return null;
  if(p.bias <= 0 && A) return { L:alignLR(A, ref), used:'mp' };
  if(p.bias >= 1 && B) return { L:alignLR(B, ref), used:'pm' };
  if(!A || !B){ const L = alignLR(A || B, ref); return { L, used:A ? 'mp' : 'pm' }; }
  const T = torsoOf(B) || torsoOf(A) || 40;
  // left/right: both follow the history; without history MediaPipe follows the skier's model
  B = alignLR(B, ref); A = alignLR(A, ref || B);
  // two different people / places: whole-pose choice
  const gap = d2(mid(A, 23, 24), mid(B, 23, 24)) / T;
  if(gap > 1.0){
    const useA = ref ? poseDist(A, ref) < poseDist(B, ref) : p.bias < 0.15;
    return { L:useA ? A : B, used:useA ? 'mp' : 'pm', agree:gap };
  }
  const L = new Array(33), BJ = biasPerJoint(p); let agreeSum = 0, picks = 0;
  for(let j = 0; j < 33; j++){
    const bj = BJ[j];
    const a = A[j], b = B[j];
    const ca = a[2] >= p.minConf ? a[2] : 0, cb = b[2] >= p.minConf ? b[2] : 0;
    if(!ca && !cb){ L[j] = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, Math.max(a[2], b[2])]; continue; }
    if(!ca){ L[j] = b.slice(); continue; }
    if(!cb){ L[j] = a.slice(); continue; }
    const wa = (1 - bj) * ca + 1e-6, wb = bj * cb + 1e-6, w = wa + wb;
    const avg = [(a[0] * wa + b[0] * wb) / w, (a[1] * wa + b[1] * wb) / w, (a[2] * wa + b[2] * wb) / w];
    const d = d2(a, b) / T; agreeSum += d;
    const g = Math.min(1, Math.max(0, (d - p.agree) / p.agree));          // 0 = agree … 1 = clear disagreement
    if(g === 0){ L[j] = avg; continue; }
    picks++;
    // winner: closer to the motion of the previous frames; no history → the more robust skier model (unless bias says otherwise)
    const win = ref ? (d2(a, ref[j]) <= d2(b, ref[j]) ? a : b) : (bj >= 0.15 ? b : a);
    L[j] = [avg[0] + (win[0] - avg[0]) * g, avg[1] + (win[1] - avg[1]) * g, avg[2]];
  }
  return { L, used:'both', agree:agreeSum / 33, pick:picks / 33 };
}

/* All frames in time order (re-fuse after a parameter change; no re-detection).
   frames[i].cand = { mp, pm }; overrides: [{ i, use:'mp'|'pm', r }] (frames i-r … i+r)
   → array of fuseFrame results (null where nothing was detected) */
export function fuseAll(frames, P = FUSE_DEFAULTS, overrides = []){
  const N = frames.length, force = new Array(N).fill(null);
  for(const o of overrides || []) for(let i = Math.max(0, o.i - (o.r || 0)); i <= Math.min(N - 1, o.i + (o.r || 0)); i++) force[i] = o.use;
  const out = new Array(N).fill(null);
  let h1 = null, h2 = null, i1 = -9, i2 = -9;
  for(let i = 0; i < N; i++){
    const c = frames[i]?.cand; if(!c || (!c.mp && !c.pm)) continue;
    const ref = i - i1 <= 3 ? predict(h1, i - i2 <= 6 ? h2 : null, i - i1, i - i2) : null;
    const r = fuseFrame(c.mp, c.pm, ref, P, force[i]);
    out[i] = r;
    if(r){ h2 = h1; i2 = i1; h1 = r.L; i1 = i; }
  }
  return out;
}
