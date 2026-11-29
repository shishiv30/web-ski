import { orientOf, ruleFeet, sideVote, legsReject } from './rules.js';
import { DEFAULT_PRIOR } from './pose_prior.default.js';
/* Pose solver + signal helpers — pure module (no DOM, no page state).
   Used by the analyzer page (web/js/app.js) and by tools/eval_pose.mjs under Node. */
// annotation box at frame i: exact on a box frame, linear between two boxes ≤ 3 s apart, held ±0.7 s around a lone one
export function boxAt(boxes, fps, i, withKind){
  const b = (boxes || []).slice().sort((x,y) => x.i-y.i); if(!b.length) return null;
  let j = 0; while(j < b.length && b[j].i < i) j++; const A = b[j-1], B = b[j];
  let box = null, exact = false;
  if(B && B.i === i){ box = B.box; exact = true; }
  else if(A && B && B.i - A.i <= fps*3){ const t = (i-A.i)/(B.i-A.i); box = A.box.map((v,k) => v + (B.box[k]-v)*t); }
  else for(const X of [A,B]) if(X && Math.abs(X.i-i) <= fps*0.7){ box = X.box; break; }
  return withKind ? (box ? { box, exact } : null) : box;
}
export const dist2 = (a,b) => Math.hypot(a[0]-b[0], a[1]-b[1]);
export function bodyPxOf(L){
  const m = (a,b) => [(L[a][0]+L[b][0])/2, (L[a][1]+L[b][1])/2];
  const sh = m(11,12), hp = m(23,24), kn = m(25,26), an = m(27,28);
  return (dist2(L[0], sh) + dist2(sh, hp) + dist2(hp, kn) + dist2(kn, an)) * 1.08;
}
export const win = (arr, i, r, fn) => { const v = []; for(let k = Math.max(0,i-r); k <= Math.min(arr.length-1, i+r); k++) if(arr[k] != null && isFinite(arr[k])) v.push(arr[k]); return v.length ? fn(v) : null; };
export const mean = v => v.reduce((a,b) => a+b, 0)/v.length;
export const med = v => { v.sort((a,b) => a-b); return v[v.length >> 1]; };
export const medf = (arr, r) => arr.map((x,i) => x == null ? null : win(arr, i, r, med));
export const clamp = (x, a=0, b=100) => Math.max(a, Math.min(b, x));
export function fillNull(arr){
  let last = null; const out = arr.slice();
  for(let i=0;i<out.length;i++){ if(out[i] != null) last = out[i]; else out[i] = last; }
  last = null; for(let i=out.length-1;i>=0;i--){ if(out[i] != null) last = out[i]; else out[i] = last; }
  return out;
}
// missing values: linear between neighbours, ends held at the nearest value
export function lerpNull(arr){
  const out = arr.slice(); let p = -1;
  for(let i=0;i<=out.length;i++){
    if(i < out.length && out[i] == null) continue;
    if(p >= 0 && i < out.length) for(let k=p+1;k<i;k++) out[k] = out[p] + (out[i]-out[p])*(k-p)/(i-p);
    else if(p < 0 && i < out.length) for(let k=0;k<i;k++) out[k] = out[i];
    else if(p >= 0) for(let k=p+1;k<out.length;k++) out[k] = out[p];
    p = i;
  }
  return out;
}
/* ============ Signal processing helpers ============ */
export const KC = {};
export const kern = sig => { const key = sig.toFixed(2); if(KC[key]) return KC[key];
  const r = Math.max(1, Math.ceil(sig*3)), K = []; let s = 0;
  for(let k=-r;k<=r;k++){ const w = Math.exp(-k*k/(2*sig*sig)); K.push(w); s += w; }
  return KC[key] = { r, K, s }; };
// Gaussian smoothing with gaps / weights; outputs null when valid weight in the window < minW (no inventing across long gaps)
export function gsmooth(arr, sig, w, minW=0.04){
  const N = arr.length, out = new Array(N).fill(null); if(sig < 0.5) return arr.slice();
  const { r, K, s } = kern(sig);
  for(let i=0;i<N;i++){
    let a = 0, ws = 0;
    for(let k=-r;k<=r;k++){ const j = i+k; if(j < 0 || j >= N) continue; const x = arr[j]; if(x == null || !isFinite(x)) continue;
      const ww = K[k+r]*(w ? w[j] : 1); if(!ww) continue; a += x*ww; ws += ww; }
    out[i] = ws/s >= minW ? a/ws : null;
  }
  return out;
}
export const SWAP = [[1,4],[2,5],[3,6],[7,8],[9,10],[11,12],[13,14],[15,16],[17,18],[19,20],[21,22],[23,24],[25,26],[27,28],[29,30],[31,32]];
// default stance seen from behind (unit-box coords, left side on the left of the frame)
export const TPL = [[.5,.07],[.47,.05],[.45,.05],[.43,.05],[.53,.05],[.55,.05],[.57,.05],[.41,.07],[.59,.07],[.48,.1],[.52,.1],
  [.36,.2],[.64,.2],[.3,.36],[.7,.36],[.3,.5],[.7,.5],[.29,.53],[.71,.53],[.3,.54],[.7,.54],[.31,.52],[.69,.52],
  [.41,.5],[.59,.5],[.4,.7],[.6,.7],[.4,.9],[.6,.9],[.4,.94],[.6,.94],[.41,.99],[.59,.99]];
export const swapLR = L => { const o = L.map(p => p.slice()); for(const [a,b] of SWAP){ o[a] = L[b].slice(); o[b] = L[a].slice(); } return o; };
export const poseTemplate = b => TPL.map(([u,v]) => [b[0] + u*b[2], b[1] + v*b[3], 0.9]);
// keyframe absolute positions → offset from the pre-edit skeleton; linear between two keyframes (≤2× range), linear falloff over the range around a lone one
// edit weight: 100% yours within R/2 of the edited frame, cosine fade from R/2 to R
export const poseW = (d, R) => d <= R/2 ? 1 : d >= R ? 0 : 0.5 + 0.5*Math.cos(Math.PI*(d - R/2)/(R/2));
/* ============ Pose solver v2: manual keyframes / boxes win ============
   1. Solve once ignoring keyframes (P1), used to complete keyframes where only some joints were edited
   2. Build a "reference track" from keyframes + boxes (position / size / pose, linear between keyframes ≤4 s apart)
   3. Raw detection disagrees with the reference (wrong person, wrong size, garbled pose) → drop the frame; one joint far off → drop that joint; left/right swapped → swap back
   4. Position, size and pose (relative to hips, normalized by height) are smoothed separately, then keyframe offsets are carried across the whole keyframe interval (not just ±0.5 s)
   5. Frames with no usable detection: interpolate between keyframes / boxes */
export const SJ = [0,11,12,13,14,15,16,23,24,25,26,27,28];
export const FOOT = {29:27, 31:27, 30:28, 32:28};       // heel / toe → own ankle
export const hipOf = L => [(L[23][0]+L[24][0])/2, (L[23][1]+L[24][1])/2];
export const shapeOf = (L, r, s) => L.map(p => [(p[0]-r[0])/s, (p[1]-r[1])/s, p[2] ?? 0.8]);
export const shErr = (A, B) => { let e = 0; for(const j of SJ) e += Math.hypot(A[j][0]-B[j][0], A[j][1]-B[j][1]); return e/SJ.length; };
export function fillGaps(o, maxLen){
  let last = -1;
  for(let i=0;i<o.length;i++){ if(o[i] == null) continue;
    if(last >= 0 && i - last > 1 && i - last <= maxLen){ const a = o[last], b = o[i]; for(let k=last+1;k<i;k++) o[k] = a + (b-a)*(k-last)/(i-last); }
    last = i; }
  return o;
}
export function solvePoses(F, fps, raw, wB, ann, opt = {}){
  const annBoxAt = (i, k) => boxAt(ann.boxes, fps, i, k);
  // pose rules (rules.js): off unless opt.rules is given; never applied to your keyframes
  const RU = opt.rules || null, PR = opt.prior || DEFAULT_PRIOR;
  const vote = sh => RU ? sideVote(sh, orientOf(sh, PR), RU.side) : 0;
  const lrFlip = sh => { const v = vote(sh); return v ? v < 0 : ori(sh) < -0.08; };
  const ori = A => (A[12][0]-A[11][0]) + (A[24][0]-A[23][0]);
  const feet = sh => RU?.feet?.on ? ruleFeet(sh, orientOf(sh, PR), RU.feet, PR) : sh;
  const N = F.length, G = fps*4, FADE = Math.round(fps*1.5);
  const C = raw.map((L,i) => { if(!L) return null; const r = hipOf(L), s = bodyPxOf(L); if(!(s > 4)) return null;
    return { r, s, sh:shapeOf(L, r, s), w:F[i].src === 'det' ? 1 : 0.35 }; });
  const T0 = poseTemplate([0,0,100,100]), TPLSH = shapeOf(T0, hipOf(T0), bodyPxOf(T0));
  // box → hip position / body size: auto-calibrated on frames that have both a box and your edited skeleton (your boxes are usually looser than the body)
  const cal = { x:[], y:[], s:[] };
  for(const bx of ann.boxes || []) for(const e of ann.pose || []){
    if(Math.abs(e.i - bx.i) > 5 || !e.p || Object.keys(e.p).length < 33) continue;
    const U = Array.from({ length:33 }, (_, j) => e.p[j]), h = hipOf(U), [x, y, w, hh] = bx.box;
    cal.x.push((h[0]-x)/w); cal.y.push((h[1]-y)/hh); cal.s.push(bodyPxOf(U)/hh);
  }
  const cm = (v, d, lo, hi) => v.length >= 2 ? clamp(med(v.slice()), lo, hi) : d;
  const BC = { x:cm(cal.x, 0.54, 0.35, 0.65), y:cm(cal.y, 0.575, 0.45, 0.7), s:cm(cal.s, 0.62, 0.45, 0.9) };
  // horizontal position prefers the image-located skier centre (fx), else the calibrated ratio
  const BOX = (ann.boxes || []).filter(b => F[b.i]).map(b => { const [x, y, w, h] = b.box; return { i:b.i, box:true, r:[x + (b.fx ?? BC.x)*w, y + BC.y*h], s:BC.s*h }; })
    .sort((a,b) => a.i-b.i);
  // box tightness varies, so body size from one box is noisy → use the median of neighbouring boxes within ±1.5 s
  for(const b of BOX){ const v = BOX.filter(c => Math.abs(c.i - b.i) <= fps*1.5).map(c => c.s); b.sm = med(v.slice()); }
  // the default pose (no skeleton) is fitted into the box with the same ratio
  const tplIn = b => { const [x, y, w, h] = b, r = [x + BC.x*w, y + BC.y*h], sz = BC.s*h; return TPLSH.map(p => [r[0] + p[0]*sz, r[1] + p[1]*sz, 0.6]); };
  const near = (A, i, gap, hold) => {
    let lo = 0, hi = A.length; while(lo < hi){ const m = (lo+hi) >> 1; if(A[m].i < i) lo = m+1; else hi = m; }
    const B = A[lo], P = A[lo-1];
    if(B && B.i === i) return { a:B, b:B, t:0, d:0 };
    if(P && B && B.i - P.i <= gap) return { a:P, b:B, t:(i-P.i)/(B.i-P.i), d:Math.min(i-P.i, B.i-i) };
    const X = [P,B].filter(Boolean).sort((x,y) => Math.abs(x.i-i) - Math.abs(y.i-i))[0];
    return X && Math.abs(X.i-i) <= hold ? { a:X, b:X, t:0, d:Math.abs(X.i-i) } : null;
  };
  // one channel: weighted smoothing of raw → keyframe offsets linear across intervals (1.5 s fade on open ends) → exact at keyframes → short gaps filled linearly
  const fuse = (vals, w, A, sig, fillMax) => {
    const o = gsmooth(vals, sig, w, 0.12);
    const D = A.filter(k => o[k.i] != null).map(k => ({ i:k.i, d:k.v - o[k.i] }));
    if(D.length){ let p = 0;
      for(let i=0;i<N;i++){ if(o[i] == null) continue;
        while(p < D.length && D[p].i < i) p++;
        const B = D[p], P = D[p-1]; let d = 0;
        if(B && B.i === i) d = B.d;
        else if(P && B && B.i - P.i <= G){
          // cubic Hermite (Catmull-Rom tangents) between keyframes: no velocity kink at each keyframe → no twitch; still exact at keyframes
          const h = B.i - P.i, t = (i - P.i)/h, t2 = t*t, t3 = t2*t;
          const tan = q => { const L = D[q-1], R = D[q+1], C = D[q];
            const l = L && C.i - L.i <= G ? L : null, r = R && R.i - C.i <= G ? R : null;
            return l && r ? (r.d - l.d)/(r.i - l.i) : l ? (C.d - l.d)/(C.i - l.i) : r ? (r.d - C.d)/(r.i - C.i) : 0; };
          d = (2*t3 - 3*t2 + 1)*P.d + (t3 - 2*t2 + t)*h*tan(p-1) + (-2*t3 + 3*t2)*B.d + (t3 - t2)*h*tan(p); }
        else { const X = [P,B].filter(Boolean).sort((x,y) => Math.abs(x.i-i) - Math.abs(y.i-i))[0]; if(X) d = X.d*poseW(Math.abs(X.i-i), FADE); }
        o[i] += d; } }
    for(const k of A) o[k.i] = k.v;
    return fillGaps(o, fillMax);
  };
  function run(K, base){
    const ks = new Set(K.map(k => k.i));
    const AR = [...K, ...BOX.filter(b => !ks.has(b.i))].sort((a,b) => a.i-b.i);
    // reference position: previous pass track + keyframe offsets when available (follows the camera); otherwise straight interpolation between keyframes / boxes
    let RF = null;
    if(base){ const one = base.rx.map(v => v == null ? 0 : 1);
      RF = { x:fuse(base.rx, one, AR.map(k => ({ i:k.i, v:k.r[0] })), 0.4, G), y:fuse(base.ry, one, AR.map(k => ({ i:k.i, v:k.r[1] })), 0.4, G),
             s:fuse(base.sz, one, AR.map(k => ({ i:k.i, v:k.s })), 0.4, G) }; }
    const acc = new Array(N).fill(null);
    for(let i=0;i<N;i++){
      const c = C[i]; if(!c) continue;
      const rr = near(AR, i, G, fps*1.5);
      if(rr){ const t = rr.t; let r0 = [rr.a.r[0] + (rr.b.r[0]-rr.a.r[0])*t, rr.a.r[1] + (rr.b.r[1]-rr.a.r[1])*t], s0 = rr.a.s + (rr.b.s - rr.a.s)*t;
        if(RF && RF.x[i] != null && RF.y[i] != null && RF.s[i] != null){ r0 = [RF.x[i], RF.y[i]]; s0 = RF.s[i]; }
        const tol = 1 + Math.min(1, rr.d/(fps*1.5)), dd = Math.hypot(c.r[0]-r0[0], c.r[1]-r0[1])/s0, q = c.s/s0;
        if(dd > 0.35*tol || q < 0.75/(1 + 0.2*(tol-1)) || q > 1.45*(1 + 0.2*(tol-1))) continue;       // wrong person / wrong size
      } else if(!wB[i]) continue;
      let sh = c.sh, jw = null;
      // filmed from behind: left shoulder / hip should be on the left (swap back when clearly reversed). The detector often flips L/R frame to frame; averaging those collapses the body into a line
      const rs = K.length ? near(K, i, fps*3.5, fps) : null;
      if(rs){ const t = rs.t, s0 = rs.a.sh.map((p,j) => [p[0] + (rs.b.sh[j][0]-p[0])*t, p[1] + (rs.b.sh[j][1]-p[1])*t]);
        const tol = 1 + 0.6*Math.min(1, rs.d/(fps*1.5));
        const e = shErr(sh, s0), shs = swapLR(sh), es = shErr(shs, s0);
        if(es + 0.08 < e || (!(e + 0.08 < es) && lrFlip(sh))) sh = shs;                              // left/right swapped
        if(Math.min(e, es) > 0.32*tol) continue;                                                           // garbled pose
        jw = sh.map((p,j) => Math.hypot(p[0]-s0[j][0], p[1]-s0[j][1]) > 0.3*tol ? 0 : 1);                 // one joint too far off
      }
      if(!rs && lrFlip(sh)) sh = swapLR(sh);
      const rej = RU ? legsReject(sh, RU.legs) : null;
      if(rej){ jw ||= sh.map(() => 1); for(const j of rej) jw[j] = 0; }
      sh = feet(sh);
      acc[i] = { sh, jw, w:c.w };
    }
    const wR = acc.map(a => a ? a.w : 0);
    const FM = fps*6;   // interpolate straight across up to 6 s without usable detection between keyframes / boxes
    // boxes are only a rough guide: skip box positioning when your edited skeleton is within ±5 frames or an accepted detection within ±2 frames;
    // size: keyframes win within 0.5 s; otherwise box sizing uses the median of neighbouring boxes (tightness varies)
    const nearK = (i, r) => K.some(k => Math.abs(k.i - i) <= r);
    const nearA = i => { for(let d=-2; d<=2; d++) if(acc[i+d]) return true; return false; };
    const ARp = AR.filter(a => !a.box || (!nearK(a.i, fps*0.15) && !nearA(a.i)));
    const ARs = [...K, ...BOX.filter(b => !ks.has(b.i) && !nearK(b.i, fps*0.5) && !nearA(b.i)).map(b => ({ i:b.i, s:b.sm }))].sort((a,b) => a.i-b.i);
    const rx = fuse(C.map(c => c?.r[0] ?? null), wR, ARp.map(k => ({ i:k.i, v:k.r[0] })), fps*0.08, FM);
    const ry = fuse(C.map(c => c?.r[1] ?? null), wR, ARp.map(k => ({ i:k.i, v:k.r[1] })), fps*0.08, FM);
    let sz = fuse(C.map(c => c?.s ?? null), wR, ARs.map(k => ({ i:k.i, v:k.s })), fps*0.3, FM);
    // frames with a position but size anchors far apart (> 6 s): interpolate size linearly so the skeleton does not vanish
    if(sz.some((v,i) => v == null && rx[i] != null)){ const lp = lerpNull(sz); sz = sz.map((v,i) => v ?? (rx[i] != null ? lp[i] : null)); }
    const SH = [];
    for(let j=0;j<33;j++){
      let w = acc.map(a => a ? a.w*(a.jw ? a.jw[j] : 1)*Math.max(0.05, a.sh[j][2]) : 0);
      const V = gsmooth(acc.map(a => a ? a.sh[j][2] : null), fps*0.06, w, 0.12);
      const an = FOOT[j];
      if(an != null){
        // heel / toe: tiny and noisy from behind → smoothed as an offset from its ankle (σ ≈ 0.2 s), samples > 0.05 body heights off
        // the ±0.3 s median are dropped; your keyframes stay exact (fuse pins them and carries their offsets across the interval)
        const rx = acc.map(a => a ? a.sh[j][0] - a.sh[an][0] : null), ry = acc.map(a => a ? a.sh[j][1] - a.sh[an][1] : null);
        const rm = Math.max(1, Math.round(fps*0.3)), mx = medf(rx, rm), my = medf(ry, rm);
        w = w.map((v,i) => v && Math.hypot(rx[i]-mx[i], ry[i]-my[i]) > 0.05 ? 0 : v);
        const X = fillNull(fuse(rx, w, K.map(k => ({ i:k.i, v:k.sh[j][0] - k.sh[an][0] })), fps*0.2, N));
        const Y = fillNull(fuse(ry, w, K.map(k => ({ i:k.i, v:k.sh[j][1] - k.sh[an][1] })), fps*0.2, N));
        SH.push([SH[an][0].map((v,i) => v == null || X[i] == null ? null : v + X[i]), SH[an][1].map((v,i) => v == null || Y[i] == null ? null : v + Y[i]), V]);
        continue;
      }
      const X = fuse(acc.map(a => a ? a.sh[j][0] : null), w, K.map(k => ({ i:k.i, v:k.sh[j][0] })), fps*0.06, N);
      const Y = fuse(acc.map(a => a ? a.sh[j][1] : null), w, K.map(k => ({ i:k.i, v:k.sh[j][1] })), fps*0.06, N);
      SH.push([fillNull(X), fillNull(Y), V]);
    }
    // the farther from a reliable pose (accepted detection / keyframe), the more it blends to a "ski stance from behind" rather than copying a pose from seconds away
    const dS = new Array(N).fill(1e9); let last = -1e9;
    for(let i=0;i<N;i++){ if(acc[i] || ks.has(i)) last = i; dS[i] = i - last; }
    last = 1e9; for(let i=N-1;i>=0;i--){ if(acc[i] || ks.has(i)) last = i; dS[i] = Math.min(dS[i], last - i); }
    const g0 = fps*0.3, g1 = fps*1.0;
    const out = new Array(N).fill(null);
    for(let i=0;i<N;i++){ if(rx[i] == null || ry[i] == null || sz[i] == null) continue;
      const wt = clamp((dS[i] - g0)/(g1 - g0), 0, 1);
      out[i] = Array.from({ length:33 }, (_, j) => { let x = SH[j][0][i] ?? TPLSH[j][0], y = SH[j][1][i] ?? TPLSH[j][1];
        if(wt){ x += (TPLSH[j][0] - x)*wt; y += (TPLSH[j][1] - y)*wt; }
        return [rx[i] + sz[i]*x, ry[i] + sz[i]*y, wt ? 0.5 : SH[j][2][i] ?? 0.6]; }); }
    return { L:out, acc, rx, ry, sz, dS };
  }
  const P1 = run([]);
  const E = (ann.pose || []).filter(e => F[e.i] && e.p && Object.keys(e.p).length).sort((a,b) => a.i-b.i);
  const K = [];
  for(const e of E){
    let base = P1.L[e.i] ? P1.L[e.i].map(p => p.slice()) : null;
    if(!base){ const b = annBoxAt(e.i) || F[e.i].box; if(b) base = tplIn(b); }
    if(!base) continue;
    if(e.swap) base = swapLR(base);
    let U = base.map((q,j) => e.p[j] ? [e.p[j][0], e.p[j][1], 1] : q);
    const r = hipOf(U), s = bodyPxOf(U);
    // follow-cam is from behind: left shoulder/hip should be on the left. Keyframes labelled reversed are swapped back (point positions unchanged),
    // otherwise interpolating with neighbouring keyframes crosses L/R and squashes the body into a line in between
    if((U[12][0]-U[11][0]) + (U[24][0]-U[23][0]) < -0.08*s) U = swapLR(U);
    K.push({ i:e.i, r, s, sh:shapeOf(U, r, s), U });
  }
  const P = K.length ? run(K, P1) : P1;
  for(let i=0;i<N;i++){ const f = F[i]; f.manual = false;
    if(f.src === 'pend'){ f.L = null; f.q = 'pend'; continue; }
    f.L = P.L[i]; f.q = !f.L ? 'none' : P.acc[i] && f.src === 'det' ? 'det' : 'interp'; }
  // final check on the smoothed / interpolated skeleton (keyframes excluded)
  if(RU?.post && RU.feet?.on) for(let i=0;i<N;i++){ const L = F[i].L; if(!L) continue;
    const r = hipOf(L), sz = bodyPxOf(L); if(!(sz > 4)) continue;
    const sh = shapeOf(L, r, sz), fx = feet(sh); if(fx === sh) continue;
    F[i].L = fx.map((p,j) => [r[0] + p[0]*sz, r[1] + p[1]*sz, L[j][2]]); }
  for(const k of K){ const f = F[k.i]; f.L = k.U.map(p => p.slice()); f.manual = true; f.q = 'det'; }
  const dbg = { poseAcc: P.acc.filter(Boolean).length, poseRaw: C.filter(Boolean).length, poseKeys: K.length };
  // for sudden-change detection: per frame, whether the raw detection was accepted and how far the nearest reliable pose / box is
  const bset = (ann.boxes || []).map(b => b.i).sort((a,b) => a-b);
  const poseInfo = { acc:P.acc.map(Boolean), dS:P.dS, dB:Array.from({ length:N }, (_, i) => { let m = 1e9; for(const b of bset){ const d = Math.abs(b-i); if(d < m) m = d; if(b > i) break; } return m; }) };
  return { dbg, poseInfo };
}

// Hampel outlier filter: off the window median by more than t × MAD (and more than floor) → null
export function hampel(arr, r, t=3, floor=0){
  const N = arr.length, out = arr.slice();
  for(let i=0;i<N;i++){
    const x = arr[i]; if(x == null) continue;
    const v = []; for(let k = Math.max(0,i-r); k <= Math.min(N-1,i+r); k++) if(arr[k] != null && isFinite(arr[k])) v.push(arr[k]);
    if(v.length < 5) continue;
    v.sort((a,b) => a-b); const m = v[v.length >> 1];
    const dv = v.map(y => Math.abs(y-m)).sort((a,b) => a-b), mad = dv[dv.length >> 1]*1.4826;
    if(Math.abs(x-m) > Math.max(t*mad, floor)) out[i] = null;
  }
  return out;
}
export const comOf = L => {
  const sh = [(L[11][0]+L[12][0])/2, (L[11][1]+L[12][1])/2], hp = [(L[23][0]+L[24][0])/2, (L[23][1]+L[24][1])/2];
  return [hp[0]*0.62 + sh[0]*0.38, hp[1]*0.62 + sh[1]*0.38];
};

// raw landmarks fed to the solver + per-frame weight (outliers of the body centre / size → 0; detected 1, too-small 0.35)
export function poseInputs(F, fps){
  const ff = s => Math.max(1, Math.round(fps*s));
  const raw = F.map(f => f.lm && (f.src === 'det' || f.src === 'small') ? f.lm : null);
  const bp0 = raw.map(L => L ? bodyPxOf(L) : null), bpm = medf(bp0, ff(0.5));
  const cRaw = raw.map(L => L ? comOf(L) : null);
  const hx = hampel(cRaw.map((c,i) => c && bpm[i] ? c[0]/bpm[i] : null), ff(0.3), 3.5, 0.12);
  const hy = hampel(cRaw.map((c,i) => c && bpm[i] ? c[1]/bpm[i] : null), ff(0.3), 3.5, 0.12);
  const wB = raw.map((L,i) => !L || hx[i] == null || hy[i] == null || bp0[i]/bpm[i] < 0.7 || bp0[i]/bpm[i] > 1.4 ? 0 : F[i].src === 'det' ? 1 : 0.35);
  return { raw, bp0, bpm, cRaw, wB };
}
