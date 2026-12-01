#!/usr/bin/env node
/* Check the MediaPipe + skier-model fusion (web/js/fuse.js).

   With labels — held-out keyframes written by pipeline/train_person.py:
     node tools/eval_fusion.mjs record/NAME/training/eval_candidates.json [--json]
     → error vs your labels for MediaPipe, the skier's model, the fusion with default params, and a parameter sweep
       (the best bias / agree go into report.json and become that skier's defaults on the page)

   Without labels — a video analyzed on the page with a trained skier (frames carry both candidates):
     node tools/eval_fusion.mjs video/NAME.json [--skier NAME] [--bias 0.35 --agree 0.15]
     → stability: detection rate, jitter, bone-length consistency, left/right flips, foot-order violations
       for MediaPipe only, the skier's model only and the fusion, on exactly the same crops

   Two analyses of the same video (e.g. Analyze all without and with a trained skier):
     node tools/eval_fusion.mjs a.json --vs b.json */
import { readFileSync } from 'node:fs';
import { fuseFrame, fuseAll, FUSE_DEFAULTS, torsoOf, LR_PAIRS, GROUPS } from '../web/js/fuse.js';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? +args[i + 1] : d; };
const file = args.find((a, i) => !a.startsWith('--') && !['--bias', '--agree', '--vs', '--skier'].includes(args[i - 1]));
if(!file){ console.error('usage: node tools/eval_fusion.mjs <eval_candidates.json | video.json> [--json] [--bias b --agree t]'); process.exit(1); }
const J = JSON.parse(readFileSync(file, 'utf8')), asJson = args.includes('--json');
const P0 = { ...FUSE_DEFAULTS, bias:opt('--bias', FUSE_DEFAULTS.bias), agree:opt('--agree', FUSE_DEFAULTS.agree) };
const FEET = [27, 28, 29, 30, 31, 32];
const pct = v => v == null ? '   --' : (100 * v).toFixed(1).padStart(5) + '%';
const num = v => v == null ? '   --' : v.toFixed(3).padStart(6);

const BONES = [[11, 13], [13, 15], [12, 14], [14, 16], [23, 25], [25, 27], [24, 26], [26, 28], [11, 23], [12, 24]];
const median = v => { if(!v.length) return null; const s = v.slice().sort((a, b) => a - b); return s[s.length >> 1]; };
const q = (v, k) => { if(!v.length) return null; const s = v.slice().sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.floor(s.length * k))]; };
function stats(Ls, N = Ls.length){
  const jit = [], boneCV = [], tors = []; let found = 0, flips = 0, feetBad = 0, feetN = 0, jumps = 0;
  const lens = BONES.map(() => []);
  for(let i = 0; i < N; i++){
    const L = Ls[i]; if(!L) continue; found++;
    const T = torsoOf(L); if(!T) continue; tors.push(T);
    BONES.forEach(([a, b], k) => lens[k].push(Math.hypot(L[a][0] - L[b][0], L[a][1] - L[b][1]) / T));
    const A = Ls[i - 1], C = Ls[i + 1];
    if(A && C) for(let j = 0; j < 33; j++){
      if(j > 0 && j < 11) continue;          // face points: not interesting here
      jit.push(Math.hypot(C[j][0] - 2 * L[j][0] + A[j][0], C[j][1] - 2 * L[j][1] + A[j][1]) / T);
    }
    if(A){
      const sd = (X) => Math.sign((X[11][0] + X[23][0]) - (X[12][0] + X[24][0]));
      if(sd(A) !== sd(L)) flips++;
      const step = Math.hypot((L[23][0] + L[24][0]) / 2 - (A[23][0] + A[24][0]) / 2, (L[23][1] + L[24][1]) / 2 - (A[23][1] + A[24][1]) / 2) / T;
      if(step > 0.5) jumps++;
    }
    if(L[12][0] > L[11][0]) for(const [h, t] of [[29, 31], [30, 32]]){ feetN++; if(L[h][1] < L[t][1]) feetBad++; }   // back view: heel lower than toe
  }
  for(const v of lens){ if(v.length < 5) continue; const m = v.reduce((a, b) => a + b, 0) / v.length; const sd = Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length); boneCV.push(sd / m); }
  return { found:found / N, jitter:median(jit), jitter95:q(jit, 0.95), boneCV:boneCV.reduce((a, b) => a + b, 0) / boneCV.length, flips, jumps, feetBad:feetN ? feetBad / feetN : null };
}

/* ---------- two analyses of the same video: node tools/eval_fusion.mjs a.json --vs b.json ---------- */
if(args.includes('--vs')){
  const B = JSON.parse(readFileSync(args[args.indexOf('--vs') + 1], 'utf8'));
  const label = (M, f) => `${f.split('/').pop()}${M.frames.some(x => x.cand) ? ' (fused)' : ' (MediaPipe)'}`;
  const rows = [];
  for(const [M, f] of [[J, file], [B, args[args.indexOf('--vs') + 1]]]){
    rows.push([label(M, f) + ' raw', stats(M.frames.map(x => x.lm || null))]);
    rows.push([label(M, f) + ' final', stats(M.frames.map(x => x.pose || null))]);
  }
  console.log('                                         found   jitter med  jitter p95  bone CV   L/R flips  jumps  heel>toe bad');
  for(const [k, s] of rows) console.log(`${k.padEnd(40)} ${pct(s.found)}   ${num(s.jitter)}     ${num(s.jitter95)}    ${num(s.boneCV)}   ${String(s.flips).padStart(6)}   ${String(s.jumps).padStart(5)}   ${pct(s.feetBad)}`);
  console.log('raw = accepted detections (lm) · final = the smoothed skeleton the page shows and exports (pose)');
  process.exit(0);
}

if(Array.isArray(J.frames) && J.frames[0]?.gt){
  /* ---------- labelled: per-frame accuracy (keyframes are sparse, so no history: ref = null) ---------- */
  const F = J.frames;
  function score(pick){
    const all = [], feet = []; let known = 0, hit05 = 0, hit10 = 0, found = 0;
    for(const f of F){
      const L = pick(f), T = f.torso, gt = f.gt;
      if(L) found++;
      for(let j = 0; j < 33; j++){
        if(!gt[j][2]) continue; known++;
        if(!L) continue;
        const e = Math.hypot(L[j][0] - gt[j][0], L[j][1] - gt[j][1]) / T;
        all.push(e); if(FEET.includes(j)) feet.push(e);
        if(e < 0.05) hit05++; if(e < 0.10) hit10++;
      }
    }
    const m = v => v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
    const med = v => { if(!v.length) return null; const s = v.slice().sort((a, b) => a - b); return s[s.length >> 1]; };
    return { err:m(all), med:med(all), feetErr:m(feet), pck05:hit05 / known, pck10:hit10 / known, found:found / F.length };
  }
  const fused = P => f => fuseFrame(f.mp, f.pm, null, P)?.L || null;
  const res = { mediapipe:score(f => f.mp), person:score(f => f.pm), fused:score(fused(P0)) };
  // sweep: minimize mean error, tie-break on PCK@0.1
  let best = null; const grid = [];
  for(let b = 0; b <= 1.0001; b += 0.05) for(const t of [0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4]){
    const P = { ...FUSE_DEFAULTS, bias:+b.toFixed(2), agree:t }, s = score(fused(P));
    grid.push({ ...P, ...s });
    const key = s.err - 0.05 * s.pck10;
    if(!best || key < best.key) best = { key, P, s };
  }
  res.best = { ...best.s, bias:best.P.bias, agree:best.P.agree };
  // then a bias per body part (coordinate descent from the best global bias, two rounds)
  const key = s => s.err - 0.05 * s.pck10;
  let G = Object.fromEntries(GROUPS.map(g => [g, best.P.bias])), cur = best.s;
  for(let round = 0; round < 2; round++) for(const g of GROUPS){
    let bv = G[g], bs = cur;
    for(let b = 0; b <= 1.0001; b += 0.05){
      const P = { ...best.P, base:best.P.bias, groups:{ ...G, [g]:+b.toFixed(2) } }, sc = score(fused(P));
      if(key(sc) < key(bs) - 1e-6){ bs = sc; bv = +b.toFixed(2); }
    }
    G[g] = bv; cur = bs;
  }
  res.parts = { ...cur, groups:G };
  const fusion = { bias:best.P.bias, agree:best.P.agree, groups:G };
  if(asJson){ console.log(JSON.stringify({ ...res, best:res.parts, fusion })); process.exit(0); }
  console.log(`${F.length} held-out keyframes · error = joint distance / torso length (lower is better)\n`);
  console.log('                         mean    median   feet    PCK@.05  PCK@.1  found');
  const row = (n, s) => console.log(`${n.padEnd(24)} ${num(s.err)}  ${num(s.med)}  ${num(s.feetErr)}  ${pct(s.pck05)}  ${pct(s.pck10)}  ${pct(s.found)}`);
  row('MediaPipe', res.mediapipe); row("skier's model", res.person);
  row(`fused (bias ${P0.bias}, τ ${P0.agree})`, res.fused); row(`fused best (${best.P.bias}, ${best.P.agree})`, res.best);
  row('fused, bias per body part', res.parts);
  console.log('  per part: ' + GROUPS.map(g => `${g} ${G[g]}`).join(' · '));
  console.log('\nbias sweep at the best τ:');
  for(const g of grid.filter(g => g.agree === best.P.agree && Math.round(g.bias * 20) % 2 === 0)) console.log(`  bias ${g.bias.toFixed(1)}  mean ${num(g.err)}  PCK@.1 ${pct(g.pck10)}`);
} else {
  /* ---------- unlabelled video: stability on identical crops ---------- */
  const M = J, N = M.frames.length;
  const frames = M.frames.map(f => ({ cand:f.cand || null }));
  const nc = frames.filter(f => f.cand).length;
  if(!nc){ console.error('this json has no per-frame candidates: analyze the video on the page with a trained skier selected, then export'); process.exit(1); }
  // the skier's tuned fusion (as the page uses it): --skier NAME, or the defaults
  const sk = args.includes('--skier') ? JSON.parse(readFileSync(`record/${args[args.indexOf('--skier') + 1]}/training/report.json`, 'utf8')).fusion : null;
  const P = { ...P0, ...(sk ? { ...sk, base:sk.bias } : {}), ...(M.settings?.fuse || {}), ...(args.includes('--bias') ? { bias:P0.bias } : {}), ...(args.includes('--agree') ? { agree:P0.agree } : {}) };
  const fusedAll = fuseAll(frames, P, M.annotations?.fuse || []);
  const variants = {
    'MediaPipe only': frames.map(f => f.cand?.mp || null),
    "skier's model only": frames.map(f => f.cand?.pm || null),
    [`fused (bias ${P.bias}, τ ${P.agree})`]: fusedAll.map(r => r?.L || null),
  };
  const res = Object.fromEntries(Object.entries(variants).map(([k, v]) => [k, stats(v)]));
  const used = { both:0, mp:0, pm:0 }; let ag = []; for(const r of fusedAll) if(r){ used[r.used]++; if(r.agree != null) ag.push(r.agree); }
  if(asJson){ console.log(JSON.stringify({ params:P, used, agreeMedian:median(ag), ...res })); process.exit(0); }
  console.log(`${M.video?.name || file}: ${N} frames, ${nc} with candidates · lower is better except "found"\n`);
  console.log('                           found   jitter med  jitter p95  bone CV   L/R flips  jumps  heel>toe bad');
  for(const [k, s] of Object.entries(res)) console.log(`${k.padEnd(26)} ${pct(s.found)}   ${num(s.jitter)}     ${num(s.jitter95)}    ${num(s.boneCV)}   ${String(s.flips).padStart(6)}   ${String(s.jumps).padStart(5)}   ${pct(s.feetBad)}`);
  console.log(`\nfusion used both ${used.both} · MediaPipe only ${used.mp} · skier model only ${used.pm} frames · median disagreement ${num(median(ag))} torso`);
  console.log('jitter = frame-to-frame acceleration of the joints / torso length; bone CV = how much limb lengths vary (a real body does not change);');
  console.log('L/R flips = frames where the body\'s left/right side swaps; jumps = hip centre moving > ½ torso in one frame');
}
