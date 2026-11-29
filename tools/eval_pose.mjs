#!/usr/bin/env node
/* Held-out evaluation of the pose solver (web/js/solver.js) against your hand-annotated keyframes.

   node tools/eval_pose.mjs <video>.json [--folds 5] [--block] [--prior prior.json]

   For each fold, 1/k of the keyframes are hidden, the skeleton is re-solved from the raw detections + the remaining keyframes,
   and the solved joints at the hidden keyframes are compared with what you annotated (error in % of body height).
   Every rule configuration sees exactly the same folds, so the table shows whether a rule makes the solver closer to you.
   --block hides contiguous runs of keyframes instead of every k-th one (harder: tests long stretches without help).
   --sparse n keeps only every n-th keyframe and tests on all the others (like a new video with few annotations). */
import { readFileSync } from 'node:fs';
import { poseInputs, solvePoses, bodyPxOf } from '../web/js/solver.js';
import { DEFAULT_RULES } from '../web/js/rules.js';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const file = args.find((a, i) => !a.startsWith('--') && !['--folds', '--prior', '--sparse'].includes(args[i - 1]));
if(!file){ console.error('usage: node tools/eval_pose.mjs <video>.json [--folds 5] [--block] [--prior prior.json]'); process.exit(1); }
const sparse = +opt('--sparse', 0), K = sparse || +opt('--folds', 5), block = args.includes('--block');
const prior = opt('--prior') ? JSON.parse(readFileSync(opt('--prior'), 'utf8')) : undefined;
const M = JSON.parse(readFileSync(file, 'utf8')), fps = M.video.fps;
const keys = (M.annotations.pose || []).filter(e => e.p && Object.keys(e.p).length >= 33 && M.frames[e.i]).sort((a, b) => a.i - b.i);
const GROUPS = { torso: [0, 11, 12, 23, 24], arms: [13, 14, 15, 16], legs: [25, 26, 27, 28], feet: [29, 30, 31, 32] };
const R = DEFAULT_RULES, off = { on: false };
const CONFIGS = [
  ['no rules (current)', null],
  ['R1 feet', { feet: R.feet, side: off, legs: off, post: false }],
  ['R1 feet + final check', { feet: R.feet, side: off, legs: off, post: true }],
  ['R3 legs', { feet: off, side: off, legs: R.legs, post: false }],
  ['R2 side swap', { feet: off, side: { ...R.side, on: true }, legs: off, post: false }],
  ['R1 + R3 + final check', { feet: R.feet, side: off, legs: R.legs, post: true }],
  ['R1 + R2 + R3 + final', { feet: R.feet, side: { ...R.side, on: true }, legs: R.legs, post: true }],
];
const foldOf = (k, n) => block ? Math.floor(k * K / n) : k % K;
const hiddenIn = (k, n, f) => sparse ? k % K !== 0 : foldOf(k, n) === f;
const NF = sparse ? 1 : K;
console.log(`${keys.length} keyframes · ${sparse ? `keeping every ${K}th` : `${K} folds`}${block ? ' (contiguous blocks)' : ''} · error = mean distance to your annotation, % of body height\n`);
console.log('config                      all    torso   arms   legs   feet   heel<toe kept   time');
const base = M.frames.map(f => ({ i: f.i, t: f.t, src: f.src, box: f.box, lm: f.lm }));
const { raw, wB } = poseInputs(base, fps);
const res = {};
for(const [name, rules] of CONFIGS){
  const t0 = Date.now(), E = Object.fromEntries(Object.keys(GROUPS).map(g => [g, []])); let feetOk = 0, feetN = 0;
  for(let f = 0; f < NF; f++){
    const hidden = keys.filter((_, k) => hiddenIn(k, keys.length, f)), hid = new Set(hidden.map(e => e.i));
    const F = base.map(x => ({ ...x }));
    solvePoses(F, fps, raw, wB, { ...M.annotations, pose: keys.filter(e => !hid.has(e.i)) }, { rules, prior });
    for(const e of hidden){
      const L = F[e.i].L; if(!L) continue;
      const U = Array.from({ length: 33 }, (_, j) => e.p[j]), s = bodyPxOf(U);
      for(const [g, js] of Object.entries(GROUPS)) for(const j of js) E[g].push(Math.hypot(L[j][0] - U[j][0], L[j][1] - U[j][1]) / s * 100);
      if(U[12][0] > U[11][0]) for(const [h, t] of [[29, 31], [30, 32]]) if(U[h][1] > U[t][1]){ feetN++; feetOk += L[h][1] > L[t][1]; }
    }
  }
  const m = v => v.reduce((a, b) => a + b, 0) / v.length, all = m(Object.values(E).flat());
  res[name] = all;
  console.log(`${name.padEnd(26)} ${all.toFixed(2).padStart(5)}  ${Object.values(E).map(v => m(v).toFixed(2).padStart(5)).join('  ')}   ${(100 * feetOk / feetN).toFixed(0).padStart(8)}%      ${((Date.now() - t0) / 1000).toFixed(1)}s`);
}
const b = res['no rules (current)'];
console.log('\nvs no rules:', Object.entries(res).slice(1).map(([k, v]) => `${k} ${v < b ? '−' : '+'}${Math.abs(100 * (v - b) / b).toFixed(1)}%`).join(' · '));
