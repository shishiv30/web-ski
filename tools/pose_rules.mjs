#!/usr/bin/env node
/* Rule report + prior learning from hand-annotated keyframes.

   node tools/pose_rules.mjs <video>.json                      report: orientation counts, how often each rule holds in your
                                                                annotations, how often the raw detector breaks it, fixed vs broken
   node tools/pose_rules.mjs <video>.json --out prior.json      also write the learned prior (import it in the page: Pose rules → Load prior)
   node tools/pose_rules.mjs a.json b.json --write-default      learn from several videos and update web/js/pose_prior.default.js

   The prior holds only numbers (orientation thresholds, typical heel / toe offsets from the ankle in body heights); no image data. */
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { hipOf, bodyPxOf, shapeOf, med } from '../web/js/solver.js';
import { orientOf, orientName } from '../web/js/rules.js';
import { DEFAULT_PRIOR } from '../web/js/pose_prior.default.js';

const args = process.argv.slice(2);
const files = args.filter(a => !a.startsWith('--') && args[args.indexOf(a) - 1] !== '--out');
const outIdx = args.indexOf('--out'), outPath = outIdx >= 0 ? args[outIdx + 1] : null;
if(!files.length){ console.error('usage: node tools/pose_rules.mjs <video>.json [more.json] [--out prior.json] [--write-default]'); process.exit(1); }

const pct = (a, b) => b ? `${(100 * a / b).toFixed(0)}%` : '—';
const keyShape = (e, F) => {
  if(!e.p || Object.keys(e.p).length < 33) return null;
  const U = Array.from({ length: 33 }, (_, j) => [e.p[j][0], e.p[j][1], 1]);
  const r = hipOf(U), s = bodyPxOf(U); return s > 4 ? shapeOf(U, r, s) : null;
};
const samples = [];                                  // { sh (annotation), raw (raw detection shape or null), o }
for(const f of files){
  const M = JSON.parse(readFileSync(f, 'utf8'));
  if(M.format !== 'ski-telemetry') throw new Error(`${f}: not ski-telemetry metadata`);
  for(const e of M.annotations?.pose || []){
    const sh = keyShape(e, M.frames); if(!sh) continue;
    const lm = M.frames[e.i]?.lm; let raw = null;
    if(lm){ const r = hipOf(lm), s = bodyPxOf(lm); if(s > 4) raw = shapeOf(lm, r, s); }
    samples.push({ sh, raw, o: orientOf(sh, DEFAULT_PRIOR) });
  }
}
console.log(`${samples.length} annotated keyframes from ${files.length} file(s)\n`);
const by = {}; for(const s of samples) (by[orientName(s.o)] ||= []).push(s);
console.log('orientation  ', Object.entries(by).map(([k, v]) => `${k} ${v.length}`).join(' · '));

// rule table: holds in annotations · raw breaks it · of raw breaks, annotation fixed · raw ok but annotation breaks
const rules = [
  ['R1 back: heel below toe', 'back', s => [[29, 31], [30, 32]].map(([h, t]) => s[h][1] > s[t][1])],
  ['R2 side: facing side lower (shoulders)', 'side', (s, o) => [(o.facing < 0) === (s[11][1] > s[12][1])]],
  ['R2 side: facing side lower (hips)', 'side', (s, o) => [(o.facing < 0) === (s[23][1] > s[24][1])]],
  ['C1 ankle below knee below hip', 'all', s => [[23, 25, 27], [24, 26, 28]].map(([h, k, a]) => s[h][1] < s[k][1] && s[k][1] < s[a][1])],
  ['C2 skis parallel (toe−heel within 30°)', 'back', s => { const a = Math.atan2(s[31][1] - s[29][1], s[31][0] - s[29][0]), b = Math.atan2(s[32][1] - s[30][1], s[32][0] - s[30][0]);
    let d = Math.abs(a - b); d = Math.min(d, 2 * Math.PI - d); return [d < Math.PI / 6]; }],
];
console.log('\nrule                                       frames   holds(ann)  raw breaks  fixed by you  broken by you');
for(const [name, kind, test] of rules){
  let n = 0, ok = 0, rb = 0, fix = 0, brk = 0;
  for(const s of samples){
    const nm = orientName(s.o);
    if(kind === 'back' && nm !== 'back') continue;
    if(kind === 'side' && !nm.startsWith('side')) continue;
    const A = test(s.sh, s.o), R = s.raw ? test(s.raw, s.o) : null;
    A.forEach((a, k) => { n++; ok += a; if(R){ if(!R[k]){ rb++; fix += a; } else brk += !a; } });
  }
  console.log(`${name.padEnd(42)} ${String(n).padStart(6)}   ${pct(ok, n).padStart(9)}   ${String(rb).padStart(9)}   ${String(fix).padStart(11)}   ${String(brk).padStart(12)}`);
}

// prior: typical heel / toe offsets from the own ankle, back view, feet that satisfy R1
const foot = {};
for(const [a, h, t] of [[27, 29, 31], [28, 30, 32]]) for(const j of [h, t]){
  const v = (by.back || []).filter(s => s.sh[h][1] > s.sh[t][1]).map(s => [s.sh[j][0] - s.sh[a][0], s.sh[j][1] - s.sh[a][1]]);
  foot[j] = v.length >= 5 ? [+med(v.map(p => p[0])).toFixed(4), +med(v.map(p => p[1])).toFixed(4)] : DEFAULT_PRIOR.foot[j];
}
const prior = { orient: DEFAULT_PRIOR.orient, foot, n: (by.back || []).length, from: files.length };
console.log('\nlearned prior', JSON.stringify(prior));
if(outPath){ writeFileSync(outPath, JSON.stringify(prior, null, 1)); console.log('→', outPath); }
if(args.includes('--write-default')){
  const p = fileURLToPath(new URL('../web/js/pose_prior.default.js', import.meta.url));
  writeFileSync(p, `// Learned from ${prior.n} back-view keyframes (numbers only). Regenerate: node tools/pose_rules.mjs <video>.json --write-default\nexport const DEFAULT_PRIOR = ${JSON.stringify(prior)};\n`);
  console.log('→', p);
}
