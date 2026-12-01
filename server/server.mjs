// web-ski local server (Node built-ins only).
//   npm start                → http://localhost:8080
// Serves the analyzer page (web/), streams videos from video/ (HTTP Range), saves metadata into video/,
// keeps skier profiles in record/<name>/ and runs the Python training / pose scripts, streaming their output (SSE).
// Binds to the loopback addresses only (127.0.0.1 and ::1): nothing on your network can reach it.
import http from 'node:http';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { randomUUID } from 'node:crypto';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const WEB = path.join(ROOT, 'web'), VIDEO = path.join(ROOT, 'video'), RECORD = path.join(ROOT, 'record');
const PORT = +(process.env.PORT || 8080);
const MEDIA = /\.(mp4|mov|m4v|webm|mkv)$/i;
const MIME = { '.html':'text/html; charset=utf-8', '.js':'text/javascript; charset=utf-8', '.mjs':'text/javascript; charset=utf-8', '.css':'text/css; charset=utf-8',
  '.json':'application/json; charset=utf-8', '.svg':'image/svg+xml', '.png':'image/png', '.jpg':'image/jpeg', '.jpeg':'image/jpeg', '.ico':'image/x-icon',
  '.mp4':'video/mp4', '.m4v':'video/mp4', '.mov':'video/quicktime', '.webm':'video/webm', '.mkv':'video/x-matroska', '.csv':'text/csv; charset=utf-8' };
const PROFILE_FIELDS = ['gender', 'age', 'heightCm', 'weightKg', 'discipline', 'boardLengthCm', 'level', 'notes'];

for(const d of [VIDEO, RECORD]) fs.mkdirSync(d, { recursive:true });

/* ---- names & paths: everything must stay inside its root ---- */
const PERSON_RE = /^[\p{L}\p{N}][\p{L}\p{N} _-]{0,63}$/u;
const FILE_RE = /^[\p{L}\p{N}][\p{L}\p{N} _.()-]{0,200}$/u;
const okPerson = n => typeof n === 'string' && PERSON_RE.test(n) && n.trim() === n;
const okFile = n => typeof n === 'string' && FILE_RE.test(n) && !n.includes('..');
function inside(root, ...parts){
  const p = path.resolve(root, ...parts);
  if(p !== root && !p.startsWith(root + path.sep)) throw new HttpError(403, 'path outside its folder');
  return p;
}
class HttpError extends Error { constructor(code, msg){ super(msg); this.code = code; } }
const exists = p => fsp.access(p).then(() => true, () => false);

/* ---- responses ---- */
function sendJson(res, code, obj){ const b = Buffer.from(JSON.stringify(obj)); res.writeHead(code, { 'Content-Type':MIME['.json'], 'Content-Length':b.length, 'Cache-Control':'no-store' }); res.end(b); }
async function readBody(req, limit = 200e6){
  const chunks = []; let n = 0;
  for await (const c of req){ n += c.length; if(n > limit) throw new HttpError(413, 'body too large'); chunks.push(c); }
  return Buffer.concat(chunks);
}
async function readJson(req){ try{ return JSON.parse((await readBody(req, 5e6)).toString('utf8') || '{}'); }catch(e){ if(e instanceof HttpError) throw e; throw new HttpError(400, 'invalid JSON body'); } }
// write via a .part file, then rename (a crash never leaves a half-written file)
async function streamToFile(req, dst){
  const part = dst + '.part';
  await new Promise((ok, bad) => { const w = fs.createWriteStream(part); req.pipe(w); w.on('finish', ok); w.on('error', bad); req.on('error', bad); req.on('aborted', () => bad(new HttpError(400, 'upload aborted'))); })
    .catch(async e => { await fsp.rm(part, { force:true }); throw e; });
  await fsp.rename(part, dst);
}

async function sendFile(req, res, file){
  let st; try{ st = await fsp.stat(file); }catch{ throw new HttpError(404, 'not found'); }
  if(st.isDirectory()) return sendFile(req, res, path.join(file, 'index.html'));
  const type = MIME[path.extname(file).toLowerCase()] || 'application/octet-stream';
  const range = req.headers.range && /^bytes=(\d*)-(\d*)$/.exec(req.headers.range);
  const head = { 'Content-Type':type, 'Accept-Ranges':'bytes', 'Cache-Control':'no-cache', 'Last-Modified':st.mtime.toUTCString() };
  if(range){
    let a = range[1] === '' ? null : +range[1], b = range[2] === '' ? null : +range[2];
    if(a == null){ a = Math.max(0, st.size - (b ?? 0)); b = st.size - 1; } else b = Math.min(b ?? st.size - 1, st.size - 1);
    if(a > b || a >= st.size){ res.writeHead(416, { 'Content-Range':`bytes */${st.size}` }); return res.end(); }
    res.writeHead(206, { ...head, 'Content-Range':`bytes ${a}-${b}/${st.size}`, 'Content-Length':b - a + 1 });
    if(req.method === 'HEAD') return res.end();
    return fs.createReadStream(file, { start:a, end:b }).pipe(res);
  }
  res.writeHead(200, { ...head, 'Content-Length':st.size });
  if(req.method === 'HEAD') return res.end();
  fs.createReadStream(file).pipe(res);
}

/* ---- videos ---- */
async function listVideos(){
  const names = await fsp.readdir(VIDEO).catch(() => []);
  const out = [];
  for(const n of names.sort()){
    if(!MEDIA.test(n) || n.startsWith('.')) continue;
    const st = await fsp.stat(path.join(VIDEO, n)), stem = n.replace(/\.[^.]+$/, '');
    out.push({ name:n, stem, size:st.size, mtime:st.mtimeMs, json:names.includes(stem + '.json') ? stem + '.json' : null });
  }
  return out;
}

// metadata json files in video/ (and the .bak each save keeps), with the video each belongs to (same stem, or stem + suffix)
async function listMeta(){
  const names = (await fsp.readdir(VIDEO).catch(() => [])).filter(n => !n.startsWith('.'));
  const stems = names.filter(n => MEDIA.test(n)).map(n => [n, n.replace(/\.[^.]+$/, '')]);
  const out = [];
  for(const n of names){
    if(!/\.json(\.bak)?$/i.test(n)) continue;
    const st = await fsp.stat(path.join(VIDEO, n)), base = n.replace(/\.bak$/i, '').replace(/\.json$/i, '');
    const v = stems.find(([, s]) => base === s) || stems.find(([, s]) => base.startsWith(s + '.'));
    out.push({ name:n, size:st.size, mtime:st.mtimeMs, video:v ? v[0] : null, backup:/\.bak$/i.test(n) });
  }
  return out.sort((a, b) => a.backup - b.backup || b.mtime - a.mtime);
}

/* ---- people ---- */
const personDir = n => { if(!okPerson(n)) throw new HttpError(400, 'invalid name: letters, digits, space, - and _ only (max 64)'); return inside(RECORD, n); };
async function readProfile(n){
  const d = personDir(n);
  try{ return JSON.parse(await fsp.readFile(path.join(d, 'profile.json'), 'utf8')); }catch{ throw new HttpError(404, `no skier "${n}"`); }
}
function cleanProfile(src, base = {}){
  const p = { ...base };
  for(const k of PROFILE_FIELDS) if(k in src) p[k] = src[k];
  for(const k of ['age', 'heightCm', 'weightKg', 'boardLengthCm']) if(k in p) p[k] = p[k] === '' || p[k] == null ? null : +p[k];
  for(const k of ['age', 'heightCm', 'weightKg', 'boardLengthCm']) if(p[k] != null && !isFinite(p[k])) throw new HttpError(400, `${k} must be a number`);
  if(Array.isArray(src.videos)) p.videos = [...new Set(src.videos.filter(okFile))];
  p.videos ||= [];
  return p;
}
async function trainingInfo(n){
  const t = path.join(personDir(n), 'training');
  const rd = async f => { try{ return JSON.parse(await fsp.readFile(path.join(t, f), 'utf8')); }catch{ return null; } };
  const meta = await rd('metadata.json');
  const report = await rd('report.json');
  return { hasModel:await exists(path.join(t, 'model.pt')), hasOnnx:await exists(path.join(t, 'model.onnx')), report,
    fusion:report?.fusion ?? null, imgsz:meta?.imgsz ?? null, pad:meta?.pad ?? null,
    samples:meta?.samples?.length ?? 0, runs:meta?.runs ?? [], job:[...JOBS.values()].find(j => j.person === n && j.state === 'running')?.id ?? null };
}

/* ---- jobs: one python process per skier, output kept for SSE replay ---- */
const JOBS = new Map();
function startJob(person, kind, args){
  if([...JOBS.values()].some(j => j.person === person && j.state === 'running')) throw new HttpError(409, `a job is already running for "${person}"`);
  const id = randomUUID().slice(0, 8);
  const job = { id, person, kind, args, state:'running', code:null, lines:[], subs:new Set(), started:Date.now() };
  JOBS.set(id, job);
  const p = spawn('uv', ['run', ...args], { cwd:ROOT, env:{ ...process.env, PYTHONUNBUFFERED:'1', GLOG_minloglevel:'2', TF_CPP_MIN_LOG_LEVEL:'3' } });
  job.proc = p;
  const emit = (ev, data) => { for(const s of job.subs) s.write(`event: ${ev}\ndata: ${JSON.stringify(data)}\n\n`); };
  const onData = buf => { let rest = (job.part || '') + buf.toString('utf8'); const ls = rest.split(/\r?\n|\r/); job.part = ls.pop();
    for(let l of ls){ l = l.replace(/\x1b\[[0-9;]*[A-Za-z]/g, ''); if(!l.trim() || /^(WARNING|INFO): \[|^W0000 /.test(l)) continue; job.lines.push(l); if(job.lines.length > 4000) job.lines.splice(0, 1000); emit('line', l); } };
  p.stdout.on('data', onData); p.stderr.on('data', onData);
  p.on('error', e => { job.lines.push(`✗ could not start uv: ${e.message}`); emit('line', job.lines.at(-1)); });
  p.on('close', code => { if(job.part){ job.lines.push(job.part); emit('line', job.part); job.part = ''; }
    job.state = code === 0 ? 'done' : 'failed'; job.code = code; emit('end', { state:job.state, code });
    for(const s of job.subs) s.end(); job.subs.clear(); });
  console.log(`[job ${id}] ${kind} ${person}: uv run ${args.join(' ')}`);
  return job;
}

/* ---- router ---- */
async function handle(req, res){
  const u = new URL(req.url, 'http://x');
  const parts = u.pathname.split('/').filter(Boolean).map(decodeURIComponent);
  const M = req.method;

  if(parts[0] === 'video'){
    if(parts.length !== 2 || !okFile(parts[1])) throw new HttpError(404, 'not found');
    if(M !== 'GET' && M !== 'HEAD') throw new HttpError(405, 'method not allowed');
    return sendFile(req, res, inside(VIDEO, parts[1]));
  }
  if(parts[0] === 'api'){
    const [, a, b, c] = parts;
    if(a === 'videos'){
      if(!b && M === 'GET') return sendJson(res, 200, { videos:await listVideos() });
      if(b === 'meta' && !c && M === 'GET') return sendJson(res, 200, { files:await listMeta() });
      // upload a video into video/
      if(b === 'upload' && c && M === 'PUT'){
        if(!okFile(c) || !MEDIA.test(c)) throw new HttpError(400, 'invalid video file name');
        const dst = inside(VIDEO, c);
        if(await exists(dst) && u.searchParams.get('overwrite') !== '1') throw new HttpError(409, `${c} already exists in video/`);
        await streamToFile(req, dst); return sendJson(res, 200, { ok:true, name:c });
      }
      // save metadata json / csv next to its video (previous version kept as .bak). The name must be <video stem>.json|csv of a
      // video in video/, and a metadata json must say it is for that video, so one video's results can never overwrite another's
      if(b && !c && M === 'PUT' && /\.(json|csv)$/i.test(b)){
        if(!okFile(b)) throw new HttpError(400, 'invalid file name');
        const stem = b.replace(/\.(json|csv)$/i, ''), vids = (await listVideos()).filter(v => v.stem === stem);
        if(!vids.length) throw new HttpError(400, `no video named ${stem}.* in video/: ${b} must sit next to its video`);
        const dst = inside(VIDEO, b);
        if(/\.json$/i.test(b)){
          const body = (await readBody(req, 512e6)).toString('utf8'); let meta;
          try{ meta = JSON.parse(body); }catch{ throw new HttpError(400, 'not valid JSON'); }
          if(meta?.format === 'ski-telemetry'){
            const v = meta.video || {};
            if(v.file ? !vids.some(x => x.name === v.file) : v.name !== stem)
              throw new HttpError(409, `refused: this metadata is for ${v.file || v.name || 'another video'}, not ${vids[0].name}`);
            const old = await fsp.readFile(dst, 'utf8').then(JSON.parse).catch(() => null);
            if(old?.video?.frames && v.frames && Math.abs(old.video.frames - v.frames) > 2)
              throw new HttpError(409, `refused: ${b} holds ${old.video.frames} frames, this metadata ${v.frames} (a different video)`);
          }
          if(await exists(dst)) await fsp.copyFile(dst, dst + '.bak');
          const part = dst + '.part'; await fsp.writeFile(part, body); await fsp.rename(part, dst);
          return sendJson(res, 200, { ok:true, name:b });
        }
        if(await exists(dst)) await fsp.copyFile(dst, dst + '.bak');
        await streamToFile(req, dst); return sendJson(res, 200, { ok:true, name:b });
      }
      throw new HttpError(404, 'not found');
    }
    if(a === 'people'){
      if(!b){
        if(M === 'GET'){
          const names = (await fsp.readdir(RECORD, { withFileTypes:true }).catch(() => [])).filter(d => d.isDirectory() && okPerson(d.name)).map(d => d.name);
          const people = [];
          for(const n of names.sort()){ try{ people.push({ ...await readProfile(n), training:await trainingInfo(n) }); }catch{} }
          return sendJson(res, 200, { people });
        }
        if(M === 'POST'){
          const body = await readJson(req), name = typeof body.name === 'string' ? body.name.trim() : '';
          const d = personDir(name);
          if(await exists(d)) throw new HttpError(409, `skier "${name}" already exists`);
          const now = new Date().toISOString();
          const prof = { name, ...cleanProfile(body), createdAt:now, updatedAt:now };
          await fsp.mkdir(path.join(d, 'training'), { recursive:true });
          await fsp.writeFile(path.join(d, 'profile.json'), JSON.stringify(prof, null, 2));
          return sendJson(res, 201, prof);
        }
      }
      if(b && !c){
        if(M === 'GET') return sendJson(res, 200, { ...await readProfile(b), training:await trainingInfo(b) });
        if(M === 'PUT'){
          const old = await readProfile(b), body = await readJson(req);
          const prof = { ...cleanProfile(body, old), name:old.name, createdAt:old.createdAt, updatedAt:new Date().toISOString() };
          await fsp.writeFile(path.join(personDir(b), 'profile.json'), JSON.stringify(prof, null, 2));
          return sendJson(res, 200, prof);
        }
        if(M === 'DELETE'){   // never hard-deletes: moves the folder to record/.trash/
          await readProfile(b);
          const tr = path.join(RECORD, '.trash'); await fsp.mkdir(tr, { recursive:true });
          const dst = path.join(tr, `${b}-${new Date().toISOString().replace(/[:.]/g, '-')}`);
          await fsp.rename(personDir(b), dst);
          return sendJson(res, 200, { ok:true, movedTo:path.relative(ROOT, dst) });
        }
      }
      // the skier's model for the page (onnxruntime-web)
      if(b && c === 'model.onnx' && (M === 'GET' || M === 'HEAD')) return sendFile(req, res, path.join(personDir(b), 'training', 'model.onnx'));
      if(b && c === 'train' && M === 'POST'){
        await readProfile(b);
        const o = await readJson(req);
        if(!okFile(o.video) || !okFile(o.json)) throw new HttpError(400, 'video and json must be file names inside video/');
        for(const f of [o.video, o.json]) if(!await exists(inside(VIDEO, f))) throw new HttpError(404, `video/${f} not found`);
        const frames = (o.frames || []).map(Number).filter(i => Number.isInteger(i) && i >= 0);
        if(!frames.length) throw new HttpError(400, 'select at least one keyframe');
        const tdir = path.join(personDir(b), 'training'); await fsp.mkdir(tdir, { recursive:true });
        const ff = path.join(tdir, 'frames.txt'); await fsp.writeFile(ff, frames.join('\n'));
        const model = /^yolo11[nsm]-pose(\.pt)?$/.test(o.model || '') ? o.model.replace(/(\.pt)?$/, '.pt') : 'yolo11n-pose.pt';
        const args = ['pipeline/train_person.py', '--person', b, '--video', `video/${o.video}`, '--json', `video/${o.json}`, '--frames-file', path.relative(ROOT, ff),
          '--epochs', String(Math.max(1, Math.min(1000, +o.epochs || 80))), '--imgsz', String([192, 256, 320, 384, 448, 512].includes(+o.imgsz) ? +o.imgsz : 256), '--model', model];
        return sendJson(res, 202, { job:startJob(b, 'train', args).id });
      }
      if(b && c === 'pose' && M === 'POST'){
        await readProfile(b);
        const o = await readJson(req);
        if(!okFile(o.video) || !await exists(inside(VIDEO, o.video))) throw new HttpError(404, 'video not found in video/');
        const args = ['pipeline/pose.py', `video/${o.video}`];
        if(Number.isInteger(o.from) && Number.isInteger(o.to)) args.push(String(o.from), String(o.to));
        args.push('--person', b);
        return sendJson(res, 202, { job:startJob(b, 'pose', args).id });
      }
      throw new HttpError(404, 'not found');
    }
    if(a === 'jobs' && b){
      const job = JOBS.get(b); if(!job) throw new HttpError(404, 'no such job');
      if(c === 'events' && M === 'GET'){
        res.writeHead(200, { 'Content-Type':'text/event-stream; charset=utf-8', 'Cache-Control':'no-store', Connection:'keep-alive' });
        for(const l of job.lines) res.write(`event: line\ndata: ${JSON.stringify(l)}\n\n`);
        if(job.state !== 'running'){ res.write(`event: end\ndata: ${JSON.stringify({ state:job.state, code:job.code })}\n\n`); return res.end(); }
        job.subs.add(res); req.on('close', () => job.subs.delete(res)); return;
      }
      if(c === 'stop' && M === 'POST'){ if(job.state === 'running') job.proc.kill('SIGINT'); return sendJson(res, 200, { ok:true }); }
      if(!c && M === 'GET') return sendJson(res, 200, { id:job.id, person:job.person, kind:job.kind, state:job.state, code:job.code, lines:job.lines.slice(-200) });
    }
    throw new HttpError(404, 'not found');
  }
  if(M !== 'GET' && M !== 'HEAD') throw new HttpError(405, 'method not allowed');
  return sendFile(req, res, inside(WEB, '.' + path.posix.normalize('/' + parts.join('/'))));
}

const onRequest = (req, res) => {
  handle(req, res).catch(e => {
    const code = e instanceof HttpError ? e.code : 500;
    if(code === 500) console.error(e);
    if(!res.headersSent) sendJson(res, code, { error:e.message }); else res.end();
  });
};
// "localhost" resolves to ::1 first in Chrome / macOS: listen on both loopback addresses, otherwise another server holding
// [::1]:PORT (e.g. an old `python3 -m http.server`) silently answers the page instead of this one
const hosts = process.env.HOST ? [process.env.HOST] : ['127.0.0.1', '::1'];
let up = 0;
for(const h of hosts){
  const srv = http.createServer(onRequest);
  srv.on('error', e => {
    if(e.code === 'EADDRNOTAVAIL' || e.code === 'EAFNOSUPPORT'){ if(++up === hosts.length) ready(); return; }   // no IPv6 loopback on this machine
    console.error(e.code === 'EADDRINUSE'
      ? `✗ port ${PORT} on ${h} is already in use by another program (an old "npm start" / python http.server?).\n  Stop it first (lsof -nP -i :${PORT}), or run: PORT=8081 npm start`
      : `✗ cannot listen on ${h}:${PORT}: ${e.message}`);
    process.exit(1);
  });
  srv.listen(PORT, h, () => { if(++up === hosts.length) ready(); });
}
function ready(){ console.log(`web-ski → http://localhost:${PORT}   (videos: video/, skiers: record/)`); }
