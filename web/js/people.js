/* Skier profiles, the video/ folder and personal skeleton training.
   Everything here needs the local server (npm start → server/server.mjs). Without it (plain static hosting) this module stays hidden
   and the page keeps its File System Access / download behaviour. */
import { PM } from './personal.js';
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;' })[c]);
const fmtSize = n => n > 1e9 ? (n/1e9).toFixed(2) + ' GB' : (n/1e6).toFixed(1) + ' MB';
const LS_KEY = 'ski-skier';
const FULL = 30;            // a keyframe with ≥ this many joints set by hand counts as a full skeleton

export const SRV = { on:false, pickVideo:null, onVideo:null, height:null };

async function api(method, url, body){
  const r = await fetch(url, { method, headers:body ? { 'Content-Type':'application/json' } : {}, body:body ? JSON.stringify(body) : undefined, cache:'no-store' });
  const j = await r.json().catch(() => ({}));
  if(!r.ok) throw new Error(j.error || `${r.status} ${r.statusText}`);
  return j;
}

export async function initPeople(app){
  const { S, CFG, setStatus } = app;
  let ok = false;
  try{ const r = await fetch('/api/videos', { cache:'no-store' }); ok = r.ok && !!(await r.json()).videos; }catch{}
  if(!ok){   // page served by a plain static server: say why skiers / training are unavailable instead of hiding them silently
    $('#skierBar').hidden = false;
    for(const id of ['#skierSel', '#btnSkierNew', '#btnSkierEdit']) $(id).disabled = true;
    $('#skierBar').title = 'Skier profiles, the video/ folder and training need the web-ski server: stop any other server on this port (e.g. python3 -m http.server) and run npm start';
    $('#skierSel').innerHTML = '<option>needs npm start</option>';
    return;
  }
  SRV.on = true;
  $('#skierBar').hidden = false;
  $('#btnDir').title = 'Not needed with npm start: videos and metadata live in video/';

  let people = [], videos = [];
  const cur = () => people.find(p => p.name === $('#skierSel').value) || null;

  /* ---------------- video/ picker ---------------- */
  async function loadVideos(){ videos = (await api('GET', '/api/videos')).videos; return videos; }
  async function pickVideo(){
    const dlg = $('#dlgVideos'), list = $('#vList');
    list.innerHTML = '<span class="none">Loading…</span>'; dlg.showModal();
    try{ await loadVideos(); }catch(e){ list.innerHTML = `<span class="none">${esc(e.message)}</span>`; return; }
    list.innerHTML = videos.length ? '' : '<span class="none">video/ is empty: upload a video, or copy it (and its .json) into the project\'s video/ folder</span>';
    for(const v of videos){
      const b = document.createElement('button'); b.type = 'button';
      b.innerHTML = `<span>🎬 ${esc(v.name)}</span><em>${fmtSize(v.size)} · ${v.json ? '✓ ' + esc(v.json) : 'no json yet'}</em>`;
      b.onclick = () => { dlg.close(); app.openServerVideo(v.name); };
      list.append(b);
    }
  }
  SRV.pickVideo = pickVideo;

  /* ---------------- video/ metadata picker (Import metadata) ---------------- */
  const fmtTime = t => new Date(t).toLocaleString([], { month:'short', day:'numeric', hour:'2-digit', minute:'2-digit' });
  async function pickMeta(){
    const dlg = $('#dlgMeta'), list = $('#mList'), open = S.srvVideo || null;
    list.innerHTML = '<span class="none">Loading…</span>'; dlg.showModal();
    let files;
    try{ files = (await api('GET', '/api/videos/meta')).files; }catch(e){ list.innerHTML = `<span class="none">${esc(e.message)}</span>`; return; }
    // the open video's files first; with no video open, a file whose video is in video/ opens that video with it
    files.sort((a, b) => (b.video === open && !!open) - (a.video === open && !!open));
    $('#mHint').textContent = open ? `Open video: ${open}. Files for it are listed first.` : S.vw ? 'The open video is a local file: pick the json that belongs to it.' : 'No video open: picking a file opens its video too.';
    list.innerHTML = files.length ? '' : '<span class="none">No .json in video/ yet: export metadata, or import a local file</span>';
    for(const f of files){
      const b = document.createElement('button'); b.type = 'button';
      const mine = open && f.video === open, usable = S.vw || f.video;
      b.className = (mine ? 'cur' : '') + (f.backup ? ' bak' : '');
      b.disabled = !usable;
      b.title = f.backup ? 'The previous version, kept when the json was last saved' : !usable ? 'Open its video first (no matching video in video/)' : '';
      b.innerHTML = `<span>${f.backup ? '🗄' : '📄'} ${esc(f.name)}${mine ? '<b>this video</b>' : ''}</span>` +
        `<em>${fmtSize(f.size)} · ${fmtTime(f.mtime)} · ${f.video ? '🎬 ' + esc(f.video) : 'no video'}</em>`;
      b.onclick = async () => {
        dlg.close();
        if(!S.vw || (f.video && f.video !== open)){
          // a json for another video opens that video (importing it into this one would overwrite this video's json on the next export)
          if(S.vw && !confirm(`${f.name} belongs to ${f.video}. Open ${f.video} with it?`)) return;
          app.openServerVideo(f.video, f.name); return;          // its json is imported once the video has loaded
        }
        try{
          const r = await fetch(`/video/${encodeURIComponent(f.name)}`, { cache:'no-store' });
          if(!r.ok) throw new Error(`${r.status} ${r.statusText}`);
          await app.importMeta(new File([await r.blob()], f.name, { type:'application/json' }));
        }catch(e){ alert(`Could not read video/${f.name}: ${e.message}`); }
      };
      list.append(b);
    }
  }
  SRV.pickMeta = pickMeta;
  $('#mLocal').onclick = () => { $('#dlgMeta').close(); $('#fileMeta').click(); };
  $('#vLocal').onclick = () => { $('#dlgVideos').close(); $('#file').click(); };
  $('#vUpload').onclick = () => $('#vUploadFile').click();
  $('#vUploadFile').onchange = async e => {
    const f = e.target.files[0]; e.target.value = ''; if(!f) return;
    const put = overwrite => new Promise((ok, bad) => {
      const x = new XMLHttpRequest();
      x.open('PUT', `/api/videos/upload/${encodeURIComponent(f.name)}${overwrite ? '?overwrite=1' : ''}`);
      x.upload.onprogress = ev => { if(ev.lengthComputable){ $('#vBar').style.width = (100*ev.loaded/ev.total).toFixed(1) + '%'; $('#vProgT').textContent = `${fmtSize(ev.loaded)} / ${fmtSize(ev.total)}`; } };
      x.onload = () => ok({ status:x.status, body:(() => { try{ return JSON.parse(x.responseText); }catch{ return {}; } })() });
      x.onerror = () => bad(new Error('upload failed'));
      x.send(f);
    });
    $('#vProg').hidden = false; $('#vBar').style.width = '0';
    try{
      let r = await put(false);
      if(r.status === 409){
        if(!confirm(`video/${f.name} already exists. Replace it?`)) return;
        r = await put(true);
      }
      if(r.status !== 200) throw new Error(r.body.error || `upload failed (${r.status})`);
      $('#dlgVideos').close(); app.openServerVideo(f.name);
    }catch(err){ alert(err.message); }
    finally{ $('#vProg').hidden = true; }
  };

  /* ---------------- skiers ---------------- */
  async function loadPeople(select){
    try{ people = (await api('GET', '/api/people')).people; }catch(e){ setStatus('warn', `Could not read skiers: ${e.message}`); people = []; }
    const sel = $('#skierSel'), want = select ?? sel.value ?? '';
    sel.innerHTML = '<option value="">— none —</option>' + people.map(p => `<option>${esc(p.name)}</option>`).join('');
    sel.value = people.some(p => p.name === want) ? want : '';
    refresh();
  }
  function refresh(){
    const p = cur();
    $('#btnSkierEdit').disabled = !p;
    $('#btnTrain').hidden = !p;
    $('#btnTrain').textContent = p?.training?.hasModel ? '🏋 Train ✓' : '🏋 Train';
    try{ localStorage.setItem(LS_KEY, p?.name || ''); }catch{}
  }
  // the selected skier's model drives Analyze all (MediaPipe + model, fused); no skier / no model → MediaPipe only
  async function loadModel(p){
    if(!p?.training?.hasOnnx){ PM.unload(); app.refreshFuseUI?.(); return; }
    const ok = await PM.use(p);
    if(cur()?.name !== p.name) return;
    setStatus(ok ? 'ok' : 'warn', ok ? `Skier: ${p.name} · Analyze all now fuses MediaPipe with ${p.name}'s model (${PM.ep})` : `Skier: ${p.name} · could not load the model, Analyze all uses MediaPipe only`);
    app.refreshFuseUI?.();
  }
  function applySkier(){
    const p = cur(); refresh(); loadModel(p); if(!p) return;
    if(p.heightCm > 0){ CFG.height = p.heightCm/100; if(S.N) app.onCfg(); }
    linkVideo();
    setStatus('ok', `Skier: ${p.name}${p.heightCm ? ` · ${p.heightCm} cm` : ''}${p.training?.hasModel ? ' · personal model trained' : ''}`);
  }
  // remember which videos belong to this skier
  async function linkVideo(){
    const p = cur(); if(!p || !S.srvVideo || p.videos?.includes(S.srvVideo)) return;
    try{ Object.assign(p, await api('PUT', `/api/people/${encodeURIComponent(p.name)}`, { videos:[...(p.videos || []), S.srvVideo] })); }catch{}
  }
  // the skier's height (body size → distance, metres per pixel) comes from the profile; no skier → the json's value or 1.75 m
  SRV.height = () => { const h = cur()?.heightCm; return h > 0 ? h/100 : null; };
  SRV.onVideo = () => { linkVideo(); if(SRV.height() && S.N) app.onCfg(); };
  $('#skierSel').onchange = applySkier;

  let editing = null;
  function openSkier(p){
    editing = p; const f = $('#skierForm');
    f.reset(); $('#skierMsg').textContent = '';
    $('#skierTitle').textContent = p ? `Edit skier · ${p.name}` : 'New skier';
    f.elements.namedItem('name').readOnly = !!p; $('#skierDel').hidden = !p;
    if(p) for(const el of f.elements) if(el.name && p[el.name] != null) el.value = p[el.name];
    $('#dlgSkier').showModal();
  }
  $('#btnSkierNew').onclick = () => openSkier(null);
  $('#btnSkierEdit').onclick = () => cur() && openSkier(cur());
  $('#skierForm').addEventListener('submit', async e => {
    if(e.submitter?.value !== 'save') return;
    e.preventDefault();
    const f = e.target, body = Object.fromEntries(new FormData(f));
    body.name = (body.name || '').trim();
    try{
      const p = editing ? await api('PUT', `/api/people/${encodeURIComponent(editing.name)}`, body) : await api('POST', '/api/people', body);
      $('#dlgSkier').close();
      await loadPeople(p.name); applySkier();
      setStatus('ok', `✓ Skier ${editing ? 'updated' : 'created'}: record/${p.name}/profile.json`);
    }catch(err){ $('#skierMsg').textContent = err.message; }
  });
  $('#skierDel').onclick = async () => {
    if(!editing || !confirm(`Remove skier "${editing.name}"? The folder record/${editing.name}/ (profile and training data) is moved to record/.trash/.`)) return;
    try{ const r = await api('DELETE', `/api/people/${encodeURIComponent(editing.name)}`); $('#dlgSkier').close(); await loadPeople(''); setStatus('ok', `Skier removed → ${r.movedTo}`); }
    catch(err){ $('#skierMsg').textContent = err.message; }
  };

  /* ---------------- training ---------------- */
  let kf = [];            // [{ i, t, n }]
  const curJson = () => S.srvVideo ? `${S.name}.json` : null;
  const isCurrent = () => S.srvVideo && $('#trVideo').value === S.srvVideo && $('#trJson').value === curJson();
  function fillSelect(sel, items, want){ sel.innerHTML = items.map(v => `<option>${esc(v)}</option>`).join(''); if(items.includes(want)) sel.value = want; }

  async function loadKeyframes(){
    const list = $('#trList'); list.innerHTML = '<span class="kv">Loading keyframes…</span>';
    $('#trSaveL').hidden = !isCurrent();
    let pose, fps;
    try{
      if(isCurrent() && S.ann){ pose = S.ann.pose || []; fps = S.fps; }
      else{
        const r = await fetch(`/video/${encodeURIComponent($('#trJson').value)}`, { cache:'no-store' });
        if(!r.ok) throw new Error(`video/${$('#trJson').value} not found`);
        const m = await r.json(); pose = m.annotations?.pose || []; fps = m.video?.fps || 30;
      }
    }catch(e){ list.innerHTML = `<span class="kv">${esc(e.message)}</span>`; kf = []; count(); return; }
    kf = pose.filter(e => e.p && Object.keys(e.p).length).map(e => ({ i:e.i, t:e.i/fps, n:Object.keys(e.p).length })).sort((a,b) => a.i-b.i);
    list.innerHTML = kf.length ? kf.map(k => `<label class="${k.n < FULL ? 'part' : ''}" title="${k.n} joints set by hand · click the frame number to jump there"><input type="checkbox" value="${k.i}" ${k.n >= 12 ? 'checked' : ''}><span data-go="${k.i}">F${k.i}</span><i>${k.t.toFixed(1)}s · ${k.n}</i></label>`).join('')
      : '<span class="kv">This metadata has no skeleton keyframes. Correct the skeleton with 🦴 Edit skeleton first: those frames are the training labels.</span>';
    count();
  }
  const boxes = () => [...$('#trList').querySelectorAll('input[type=checkbox]')];
  function count(){ const n = boxes().filter(b => b.checked).length; $('#trCount').textContent = `${n} / ${kf.length} selected`; $('#trStart').disabled = !n; }
  $('#trList').addEventListener('change', count);
  $('#trList').addEventListener('click', e => { const g = e.target.closest('[data-go]'); if(g && isCurrent()){ e.preventDefault(); app.goFrame(+g.dataset.go); } });
  $('#trAll').onclick = () => { boxes().forEach(b => b.checked = true); count(); };
  $('#trNone').onclick = () => { boxes().forEach(b => b.checked = false); count(); };
  $('#trFull').onclick = () => { boxes().forEach((b, k) => b.checked = kf[k].n >= FULL); count(); };
  $('#trEvery').onchange = () => { const n = Math.max(1, +$('#trEvery').value || 1); let k = 0; boxes().forEach(b => { if(b.checked) b.checked = (k++ % n) === 0; }); count(); };
  $('#trVideo').onchange = () => { const st = $('#trVideo').value.replace(/\.[^.]+$/, ''); const j = videos.find(v => v.name === $('#trVideo').value)?.json; if(j) $('#trJson').value = j; else if(st) $('#trJson').value = st + '.json'; loadKeyframes(); };
  $('#trJson').onchange = loadKeyframes;

  function renderReport(p){
    const el = $('#trReport'), rp = p?.training?.report;
    $('#trPose').hidden = !p?.training?.hasModel;
    if(!rp){ el.innerHTML = p?.training?.samples ? `<span class="kv">${p.training.samples} training crops in record/${esc(p.name)}/training/ · no finished model yet</span>` : ''; return; }
    const a = rp.metrics?.person, b = rp.metrics?.mediapipe;
    const row = (label, k, pct, lowerBetter) => {
      const x = a?.[k], y = b?.[k]; if(x == null) return '';
      const f = v => v == null ? '--' : pct ? (100*v).toFixed(1) + ' %' : v.toFixed(3);
      const cls = y == null ? '' : (lowerBetter ? x < y : x > y) ? 'better' : 'worse';
      return `<tr><td>${label}</td><td class="${cls}">${f(x)}</td><td>${f(y)}</td></tr>`;
    };
    el.innerHTML = `<b>Last run</b> · ${esc(rp.createdAt?.slice(0, 16).replace('T', ' '))} · ${rp.samples?.train ?? '?'} train / ${rp.samples?.val ?? '?'} val crops · ${esc(rp.model)} · ${rp.epochs} epochs
      <table><tr><th>held-out keyframes</th><th>personal model</th><th>MediaPipe</th></tr>
      ${row('error / torso (all joints)', 'err', false, true)}${row('error / torso (feet 27–32)', 'feetErr', false, true)}
      ${row('PCK@0.1 torso', 'pck10', true, false)}${row('PCK@0.05 torso', 'pck05', true, false)}${row('found a skeleton', 'found', true, false)}</table>`;
  }

  async function openTrain(){
    const p = cur(); if(!p) return;
    $('#trWho').textContent = p.name;
    $('#trLog').hidden = true; $('#trLog').textContent = ''; $('#trStop').hidden = true;
    try{ await loadVideos(); }catch{}
    fillSelect($('#trVideo'), videos.map(v => v.name), S.srvVideo);
    const jsons = [...new Set(videos.flatMap(v => v.json ? [v.json] : []).concat(curJson() ? [curJson()] : []))];
    fillSelect($('#trJson'), jsons, curJson() || videos.find(v => v.name === $('#trVideo').value)?.json);
    renderReport(p);
    $('#dlgTrain').showModal();
    await loadKeyframes();
    if(p.training?.job) follow(p.training.job, p.name);
  }
  $('#btnTrain').onclick = openTrain;

  let es = null, jobId = null;
  function follow(id, who, onEnd){
    es?.close(); jobId = id;
    const log = $('#trLog'); log.hidden = false; $('#trStop').hidden = false; $('#trStart').disabled = true; $('#trPose').disabled = true;
    es = new EventSource(`/api/jobs/${id}/events`);
    es.addEventListener('line', ev => { const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 4; log.textContent += JSON.parse(ev.data) + '\n'; if(atEnd) log.scrollTop = log.scrollHeight; });
    es.addEventListener('end', async ev => {
      es.close(); es = null; jobId = null;
      const r = JSON.parse(ev.data);
      log.textContent += r.state === 'done' ? '✓ finished\n' : `✗ ${r.state} (exit ${r.code})\n`; log.scrollTop = log.scrollHeight;
      $('#trStop').hidden = true; $('#trStart').disabled = false; $('#trPose').disabled = false;
      await loadPeople(who);
      renderReport(people.find(p => p.name === who));
      if(r.state === 'done' && cur()?.name === who){ PM.unload(); loadModel(cur()); }      // pick up the newly trained model
      setStatus(r.state === 'done' ? 'ok' : 'warn', r.state === 'done' ? `✓ ${who}: job finished` : `${who}: job ${r.state}, see the log`);
      onEnd?.(r);
    });
  }
  $('#trStop').onclick = () => jobId && fetch(`/api/jobs/${jobId}/stop`, { method:'POST' });
  $('#trStart').onclick = async () => {
    const p = cur(); if(!p) return;
    const frames = boxes().filter(b => b.checked).map(b => +b.value);
    if(!frames.length) return;
    try{
      if(isCurrent() && $('#trSave').checked && S.N){ const ok = await app.saveMeta(); if(ok !== true) throw new Error('could not save the page annotations to video/ first'); }
      const r = await api('POST', `/api/people/${encodeURIComponent(p.name)}/train`, {
        video:$('#trVideo').value, json:$('#trJson').value, frames, epochs:+$('#trEpochs').value || 80, imgsz:+$('#trImg').value, model:$('#trModel').value });
      $('#trLog').textContent = '';
      follow(r.job, p.name);
    }catch(err){ alert(err.message); }
  };
  $('#trPose').onclick = async () => {
    const p = cur(), v = $('#trVideo').value; if(!p || !v) return;
    if(!confirm(`Run pipeline/pose.py on video/${v} with ${p.name}'s model? On a long 5.3K video this takes a while; the result is written as video/${v.replace(/\.[^.]+$/, '')}.pose.json (your json is not overwritten).`)) return;
    try{
      const r = await api('POST', `/api/people/${encodeURIComponent(p.name)}/pose`, { video:v });
      $('#trLog').textContent = '';
      follow(r.job, p.name, async res => {
        const out = `${v.replace(/\.[^.]+$/, '')}.pose.json`;
        if(res.state !== 'done' || S.srvVideo !== v || !confirm(`Import video/${out} into the page now? (Export afterwards to keep it in video/${S.name}.json)`)) return;
        const f = await fetch(`/video/${encodeURIComponent(out)}`, { cache:'no-store' });
        if(f.ok) await app.importMeta(new File([await f.blob()], out, { type:'application/json' }));
      });
    }catch(err){ alert(err.message); }
  };

  let saved = ''; try{ saved = localStorage.getItem(LS_KEY) || ''; }catch{}
  await loadPeople(saved);
  if(cur()) applySkier();
}
