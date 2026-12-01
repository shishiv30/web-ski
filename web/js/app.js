import { comOf, hampel, poseInputs, FOOT, KC, SJ, SWAP, TPL, bodyPxOf, boxAt, clamp, dist2, fillGaps, fillNull, gsmooth, hipOf, kern, lerpNull, mean, med, medf, poseTemplate, poseW, shErr, shapeOf, solvePoses, swapLR, win } from './solver.js';
import { DEFAULT_RULES } from './rules.js';
import { initPeople, SRV } from './people.js';
import { PM } from './personal.js';
import { fuseFrame, fuseAll, predict, FUSE_DEFAULTS } from './fuse.js';
const $ = s => document.querySelector(s);
const video = $('#video'), overlay = $('#overlay'), octx = overlay.getContext('2d'), stage = $('#stage');
const TV = '0.10.14';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task';
const C = { speed:'#22d3ee', slope:'#a3e635', wind:'#c084fc', lean:'#fb923c', g:'#f472b6', det:'#22d3ee', interp:'#fbbf24', none:'#ef4444' };
const BONES = [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28],[27,29],[29,31],[27,31],[28,30],[30,32],[28,32],[0,11],[0,12]];
const CORE = [11,12,23,24,25,26,27,28];
const DEG = 180/Math.PI;
const QNAME = { det:'Detected', interp:'Interp', hold:'Hold', none:'None', pend:'Pending' };
/* ============ i18n: dashboard / overlay key fields ============
   Keys are the English labels; each row lists the other languages in LANG_COLS order. Missing → English. */
const LANGS = [['en','English'],['zh','中文'],['es','Español'],['fr','Français'],['ja','日本語'],['ko','한국어'],['ru','Русский'],['it','Italiano'],['ar','العربية'],['hi','हिन्दी']];
const LANG_COLS = ['zh','es','fr','ja','ko','ru','it','ar','hi'];
const I18N = {
  'TELEMETRY':    ['遥测','TELEMETRÍA','TÉLÉMÉTRIE','テレメトリー','텔레메트리','ТЕЛЕМЕТРИЯ','TELEMETRIA','القياس عن بُعد','टेलीमेट्री'],
  'PEAK':         ['峰值','MÁX','MAX','最高','최고','МАКС','MAX','الذروة','अधिकतम'],
  'AVG':          ['平均','PROM','MOY','平均','평균','СРЕД','MEDIA','المتوسط','औसत'],
  'NOW':          ['现在','AHORA','MAINT.','現在','현재','СЕЙЧАС','ORA','الآن','अभी'],
  'TERRAIN':      ['地形','TERRENO','TERRAIN','地形','지형','РЕЛЬЕФ','TERRENO','التضاريس','भूभाग'],
  'POSTURE':      ['姿态','POSTURA','POSTURE','姿勢','자세','ПОЗА','POSTURA','الوضعية','मुद्रा'],
  'Current':      ['当前','Actual','Actuel','現在','현재','Сейчас','Attuale','الحالي','वर्तमान'],
  'Run average':  ['全程平均','Media del descenso','Moyenne de la descente','全体平均','전체 평균','Среднее за спуск','Media discesa','متوسط النزول','पूरी दौड़ का औसत'],
  'Speed':        ['速度','Velocidad','Vitesse','速度','속도','Скорость','Velocità','السرعة','गति'],
  'Slope':        ['坡度','Pendiente','Pente','斜度','경사','Уклон','Pendenza','الميل','ढलान'],
  'Wind':         ['风速','Viento','Vent','風速','풍속','Ветер','Vento','الرياح','हवा'],
  'Camera speed': ['机位速度','Velocidad cámara','Vitesse caméra','カメラ速度','카메라 속도','Скорость камеры','Velocità camera','سرعة الكاميرا','कैमरा गति'],
  'Gap':          ['间距','Separación','Écart','距離差','간격','Дистанция до цели','Distacco','المسافة الفاصلة','अंतर'],
  'Distance':     ['距离','Distancia','Distance','距離','거리','Дистанция','Distanza','المسافة','दूरी'],
  'Source':       ['来源','Fuente','Source','ソース','출처','Источник','Fonte','المصدر','स्रोत'],
  'Turn':         ['弯型','Giro','Virage','ターン','회전','Поворот','Curva','الانعطاف','मोड़'],
  'Snow hardness':['雪面硬度','Dureza nieve','Dureté neige','雪の硬さ','설면 경도','Жёсткость снега','Durezza neve','صلابة الثلج','बर्फ़ की कठोरता'],
  'Complexity':   ['复杂度','Complejidad','Complexité','複雑さ','복잡도','Сложность','Complessità','التعقيد','जटिलता'],
  'Crouch':       ['下蹲','Flexión','Flexion','しゃがみ','웅크림','Присед','Accosciata','الانحناء','क्राउच'],
  'Fore-aft':     ['前后偏移','Adelante-atrás','Avant-arrière','前後バランス','전후 균형','Вперёд-назад','Avanti-indietro','أمام-خلف','आगे-पीछे'],
  'Lean':         ['内倾','Inclinación','Inclinaison','傾き','기울기','Наклон','Inclinazione','الميلان','झुकाव'],
  'Stability':    ['稳定性','Estabilidad','Stabilité','安定性','안정성','Стабильность','Stabilità','الثبات','स्थिरता'],
  'CoM':          ['重心高','CdM','CdG','重心','무게중심','ЦМ','CdM','مركز الكتلة','गुरुत्व केंद्र'],
  'R':            ['右','Der','D','右','오른쪽','П','D','يمين','दायाँ'],
  'L':            ['左','Izq','G','左','왼쪽','Л','S','يسار','बायाँ'],
  'Stable':       ['稳','Estable','Stable','安定','안정','Стабильно','Stabile','ثابت','स्थिर'],
  'Fair':         ['一般','Regular','Moyen','普通','보통','Средне','Discreto','متوسط','सामान्य'],
  'Wobbly':       ['晃动','Inestable','Instable','不安定','흔들림','Шатко','Instabile','مهتز','अस्थिर'],
  'Straight':     ['直滑','Recto','Schuss','直滑降','직활강','Прямо','Dritto','مستقيم','सीधा'],
  'Short turn':   ['小回转','Giro corto','Virage court','小回り','숏턴','Короткий поворот','Curva corta','انعطاف قصير','छोटा मोड़'],
  'Medium turn':  ['中回转','Giro medio','Virage moyen','中回り','미들턴','Средний поворот','Curva media','انعطاف متوسط','मध्यम मोड़'],
  'Long turn':    ['大回转','Giro largo','Virage long','大回り','롱턴','Длинный поворот','Curva lunga','انعطاف طويل','लंबा मोड़'],
  'Soft/powder':  ['软雪/粉雪','Blanda/polvo','Molle/poudreuse','軟雪/パウダー','연설/파우더','Мягкий/пухляк','Morbida/farina','ناعم/بودرة','नरम/पाउडर'],
  'Groomed':      ['压雪','Pisada','Damée','圧雪','정설','Ратрак','Battuta','ممهّد','समतल'],
  'Hardpack':     ['硬雪','Dura','Dure','硬い雪','하드팩','Жёсткий','Dura','صلب','कठोर'],
  'Ice/chatter':  ['冰面/搓板','Hielo/irregular','Glace/tôle','アイスバーン','빙판','Лёд/вибрация','Ghiaccio','جليد','बर्फ़ीली/ऊबड़'],
  'Simple':       ['简单','Simple','Simple','簡単','단순','Простой','Semplice','بسيط','सरल'],
  'Moderate':     ['一般','Moderado','Modéré','普通','보통','Средний','Moderato','معتدل','मध्यम'],
  'Complex':      ['复杂','Complejo','Complexe','複雑','복잡','Сложный','Complesso','معقّد','जटिल'],
  'Very complex': ['非常复杂','Muy complejo','Très complexe','非常に複雑','매우 복잡','Очень сложный','Molto complesso','معقّد جدًا','बहुत जटिल'],
  'Detected':     ['识别','Detectado','Détecté','検出','감지','Распознан','Rilevato','مكتشف','पहचाना'],
  'Interp':       ['补间','Interp.','Interp.','補間','보간','Интерп.','Interp.','استيفاء','अनुमानित'],
  'Hold':         ['外推','Mantenido','Maintenu','保持','유지','Удержание','Mantenuto','تثبيت','स्थिर'],
  'None':         ['无','Ninguno','Aucun','なし','없음','Нет','Nessuno','لا شيء','कोई नहीं'],
  'Pending':      ['未分析','Pendiente','En attente','未解析','대기','Ожидание','In attesa','قيد الانتظار','लंबित'],
  'SPD':          ['速度','VEL','VIT','速度','속도','СКР','VEL','سرعة','गति'],
  'SLP':          ['坡度','PEND','PENTE','斜度','경사','УКЛ','PEND','ميل','ढलान'],
  'LEAN':         ['倾角','INCL','INCL','傾き','기울기','НАКЛ','INCL','ميلان','झुकाव'],
  'My box': ['我的框选','Mi caja','Ma boîte','手動枠','내 박스','Моя рамка','Mio riquadro','مربعي','मेरा बॉक्स'],
  'Interpolated': ['补间估算','Interpolado','Interpolé','補間推定','보간 추정','Интерполяция','Interpolato','مستوفى','अनुमानित'],
  'No data this frame': ['本帧无数据','Sin datos en este fotograma','Pas de données sur cette image','このフレームはデータなし','이 프레임은 데이터 없음','Нет данных в кадре','Nessun dato in questo fotogramma','لا بيانات في هذا الإطار','इस फ़्रेम में डेटा नहीं'],
  'No skier position on this frame · box it first': ['本帧没有人物位置 · 可先框选标注','Sin posición del esquiador · márcalo primero','Pas de position du skieur · encadrez-le d’abord','人物の位置なし · 先に枠で囲んでください','스키어 위치 없음 · 먼저 박스로 지정하세요','Нет положения лыжника · сначала выделите рамкой','Nessuna posizione dello sciatore · selezionalo prima','لا يوجد موضع للمتزلج · حدّده أولًا','स्कीयर की स्थिति नहीं · पहले बॉक्स बनाएँ'],
  'Back':         ['后坐','Atrás','Arrière','後傾','뒤','Назад','Indietro','خلف','पीछे'],
  'Forward':      ['前倾','Adelante','Avant','前傾','앞','Вперёд','Avanti','أمام','आगे'],
  'Balanced':     ['平衡','Equilibrado','Équilibré','バランス良好','균형','Баланс','Bilanciato','متوازن','संतुलित'],
  'Too far forward': ['偏前','Demasiado adelante','Trop en avant','前寄り','앞쏠림','Слишком вперёд','Troppo avanti','متقدّم جدًا','बहुत आगे'],
  'Too far back': ['偏后','Demasiado atrás','Trop en arrière','後ろ寄り','뒤쏠림','Слишком назад','Troppo indietro','متأخّر جدًا','बहुत पीछे'],
  'frames':       ['帧','fotogramas','images','フレーム','프레임','кадров','fotogrammi','إطار','फ़्रेम'],
  'Frame':        ['帧','Fotograma','Image','フレーム','프레임','Кадр','Fotogramma','الإطار','फ़्रेम'],
  'Time':         ['时间','Tiempo','Temps','時間','시간','Время','Tempo','الوقت','समय'],
  'Fore-aft lean':['前后倾','Incl. adelante-atrás','Incl. avant-arrière','前後傾','전후 기울기','Наклон вперёд-назад','Incl. avanti-indietro','ميل أمامي-خلفي','आगे-पीछे झुकाव'],
  'Hardness':     ['硬度','Dureza','Dureté','硬さ','경도','Жёсткость','Durezza','الصلابة','कठोरता'],
  'Skier height': ['人物高','Altura esquiador','Hauteur skieur','人物の高さ','스키어 높이','Рост в кадре','Altezza sciatore','ارتفاع المتزلج','स्कीयर की ऊँचाई'],
};
const pickLang = () => {
  try{ const s = localStorage.getItem('ski-lang'); if(s && LANGS.some(([k]) => k === s)) return s; }catch{}
  const n = (navigator.language || 'en').slice(0,2).toLowerCase(); return LANGS.some(([k]) => k === n) ? n : 'en';
};
let LANG = pickLang();
function tr(k){ if(k == null || LANG === 'en') return k; const r = I18N[k]; return r?.[LANG_COLS.indexOf(LANG)] ?? k; }
function applyLang(){
  document.querySelectorAll('[data-i18n]').forEach(el => el.textContent = tr(el.dataset.i18n) + (el.dataset.u || ''));
  document.documentElement.lang = LANG;
}


const CFG = { height:1.75, ambient:2, minFrac:5, step:1 };
const S = { lm:null, frames:[], fps:30, N:0, analyzing:false, abort:false, lock:null, pick:null, drag:null,
  manualSlope:null, slopePts:[], name:'video', stats:{}, cur:0, vw:0, vh:0, tlCache:null };

/* ============ Model ============ */
function setStatus(cls, txt){ const el = $('#status'); el.className = 'status ' + cls; el.textContent = txt; }
(async () => {
  try{
    const vision = await import(`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TV}/vision_bundle.mjs`);
    const fs = await vision.FilesetResolver.forVisionTasks(`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TV}/wasm`);
    const o = d => ({ baseOptions:{ modelAssetPath:MODEL, delegate:d }, runningMode:'IMAGE', numPoses:1,
      minPoseDetectionConfidence:0.3, minPosePresenceConfidence:0.3, minTrackingConfidence:0.3 });
    try{ S.lm = await vision.PoseLandmarker.createFromOptions(fs, o('GPU')); }
    catch{ S.lm = await vision.PoseLandmarker.createFromOptions(fs, o('CPU')); }
    setStatus('ok', 'Pose model ready');
  }catch(e){
    console.warn(e);
    setStatus('warn', 'Pose model failed to load: needs internet (if opening the file directly fails, serve it over local http)');
  }
  refreshButtons();
})();

/* ============ Video ============ */
/* ---- Same-name json next to the video (ski.MP4 ↔ ski.json): File System Access API (Chrome / Edge) ----
   A web page cannot read or write arbitrary folders: after granting the video folder once, opening the video reads the same-name json and exports overwrite it next to the video;
   the grant is kept in IndexedDB, so videos in the same folder (or its subfolders) need no new pick next time */
const FSA = 'showOpenFilePicker' in window;
const idb = (mode, fn) => new Promise((res, rej) => {
  const r = indexedDB.open('ski-analyzer', 1); r.onupgradeneeded = () => r.result.createObjectStore('kv');
  r.onsuccess = () => { const tx = r.result.transaction('kv', mode), st = tx.objectStore('kv'), q = fn(st); tx.oncomplete = () => res(q?.result); tx.onerror = () => rej(tx.error); };
  r.onerror = () => rej(r.error);
});
const getDirs = async () => { try{ return (await idb('readonly', st => st.get('dirs'))) || []; }catch{ return []; } };
async function addDir(d){ const ds = await getDirs(); for(const x of ds) if(await x.isSameEntry(d)) return; ds.push(d); try{ await idb('readwrite', st => st.put(ds, 'dirs')); }catch{} }
async function dirPerm(d, ask){
  const o = { mode:'readwrite' };
  if(await d.queryPermission(o) === 'granted') return true;
  if(!ask) return false;
  try{ return await d.requestPermission(o) === 'granted'; }catch{ return false; }
}
// Find a granted folder that contains this video → return the folder the video is directly in
async function findVideoDir(vh, ask){
  if(!vh) return null;
  for(const d of await getDirs()){
    try{
      if(!await dirPerm(d, ask)) continue;
      const path = await d.resolve(vh); if(!path) continue;
      let cur = d; for(const p of path.slice(0, -1)) cur = await cur.getDirectoryHandle(p);
      return cur;
    }catch{}
  }
  return null;
}
const jsonName = () => `${S.name}.json`;
function showDirBtn(){ $('#btnDir').hidden = !(FSA && S.vHandle && !S.vDir); }
// After opening a video: find its folder → auto-import the same-name json if present
async function autoLoadJson(ask){
  const id = S.loadId, dir = await findVideoDir(S.vHandle, ask);
  if(id !== S.loadId) return;                                   // another video was opened meanwhile
  S.vDir = dir; showDirBtn();
  if(!S.vDir){ if(S.vHandle) setStatus('warn', `${S.statusBase || ''} · click "📁 Grant video folder" to auto read/write ${jsonName()}`); return; }
  let fh = null; try{ fh = await S.vDir.getFileHandle(jsonName()); }catch{}
  if(id !== S.loadId) return;
  if(!fh){ setStatus('ok', `${S.statusBase || ''} · no ${jsonName()} next to the video yet; exports will be saved there`); return; }
  await importMeta(await fh.getFile(), { auto:true });
}
$('#btnDir').onclick = async () => {
  if(!S.vHandle) return;
  // Try the remembered folders first (just click "Allow"), otherwise ask you to pick the folder
  let dir = await findVideoDir(S.vHandle, true);
  if(!dir){
    let d; try{ d = await showDirectoryPicker({ id:'ski-video', mode:'readwrite', startIn:S.vHandle }); }catch{ return; }
    await addDir(d); dir = await findVideoDir(S.vHandle, true);
    if(!dir){ alert(`The selected folder does not contain the current video ${S.vHandle.name}; pick the video's folder (or a parent folder)`); return; }
  }
  await autoLoadJson(false);
};

/* Switching videos: nothing of the previous video may survive (its frames would be exported under the new video's name).
   The json is always <video name>.json; it is (re)loaded automatically once the new video's metadata is in. */
function resetForVideo(file){
  if(S.analyzing) S.abort = true;
  S.file = file; S.name = file.replace(/\.[^.]+$/, ''); S.loadId = (S.loadId || 0) + 1;
  S.vw = S.vh = 0; S.N = 0; S.frames = []; S.ann = { slope:[], boxes:[] }; S.lock = null; S.ego = null; S.tele = null; S.cur = 0;
  S.vHandle = null; S.vDir = null; S.srvVideo = null; S.srvMeta = null;
  Object.assign(CFG, { trail:'', runLenM:null, dropM:null, startF:0, endF:null });   // per-video: restored from its json / auto-save
}
function openFile(f, handle){ if(!f) return; resetForVideo(f.name); S.vHandle = handle || null; showDirBtn(); video.src = URL.createObjectURL(f); video.load(); }
// a video in the project's video/ folder, streamed by the local server (npm start); its json is read from / saved to video/ too
// meta: a json in video/ to import instead of <stem>.json (Import metadata picked a file for a video that is not open)
function openServerVideo(name, meta){ resetForVideo(name); S.srvVideo = name; S.srvMeta = meta || null; showDirBtn(); video.src = `/video/${encodeURIComponent(name)}`; video.load(); }
async function autoLoadServerJson(){
  const name = S.srvMeta || jsonName(), picked = !!S.srvMeta, id = S.loadId; S.srvMeta = null;
  let r; try{ r = await fetch(`/video/${encodeURIComponent(name)}`, { cache:'no-store' }); }catch{ r = null; }
  if(id !== S.loadId) return;                                   // another video was opened meanwhile
  if(!r?.ok){ setStatus(picked ? 'warn' : 'ok', picked ? `Could not read video/${name}` : `${S.statusBase || ''} · no video/${name} yet; exports will be saved there`); return; }
  await importMeta(new File([await r.blob()], name, { type:'application/json' }), { auto:!picked });
}
$('#btnOpen').onclick = async () => {
  if(SRV.on){ SRV.pickVideo(); return; }
  if(!FSA){ $('#file').click(); return; }
  let h; try{ [h] = await showOpenFilePicker({ id:'ski-video', types:[{ description:'Video', accept:{ 'video/*':['.mp4','.mov','.m4v','.webm'] } }] }); }catch{ return; }
  openFile(await h.getFile(), h);
};
$('#file').onchange = e => openFile(e.target.files[0]);
const sw = $('#stagewrap');
['dragenter','dragover'].forEach(ev => sw.addEventListener(ev, e => { e.preventDefault(); sw.classList.add('drag'); }));
['dragleave','drop'].forEach(ev => sw.addEventListener(ev, e => { e.preventDefault(); sw.classList.remove('drag'); }));
sw.addEventListener('drop', async e => {
  const f = e.dataTransfer.files[0]; if(!f) return;
  const hp = e.dataTransfer.items?.[0]?.getAsFileSystemHandle?.();   // must be taken synchronously inside the event
  if(/json$/i.test(f.name)) { importMeta(f); return; }
  let h = null; try{ h = hp ? await hp : null; }catch{}
  openFile(f, h?.kind === 'file' ? h : null);
});

video.addEventListener('loadedmetadata', async () => {
  S.vw = video.videoWidth; S.vh = video.videoHeight;
  stage.style.setProperty('--ar', S.vw / S.vh);
  $('#drop').classList.add('hide');
  S.lock = null; S.manualSlope = null; S.slopePts = [];
  S.ego = null; S.tele = null; CFG.endF = null; S.ann = loadAnn() || { slope:[], boxes:[] }; fillCfgUI();
  setStatus('', 'Detecting frame rate…');
  const fps = await detectFps();
  S.fps = fps; $('#fps').value = +fps.toFixed(3);
  initFrames();
  if(!annFits(S.ann, S.N)){ S.ann = { slope:[], boxes:[] }; try{ localStorage.removeItem(annKey()); }catch{} }   // auto-save from another (longer) video
  postProcess(); resize(); refreshFuseUI();
  S.statusBase = `${S.vw}×${S.vh} · ${fps.toFixed(2)} fps · ${S.N} frames` + (S.lm ? '' : ' · pose model not ready');
  setStatus(S.lm ? 'ok' : 'warn', S.statusBase);
  await seekFrame(0); renderAt(0); refreshButtons();
  if(S.srvVideo) await autoLoadServerJson(); else if(FSA) await autoLoadJson(true);
  SRV.onVideo?.();
});
video.addEventListener('error', () => setStatus('warn', 'Cannot decode video: convert to H.264 MP4 or open it in Safari'));

function initFrames(){
  S.N = Math.max(1, Math.floor(video.duration * S.fps + 1e-6));
  const old = S.frames;
  S.frames = Array.from({ length:S.N }, (_, i) => old[i] && old[i].src !== 'pend' && old.length === S.N ? old[i] : { i, t:i/S.fps, src:'pend' });
}

function detectFps(){
  if(!('requestVideoFrameCallback' in video)) return Promise.resolve(30);
  return new Promise(res => {
    const ts = []; let done = false;
    const fin = () => {
      if(done) return; done = true; video.pause();
      let best = Infinity;
      for(let k=1;k<ts.length;k++){ const df = ts[k][1] - ts[k-1][1], dt = ts[k][0] - ts[k-1][0]; if(df > 0 && dt > 0) best = Math.min(best, dt/df); }
      let fps = isFinite(best) ? 1/best : 30;
      const std = [23.976,24,25,29.97,30,48,50,59.94,60,90,100,119.88,120,240];
      const near = std.reduce((a,b) => Math.abs(b-fps) < Math.abs(a-fps) ? b : a);
      if(Math.abs(near - fps)/fps < 0.06) fps = near;
      res(fps);
    };
    const cb = (now, m) => { ts.push([m.mediaTime, m.presentedFrames]); if(ts.length < 14) video.requestVideoFrameCallback(cb); else fin(); };
    video.requestVideoFrameCallback(cb);
    video.play().catch(fin);
    setTimeout(fin, 2500);
  });
}

function seekFrame(i){
  const target = Math.min((i + 0.5) / S.fps, Math.max(0, video.duration - 0.001));
  return new Promise(res => {
    // resolves true when the video really sits on frame i (a source that cannot seek would otherwise analyze the same picture over and over)
    let done = false; const fin = () => { if(!done){ done = true; res(Math.abs(video.currentTime - target) < 1.5/S.fps); } };
    video.addEventListener('seeked', () => {
      if('requestVideoFrameCallback' in video){ video.requestVideoFrameCallback(fin); setTimeout(fin, 160); } else fin();
    }, { once:true });
    video.currentTime = target;
    setTimeout(fin, 4000);
  });
}

/* ============ Playback ============ */
const idxAt = t => Math.max(0, Math.min(S.N - 1, Math.floor(t * S.fps + 1e-4)));
const btnPlay = $('#btnPlay');
btnPlay.onclick = () => video.paused ? video.play() : video.pause();
video.addEventListener('play', () => { if(S.analyzing) return; btnPlay.textContent = '⏸ Pause'; loop(); });
video.addEventListener('pause', () => btnPlay.textContent = '▶ Play');
video.addEventListener('ended', () => btnPlay.textContent = '▶ Play');
function loop(){
  if(video.paused || video.ended || S.analyzing) return;
  if('requestVideoFrameCallback' in video) video.requestVideoFrameCallback((n, m) => { renderAt(idxAt(m.mediaTime)); loop(); });
  else requestAnimationFrame(() => { renderAt(idxAt(video.currentTime)); loop(); });
}
video.addEventListener('seeked', () => { if(!S.analyzing) renderAt(idxAt(video.currentTime)); });
const stepTo = async i => { video.pause(); i = Math.max(0, Math.min(S.N-1, i)); await seekFrame(i); renderAt(i); };
$('#btnPrev').onclick = () => stepTo(S.cur - 1);
$('#btnNext').onclick = () => stepTo(S.cur + 1);
$('#rate').onchange = e => video.playbackRate = +e.target.value;
document.addEventListener('keydown', e => {
  const tg = e.target; if(document.querySelector('dialog[open]')) return; if((tg.tagName === 'INPUT' && tg.type !== 'range') || tg.tagName === 'SELECT' || tg.tagName === 'TEXTAREA' || !S.N || S.analyzing) return;
  if(S.edit?.on && editKey(e)) return;
  if(e.code === 'Space'){ e.preventDefault(); btnPlay.click(); }
  if(e.code === 'ArrowRight'){ e.preventDefault(); stepTo(S.cur + (e.shiftKey ? 10 : 1)); }
  if(e.code === 'ArrowLeft'){ e.preventDefault(); stepTo(S.cur - (e.shiftKey ? 10 : 1)); }
  if(e.code === 'Escape' && S.pick) endPick();
  if(e.code === 'BracketLeft'){ e.preventDefault(); $('#gapPrev').click(); }
  if(e.code === 'BracketRight'){ e.preventDefault(); $('#gapNext').click(); }
  if(e.code === 'Backslash'){ e.preventDefault(); $('#gapTodo').click(); }
});

/* ============ Settings ============ */
const onCfg = () => {
  CFG.height = SRV.height?.() || CFG.height || 1.75; CFG.ambient = +$('#ambient').value || 0;   // height: the selected skier's profile
  CFG.minFrac = +$('#minFrac').value || 0; CFG.step = +$('#step').value || 1;
  postProcess(); renderAt(S.cur);
};
['#ambient','#minFrac','#step'].forEach(s => $(s).addEventListener('change', onCfg));
$('#fps').addEventListener('change', () => {
  const v = +$('#fps').value; if(!(v > 0) || !video.duration) return;
  if(S.frames.some(f => f.src !== 'pend') && !confirm('Changing the frame rate clears the generated metadata. Continue?')){ $('#fps').value = S.fps; return; }
  S.fps = v; S.frames = []; initFrames(); postProcess(); renderAt(idxAt(video.currentTime));
});

/* ============ Target selection / slope calibration ============ */
function startPick(kind){
  if(S.edit?.on) toggleEdit(false);
  if(S.pick === kind){ endPick(); return; }
  video.pause(); S.pick = kind; S.drag = null; if(kind === 'slope') S.slopePts = [];
  stage.classList.add('pick');
  $('#hint').textContent = kind === 'box' ? 'Drag a box around the skier to track (Esc cancels)' : 'Click two points along the slope';
  $('#hint').classList.add('show');
  $('#btnLock').classList.toggle('on', kind === 'box'); $('#btnSlope').classList.toggle('on', kind === 'slope');
}
function endPick(){
  S.pick = null; S.drag = null; S.pickAnn = false; $('#bKBox')?.classList.remove('on'); stage.classList.remove('pick'); $('#hint').classList.remove('show');
  $('#btnLock').classList.toggle('on', !!S.lock); $('#btnSlope').classList.toggle('on', S.manualSlope != null);
  renderAt(S.cur);
}
$('#btnLock').onclick = () => startPick('box');
$('#btnSlope').onclick = () => {
  if(S.manualSlope != null && S.pick !== 'slope'){ S.manualSlope = null; S.slopePts = []; $('#btnSlope').textContent = '📐 Calibrate slope'; postProcess(); endPick(); return; }
  startPick('slope');
};
const toVid = e => { const r = overlay.getBoundingClientRect(); return { x:(e.clientX - r.left)/r.width*S.vw, y:(e.clientY - r.top)/r.height*S.vh }; };
overlay.addEventListener('pointerdown', e => {
  if(S.edit?.on){ editDown(e); return; }
  if(S.pick === 'box'){ const p = toVid(e); S.drag = { x0:p.x, y0:p.y, x1:p.x, y1:p.y }; overlay.setPointerCapture(e.pointerId); }
  else if(S.pick === 'slope'){
    S.slopePts.push(toVid(e));
    if(S.slopePts.length === 2){
      const [a,b] = S.slopePts;
      S.manualSlope = Math.atan2(Math.abs(b.y-a.y), Math.abs(b.x-a.x)) * DEG;
      $('#btnSlope').textContent = `✕ Slope ${S.manualSlope.toFixed(1)}°`;
      postProcess(); endPick();
    } else renderAt(S.cur);
  }
});
overlay.addEventListener('pointermove', e => { if(S.edit?.on){ editMove(e); return; } if(S.pick === 'box' && S.drag){ const p = toVid(e); S.drag.x1 = p.x; S.drag.y1 = p.y; renderAt(S.cur); } });
overlay.addEventListener('pointerup', () => {
  if(S.edit?.on){ editUp(); return; }
  if(S.pick !== 'box' || !S.drag) return;
  const d = S.drag, x = Math.min(d.x0,d.x1), y = Math.min(d.y0,d.y1), w = Math.abs(d.x1-d.x0), h = Math.abs(d.y1-d.y0);
  if(S.pickAnn){
    S.drag = null;
    if(w > 8 && h > 8){
      const at = S.cur;
      const nb = { i:at, box:[x, y, w, h].map(Math.round) }; nb.fx = fitBoxFrom(video, nb.box);
      S.ann.boxes = S.ann.boxes.filter(b => b.i !== at); S.ann.boxes.push(nb);
      annChanged();
      const g = gapRuns().find(t => at >= t.a - S.fps && at <= t.b + S.fps);
      let nx = at + Math.round(S.fps*CFG.annStep);
      if(g && nx > g.b){ const n2 = gapRuns().find(t => t.a > g.b && !t.done); nx = n2 ? n2.a + Math.round(S.fps*0.3) : null; }
      setStatus('ok', `✓ Saved box at F${at} (${S.ann.boxes.length} total)` + (nx != null ? ` → advanced to F${nx}, keep boxing; press → to skip if the skier is out of frame, Esc to finish` : ' · all gaps annotated, Esc to finish'));
      if(nx != null) goFrame(Math.min(S.N-1, nx)); else renderAt(at);
    } else renderAt(S.cur);
    return;      // stay in continuous annotation mode
  }
  if(w > 8 && h > 8){
    S.lock = { x, y, w, h, frame:S.cur };
    $('#btnLock').textContent = `🎯 Locked @F${S.cur}`;
    setStatus('ok', `Target locked at frame ${S.cur} → click "Analyze all" or "Re-analyze from here"`);
  }
  endPick();
});

/* ============ Detection ============ */
const crop = document.createElement('canvas'); crop.width = crop.height = 384;
const cctx = crop.getContext('2d');
function detectRegion(sx, sy, s){
  cctx.fillStyle = '#000'; cctx.fillRect(0,0,384,384);
  // keep only the part inside the frame, scaled into the crop canvas
  const x0 = Math.max(0, sx), y0 = Math.max(0, sy), x1 = Math.min(S.vw, sx+s), y1 = Math.min(S.vh, sy+s);
  if(x1 <= x0 || y1 <= y0) return null;
  const k = 384 / s;
  cctx.drawImage(video, x0, y0, x1-x0, y1-y0, (x0-sx)*k, (y0-sy)*k, (x1-x0)*k, (y1-y0)*k);
  const r = S.lm.detect(crop);
  if(!r.landmarks || !r.landmarks[0]) return null;
  const lm = r.landmarks[0].map(l => [sx + l.x*s, sy + l.y*s, l.visibility ?? 1]);
  return { lm, score: CORE.reduce((a,i) => a + lm[i][2], 0) / CORE.length };
}
function detectAround(box){
  const s = Math.max(box.w, box.h) * 1.7, cx = box.x + box.w/2, cy = box.y + box.h/2;
  return detectRegion(cx - s/2, cy - s/2, Math.max(s, 96));
}
function scanFull(okFn){
  let best = null;
  const tryR = r => { if(r && (!okFn || okFn(r.lm)) && (!best || r.score > best.score)) best = r; };
  // full frame
  const s0 = Math.max(S.vw, S.vh); tryR(detectRegion((S.vw - s0)/2, (S.vh - s0)/2, s0));
  // overlapping tiles
  const s = S.vh * 0.6;
  for(let y = 0; y <= S.vh - s*0.99; y += s*0.66) for(let x = 0; x <= S.vw - s*0.99; x += s*0.66) tryR(detectRegion(x, y, s));
  return best;
}
function lmBox(lm){
  let x0=Infinity, y0=Infinity, x1=-Infinity, y1=-Infinity;
  for(const [x,y,v] of lm){ if(v < 0.3) continue; x0=Math.min(x0,x); y0=Math.min(y0,y); x1=Math.max(x1,x); y1=Math.max(y1,y); }
  if(!isFinite(x0)) return null;
  const w = x1-x0, h = y1-y0, p = Math.max(w,h)*0.12;
  return { x:x0-p, y:y0-p, w:w+2*p, h:h+2*p };
}
/* ---- identity: the tracked skier's clothing colours (torso), so the tracker does not switch to someone passing by,
   and a detector that "sees" a skeleton in the trees after the skier left the frame is rejected.
   28-bin colour histogram (4 achromatic black…white + 12 hues × 2 saturations) of the shoulder–hip box, compared with the
   Bhattacharyya coefficient. The reference is learned from the first accepted frames at your locked target, then follows slowly.
   Calibrated on ski2: same skier 0.74–0.99, another skier passing 0.19–0.37, ghost skeletons in trees ≈ 0.12–0.23. ---- */
const ID_MIN = 0.55, ID_REACQ = 0.75;     // REACQ: after the skier was lost for a while (the camera operator's shadow scores 0.36–0.81)
const idCv = document.createElement('canvas'); idCv.width = idCv.height = 24;
const idCtx = idCv.getContext('2d', { willReadFrequently:true });
function torsoHist(L){
  const xs = [11, 12, 23, 24].map(j => L[j][0]), ys = [11, 12, 23, 24].map(j => L[j][1]);
  let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const w = Math.max(x1 - x0, (y1 - y0)*0.5), cx = (x0 + x1)/2;
  x0 = Math.max(0, cx - w*0.6); x1 = Math.min(S.vw, cx + w*0.6); y0 = Math.max(0, y0); y1 = Math.min(S.vh, y1);
  if(x1 - x0 < 3 || y1 - y0 < 3) return null;
  idCtx.drawImage(video, x0, y0, x1 - x0, y1 - y0, 0, 0, 24, 24);
  const d = idCtx.getImageData(0, 0, 24, 24).data, h = new Float32Array(28);
  for(let k = 0; k < d.length; k += 4){
    const r = d[k]/255, g = d[k+1]/255, b = d[k+2]/255, mx = Math.max(r, g, b), mn = Math.min(r, g, b), sat = mx > 0 ? (mx - mn)/mx : 0;
    if(sat < 0.25 || mx < 0.15){ h[Math.min(3, Math.floor(mx*4))]++; continue; }
    const dd = mx - mn; let hu = mx === r ? ((((g - b)/dd) % 6) + 6) % 6 : mx === g ? (b - r)/dd + 2 : (r - g)/dd + 4; hu /= 6;
    h[4 + Math.min(11, Math.floor(hu*12))*2 + (sat > 0.6 ? 1 : 0)]++;
  }
  for(let k = 0; k < 28; k++) h[k] /= 576;
  return h;
}
const ID = {
  ref:null, n:0,
  reset(){ this.ref = null; this.n = 0; },
  sim(L){ if(!this.ref) return 1; const h = torsoHist(L); if(!h) return 0; let s = 0; for(let k = 0; k < 28; k++) s += Math.sqrt(this.ref[k]*h[k]); return s; },   // torso off-screen → cannot be checked → not accepted
  ok(L, strict){ return !this.ref || this.n < 3 || this.sim(L) >= (strict ? ID_REACQ : ID_MIN); },
  learn(L){
    const h = torsoHist(L); if(!h) return;
    if(!this.ref){ this.ref = h; this.n = 1; return; }
    const a = this.n < 6 ? 1/(this.n + 1) : this.sim(L) > 0.8 ? 0.03 : 0;      // first frames: average; then follow slowly (light, shadow)
    if(a) for(let k = 0; k < 28; k++) this.ref[k] += (h[k] - this.ref[k])*a;
    this.n++;
  },
};

/* ---- the selected skier's own model next to MediaPipe (web/js/personal.js + web/js/fuse.js) ----
   No trained skier selected → PM.ready is false and everything below is MediaPipe only, exactly as before. */
const roundL = L => L.map(a => [+(+a[0]).toFixed(1), +(+a[1]).toFixed(1), +(+a[2]).toFixed(2)]);
// tuned per skier (report.json → fusion: global bias + bias per body part); your slider shifts all parts together
const fuseParams = () => ({ ...FUSE_DEFAULTS, ...(PM.fusion ? { ...PM.fusion, base:PM.fusion.bias } : {}), ...(CFG.fuse || {}) });
// r: MediaPipe result or null; box: where the skier should be (guide / tracker), else MediaPipe's own find; ref: predicted pose
async function withPersonal(r, box, ref, idOk){
  if(!PM.ready) return r;
  const b = box || (r && lmBox(r.lm));
  let p = b ? await PM.detect(video, b, S.vw, S.vh) : null;
  if(p && idOk && !idOk(p.lm)) p = null;                      // not this skier (someone else / nothing)
  if(!r && !p) return null;
  const mp = r?.lm || null, pm = p?.lm || null, fz = fuseFrame(mp, pm, ref, fuseParams());
  if(!fz) return null;
  return { lm:fz.L, score:CORE.reduce((a, j) => a + fz.L[j][2], 0) / CORE.length, cand:{ mp:mp && roundL(mp), pm:pm && roundL(pm) } };
}
// re-fuse every frame that carries both candidates (after a parameter / override change, or at the end of an analysis) — no re-detection
function refuse(){
  if(!S.frames.some(f => f.cand)) return false;
  const R = fuseAll(S.frames, fuseParams(), S.ann?.fuse || []);
  for(const f of S.frames){
    if(!f.cand) continue;
    const r = R[f.i];
    if(!r){ f.lm = undefined; f.bp = undefined; f.src = 'none'; f.fu = undefined; continue; }
    f.lm = roundL(r.L); f.bp = +bodyPxOf(f.lm).toFixed(1); f.src = f.bp < CFG.minFrac/100 * S.vh ? 'small' : 'det';
    f.fu = r.used; f.ag = r.agree != null ? +r.agree.toFixed(3) : undefined;
  }
  return true;
}
async function readyPersonal(){
  if(PM.loading){ setStatus('', `Loading ${PM.name}'s model…`); await PM.loading; }
  return PM.ready;
}
const ankOf = L => [(L[27][0]+L[28][0])/2, (L[27][1]+L[28][1])/2];

/* ============ Per-frame analysis ============ */
$('#btnRun').onclick = () => analyze(S.lock ? S.lock.frame : 0, true);
$('#btnRunFrom').onclick = () => analyze(S.cur, false);
$('#btnStop').onclick = () => S.abort = true;
$('#btnRunBox').onclick = () => redetectInBoxes();

/* Guide = your boxes + your skeleton keyframes (as their bounding box). Exact on the annotated frame, linear between two guides ≤ 3 s apart,
   held ±0.7 s around a lone one — same rules as the manual boxes. Detection searches inside the guide and must land inside it. */
function buildGuides(){
  const G = new Map();
  for(const b of S.ann.boxes || []){ const [x, y, w, h] = b.box; G.set(b.i, { i:b.i, box:{ x, y, w, h } }); }
  for(const e of S.ann.pose || []){
    if(!e.p || Object.keys(e.p).length < 12) continue;
    const bb = lmBox(Array.from({ length:33 }, (_, j) => e.p[j] ? [e.p[j][0], e.p[j][1], 1] : [0, 0, 0])); if(bb) G.set(e.i, { i:e.i, box:bb, pose:true });
  }
  return [...G.values()].sort((a,b) => a.i-b.i);
}
function guideAt(G, i){
  if(!G.length) return null;
  let lo = 0, hi = G.length; while(lo < hi){ const m = (lo+hi) >> 1; if(G[m].i < i) lo = m+1; else hi = m; }
  const B = G[lo], A = G[lo-1], fps = S.fps;
  if(B && B.i === i) return { box:B.box, exact:true };
  if(A && B && B.i - A.i <= fps*3){ const t = (i-A.i)/(B.i-A.i), k = ['x','y','w','h'];
    return { box:Object.fromEntries(k.map(q => [q, A.box[q] + (B.box[q]-A.box[q])*t])), exact:false }; }
  const X = [A,B].filter(Boolean).sort((x,y) => Math.abs(x.i-i) - Math.abs(y.i-i))[0];
  return X && Math.abs(X.i-i) <= fps*0.7 ? { box:X.box, exact:false } : null;
}
// detection consistent with the guide: centre of mass inside the (slightly enlarged) box and a plausible size
function inGuide(lm, g){
  const c = comOf(lm), b = g.box, m = g.exact ? 0.25 : 0.5, bp = bodyPxOf(lm);
  const inside = c[0] > b.x - b.w*m && c[0] < b.x + b.w*(1+m) && c[1] > b.y - b.h*m && c[1] < b.y + b.h*(1+m);
  const q = bp / Math.max(b.h, 1);
  return inside && q > 0.3 && q < 1.8;
}
function detectGuided(g){ const r = detectAround(g.box); return r && r.score > 0.4 && inGuide(r.lm, g) ? r : null; }
function detRecord(i, r, box){
  const L = r.lm.map(a => [+a[0].toFixed(1), +a[1].toFixed(1), +a[2].toFixed(2)]), bp = bodyPxOf(L);
  const rec = { i, t:i/S.fps, src: bp < CFG.minFrac/100 * S.vh ? 'small' : 'det', lm:L, bp:+bp.toFixed(1) };
  const nb = lmBox(L) || box; if(nb) rec.box = [nb.x, nb.y, nb.w, nb.h].map(v => Math.round(v));
  if(r.cand) rec.cand = r.cand;
  return rec;
}

// Re-detect only frames that a guide covers and that have no accepted detection (wrong person / lost / interpolated). Everything else is left as is.
async function redetectInBoxes(){
  if(!S.lm){ alert('Pose model not loaded yet (needs internet)'); return; }
  const G = buildGuides(); if(!G.length){ alert('No boxes or skeleton keyframes yet'); return; }
  postProcess();
  const acc = S.poseInfo?.acc || [];
  const todo = []; for(let i=0;i<S.N;i++){ const g = guideAt(G, i); if(g && !(acc[i] && S.frames[i].q === 'det')) todo.push(i); }
  if(!todo.length){ setStatus('ok', 'Every frame covered by your boxes already has an accepted detection'); return; }
  video.pause(); S.analyzing = true; S.abort = false; S.seekFail = null; refreshButtons();
  let done = 0, found = 0, kept = 0, cleared = 0; const t0 = performance.now();
  for(const i of todo){
    if(S.abort) break;
    if(!await seekFrame(i)){ S.abort = true; S.seekFail = i; break; }
    const g = guideAt(G, i), old = S.frames[i];
    let r = detectGuided(g);
    if(PM.ready){ r = await withPersonal(r, g.box, null); if(r && !(r.score > 0.4 && inGuide(r.lm, g))) r = null; }
    if(r){ S.frames[i] = detRecord(i, r, g.box); found++; }
    else if(old?.lm && inGuide(old.lm, g)) kept++;                                    // old raw detection agrees with the box: keep it
    else { S.frames[i] = { i, t:i/S.fps, src:'none', box:[g.box.x, g.box.y, g.box.w, g.box.h].map(v => Math.round(v)) }; cleared++; }   // old one was someone / something else
    done++;
    const el = (performance.now() - t0)/1000;
    $('#barI').style.width = (done/todo.length*100).toFixed(1) + '%';
    $('#progT').textContent = `in boxes ${done}/${todo.length} · found ${found} · ${(done/el).toFixed(1)} fps · ${(el/done*(todo.length-done)).toFixed(0)}s left`;
    if(done % 24 === 0) postProcess();
    S.liveBox = g.box; renderAt(i, true);
  }
  S.liveBox = null; S.analyzing = false; refuse(); postProcess(); renderAt(S.cur); refreshButtons(); refreshFuseUI();
  setStatus(S.seekFail != null ? 'warn' : 'ok', S.seekFail != null ? `⚠ Stopped: the video could not seek to F${S.seekFail} (open the file with "Open video"), nothing after it was analyzed` : `${S.abort ? 'Stopped' : 'Re-detect in boxes done'} · ${done}/${todo.length} frames · new detections ${found} · kept ${kept} · cleared wrong ones ${cleared} · ` +
    `now detected ${S.stats.det} · interpolated ${S.stats.interp} — your skeleton keyframes and boxes are unchanged; export the JSON to save`);
}

async function analyze(start, both){
  if(!S.lm){ alert('Pose model not loaded yet (needs internet)'); return; }
  const fused = await readyPersonal();
  video.pause(); S.analyzing = true; S.abort = false; S.seekFail = null; refreshButtons();
  const step = CFG.step;
  const passes = [{ from:start, to:S.N-1, d:1 }];
  if(both && start > 0) passes.push({ from:start-1, to:0, d:-1 });
  const total = passes.reduce((a,p) => a + Math.floor(Math.abs(p.to - p.from)/step) + 1, 0);
  const G = buildGuides();
  let done = 0, t0 = performance.now();
  ID.reset();
  const inFrame = L => { const x = (L[23][0] + L[24][0])/2, y = (L[23][1] + L[24][1])/2; return x >= 0 && x <= S.vw && y >= 0 && y <= S.vh; };
  for(const p of passes){
    const lock0 = S.lock && S.lock.frame === start ? { ...S.lock } : null;
    let track = lock0, vel = [0,0], fails = 0, lastSize = lock0 ? Math.max(lock0.w, lock0.h) : 0, refSize = lastSize, lastCom = null, h1 = null, h2 = null;
    // the tracked skier: hips on screen + clothing colours match (stricter once lost for a while: re-acquiring is where shadows / passers-by sneak in)
    const idOk = L => inFrame(L) && ID.ok(L, fails >= 8);
    for(let i = p.from; p.d > 0 ? i <= p.to : i >= p.to; i += p.d){
      const f = S.frames[i];
      if(Math.abs(i - p.from) % step !== 0){ S.frames[i] = { i, t:i/S.fps, src:'none', skip:true }; continue; }
      if(S.abort) break;
      if(!await seekFrame(i)){ S.abort = true; S.seekFail = i; break; }
      // your boxes / skeleton keyframes: search inside them first; a detection there resets the tracker (no jump check against the old track)
      const gd = guideAt(G, i), rg = gd ? detectGuided(gd) : null;
      let r = rg || (track ? detectAround(track) : scanFull(idOk));
      if(r && !rg && !idOk(r.lm)) r = null;                     // someone else (clothing colours do not match)
      if(!r && track && fails >= 8 && !gd) r = scanFull(idOk);  // lost too long → rescan full frame for this skier
      // + the skier's model. Without a MediaPipe find it only runs where the skier just was (or in your box): a model trained on one
      // person "finds" a skeleton in any crop, so on a long-lost track it would drift onto shadows / snow
      if(fused) r = await withPersonal(r, rg ? gd.box : r ? null : (gd?.box || (fails <= 3 ? track : null)), fails <= 2 ? predict(h1, h2) : null, rg ? null : idOk);
      let ok = r && r.score > 0.4;
      if(ok && gd && !rg && !inGuide(r.lm, gd)) ok = false;   // outside your box → someone / something else
      if(!ok && gd){ const b = gd.box; track = { x:b.x, y:b.y, w:b.w, h:b.h }; lastCom = null; vel = [0,0]; }   // follow your box while undetected
      if(ok && lastCom && !rg){
        const c = comOf(r.lm), sz = Math.max(lastSize, 40);
        const lim = Math.min(sz * (1.2 + fails*0.4) + Math.hypot(...vel)*(fails+1), sz * 4);
        if(fails < 8 && dist2(c, [lastCom[0] + vel[0]*(fails+1), lastCom[1] + vel[1]*(fails+1)]) > lim) ok = false;   // jumped onto someone else
      }
      // body size changes slowly (compared with a lagging average, so it cannot creep up frame by frame onto the camera operator's
      // shadow, which is many times larger than the skier)
      if(ok && refSize && !rg){
        const nb = lmBox(r.lm), k = nb ? Math.max(nb.w, nb.h) / refSize : 1, lim = fails < 8 ? 1.6 : 2.5;
        if(k > lim || k < 1/lim) ok = false;
      }
      const rec = { i, t:i/S.fps, src:'none' };
      if(ok){
        const L = r.lm.map(a => [+a[0].toFixed(1), +a[1].toFixed(1), +a[2].toFixed(2)]);
        const bp = bodyPxOf(L), c = comOf(L);
        rec.lm = L; rec.bp = +bp.toFixed(1); if(r.cand) rec.cand = r.cand;
        h2 = h1; h1 = L; ID.learn(L);
        rec.src = bp < CFG.minFrac/100 * S.vh ? 'small' : 'det';
        const nb = lmBox(L);
        if(nb){
          track = track ? { x:track.x + (nb.x-track.x)*0.7, y:track.y + (nb.y-track.y)*0.7, w:track.w + (nb.w-track.w)*0.5, h:track.h + (nb.h-track.h)*0.5 } : nb;
          lastSize = Math.max(nb.w, nb.h); refSize = rg || !refSize ? lastSize : refSize*0.85 + lastSize*0.15;
        }
        if(lastCom) vel = [(c[0]-lastCom[0])/(fails+1)*0.6 + vel[0]*0.4, (c[1]-lastCom[1])/(fails+1)*0.6 + vel[1]*0.4];
        lastCom = c; fails = 0;
      } else if(track){
        fails++;
        const g = Math.min(1.08, 3*lastSize/Math.max(track.w, track.h));
        const cx = track.x + track.w/2 + vel[0], cy = track.y + track.h/2 + vel[1];
        const w = Math.min(track.w*g, S.vh), h = Math.min(track.h*g, S.vh);
        track = { x:cx - w/2, y:cy - h/2, w, h };
      }
      if(track) rec.box = [track.x, track.y, track.w, track.h].map(v => Math.round(v));
      S.frames[i] = rec;
      done++;
      const el = (performance.now() - t0)/1000, eta = el/done*(total-done);
      $('#barI').style.width = (done/total*100).toFixed(1) + '%';
      $('#progT').textContent = `${fused ? `MediaPipe + ${PM.name} · ` : ''}${done}/${total} · ${(done/el).toFixed(1)} fps · ${eta.toFixed(0)}s left`;
      if(done % 12 === 0 || done === total){ postProcess(); }
      S.liveBox = track; renderAt(i, true);
    }
    if(S.abort) break;
  }
  S.liveBox = null; S.analyzing = false; dropStrays(); if(fused) refuse(); postProcess(); renderAt(S.cur); refreshButtons(); refreshFuseUI();
  const st = S.stats;
  setStatus(S.seekFail != null ? 'warn' : 'ok', S.seekFail != null ? `⚠ Stopped: the video could not seek to F${S.seekFail} (open the file with "Open video"), nothing after it was analyzed` : `${S.abort ? 'Stopped' : 'Analysis done'}${fused ? ` (MediaPipe + ${PM.name}'s model, fused)` : ''} · detected ${st.det} · interpolated ${st.interp} · no data ${st.none} frames${speedHint()}`);
}

// a find of 1–2 frames, alone in ≥ 8 frames of nothing on both sides, is noise (a far-away stranger, a shape in the snow):
// left in, interpolation would draw the skier sliding to it and back. Your boxes / skeleton keyframes are never dropped.
function dropStrays(){
  const F = S.frames, has = i => !!F[i]?.lm, G = buildGuides();
  for(let i = 0; i < S.N; i++){
    if(!has(i)) continue;
    let j = i; while(j + 1 < S.N && has(j + 1)) j++;
    if(j - i < 2){
      let before = 0, after = 0;
      for(let k = i - 1; k >= 0 && !has(k) && before < 8; k--) before++;
      for(let k = j + 1; k < S.N && !has(k) && after < 8; k++) after++;
      if((before >= 8 || i - before <= 0) && (after >= 8 || j + after >= S.N - 1) && !(before === i && after === S.N - 1 - j))
        for(let k = i; k <= j; k++) if(!guideAt(G, k)) F[k] = { i:k, t:k/S.fps, src:'none' };
    }
    i = j;
  }
}

/* ============ Interpolation + metrics ============ */
function lerpL(A, B, a){ return A.map((p,k) => [p[0] + (B[k][0]-p[0])*a, p[1] + (B[k][1]-p[1])*a, Math.min(p[2], B[k][2])]); }
const smooth = (arr, r) => arr.map((x,i) => x == null ? null : win(arr, i, r, mean));
const std = v => { const m = mean(v); return Math.sqrt(mean(v.map(x => (x-m)**2))); };
const turnType = (t, fl) => t == null ? '--' : t < 15 ? 'Straight' : fl > 0.9 ? 'Short turn' : fl > 0.4 ? 'Medium turn' : 'Long turn';
const hardType = h => h == null ? '--' : h < 25 ? 'Soft/powder' : h < 50 ? 'Groomed' : h < 75 ? 'Hardpack' : 'Ice/chatter';
const cxType = c => c == null ? '--' : c < 25 ? 'Simple' : c < 50 ? 'Moderate' : c < 75 ? 'Complex' : 'Very complex';
// first 4 = terrain (right half), last 4 = body posture (left half)
const RADAR = ['Slope','Turn','Snow hardness','Complexity','Crouch','Fore-aft','Lean','Stability'];
const radarVals = m => [
  clamp((m.slope ?? 0)/40*100), m.turn ?? 0, m.hard ?? 0, m.complex ?? 0,
  m.crouch ?? 0, clamp(Math.abs(m.offX ?? 0)/25*100), clamp(Math.abs(m.lean ?? 0)/30*100), m.stab ?? 0 ];

const pct = (arr, p) => { const v = arr.filter(x => x != null && isFinite(x)).sort((a,b) => a-b); return v.length ? v[Math.min(v.length-1, Math.floor(p*(v.length-1)))] : null; };
const deriv = (arr, h, fps) => arr.map((_,i) => { const a = arr[i-h], b = arr[i+h]; return a != null && b != null ? (b-a)/(2*h/fps) : null; });
// rate limit (forward + backward) to rule out impossible instant acceleration
function rateLimit(arr, dmax){
  const o = arr.slice();
  for(let i=1;i<o.length;i++) if(o[i] != null && o[i-1] != null) o[i] = Math.max(o[i-1]-dmax, Math.min(o[i-1]+dmax, o[i]));
  for(let i=o.length-2;i>=0;i--) if(o[i] != null && o[i+1] != null) o[i] = Math.max(o[i+1]-dmax, Math.min(o[i+1]+dmax, o[i]));
  return o;
}
// normalize to 0–100 by whole-run percentiles (so metrics do not sit at 100)
const pnorm = (arr, lo=0.05, hi=0.95) => { const a = pct(arr, lo), b = pct(arr, hi); return arr.map(x => x == null || a == null ? null : clamp((x-a)/Math.max(1e-9, b-a)*100)); };
// linear interpolation of keyframes ([[frame, value], …])
const keyInterp = (keys, N) => { const k = keys.slice().sort((a,b) => a[0]-b[0]); if(!k.length) return null;
  return Array.from({length:N}, (_,i) => { if(i <= k[0][0]) return k[0][1]; if(i >= k[k.length-1][0]) return k[k.length-1][1];
    let j = 1; while(k[j][0] < i) j++; const [a,va] = k[j-1], [b,vb] = k[j]; return va + (vb-va)*(i-a)/(b-a); }); };

/* Trail / physics settings (editable in the "Trail settings · Annotations" panel, exported with the metadata) */
Object.assign(CFG, { trail:'', runLenM:null, dropM:null, startF:0, endF:null,
  aMax:0.4, slopeAvg:7, slopeMin:1, slopeMax:18, leanMax:40, hfov:118, lens:'wide', kidSpeed:'size', camH:1.7, slopeWin:40, annStep:1, poseRange:0.5 });
S.ann = { slope:[], boxes:[] }; S.ego = null; S.tele = null;

function postProcess(){
  const F = S.frames, N = F.length, fps = S.fps; if(!N) return;
  if(!Array.isArray(S.ann.speed)) S.ann.speed = [{ i:Math.round(CFG.startF || 0), kmh:15 }];
  const a0 = clamp(Math.round(CFG.startF || 0), 0, N-1), a1 = clamp(Math.round(CFG.endF ?? N-1), a0+1, N-1);
  const g0 = 9.81, ff = s => Math.max(1, Math.round(fps*s));

  // ---- 1) Landmarks: outlier removal + weighted temporal smoothing (detected weight 1, too-small 0.35, × visibility) ----
  const { raw, bp0, bpm, cRaw, wB } = poseInputs(F, fps);
  if(CFG.poseSolver === 'v1'){   // old solver (comparison only)
  const sigL = fps*0.06;
  // within ± influence of an edited frame: raw joints (after removing overall shift) more than 0.2 body heights off the edit are treated as errors and excluded
  const bad = new Array(N).fill(null);
  const KE = (S.ann.pose || []).filter(e => e.p && Object.keys(e.p).length && F[e.i]);
  if(KE.length){
    const Rk = Math.round(fps*(CFG.poseRange ?? 0.5)), rm = ff(0.3);
    const cxm = medf(cRaw.map(c => c ? c[0] : null), rm), cym = medf(cRaw.map(c => c ? c[1] : null), rm);
    for(const e of KE){
      let k0 = e.i; if(cxm[k0] == null){ for(let r=1;r<=fps*2;r++){ if(cxm[e.i-r] != null){ k0 = e.i-r; break; } if(cxm[e.i+r] != null){ k0 = e.i+r; break; } } }
      if(cxm[k0] == null) continue;
      for(let i = Math.max(0, e.i-Rk); i <= Math.min(N-1, e.i+Rk); i++){
        const L = raw[i]; if(!L || cxm[i] == null) continue; const bpv = bpm[i] || bp0[i] || 1;
        for(const [js, P] of Object.entries(e.p)){ const j = +js;
          const dx = (L[j][0]-cxm[i]) - (P[0]-cxm[k0]), dy = (L[j][1]-cym[i]) - (P[1]-cym[k0]);
          if(Math.hypot(dx, dy) > 0.2*bpv) (bad[i] ||= {})[j] = true; }
      }
    }
  }
  const Lf = new Array(N).fill(null);
  for(let j=0;j<33;j++){
    const w = raw.map((L,i) => wB[i] && !bad[i]?.[j] ? wB[i]*Math.max(0.05, L[j][2]) : 0);
    const xs = gsmooth(raw.map(L => L ? L[j][0] : null), sigL, w, 0.12), ys = gsmooth(raw.map(L => L ? L[j][1] : null), sigL, w, 0.12);
    const vs = gsmooth(raw.map(L => L ? L[j][2] : null), sigL, w, 0.12);
    for(let i=0;i<N;i++) if(xs[i] != null && ys[i] != null){ (Lf[i] ||= new Array(33))[j] = [xs[i], ys[i], vs[i] ?? 0.5]; }
  }
  const good = []; for(let i=0;i<N;i++) if(Lf[i] && Lf[i].filter(Boolean).length === 33) good.push(i); else Lf[i] = null;
  let gi = 0;
  for(let i=0;i<N;i++){
    const f = F[i];
    if(f.src === 'pend'){ f.L = null; f.q = 'pend'; continue; }
    if(Lf[i]){ f.L = Lf[i]; f.q = wB[i] && f.src === 'det' ? 'det' : 'interp'; continue; }
    while(gi < good.length && good[gi] < i) gi++;
    const n = good[gi], p = good[gi-1];
    if(p != null && n != null && n - p <= fps*3){ f.L = lerpL(Lf[p], Lf[n], (i-p)/(n-p)); f.q = 'interp'; }
    else { const k = p ?? n; if(k != null && Math.abs(k-i) <= fps*0.5){ f.L = Lf[k]; f.q = 'hold'; } else { f.L = null; f.q = 'none'; } }
  }

  // ---- 1b) Manual skeleton edits ----
  applyPoseEdits(F, fps);
  } else { const r = solvePoses(F, fps, raw, wB, S.ann, poseOpts()); S.dbg = Object.assign(S.dbg || {}, r.dbg); S.poseInfo = r.poseInfo; }

  // ---- 2) Skier position: landmark centroid; detection box / manual box when there are no landmarks ----
  const annBox = annBoxAt;
  const posX = new Array(N).fill(null), posY = new Array(N).fill(null), bpx = new Array(N).fill(null);
  for(let i=0;i<N;i++){
    const L = F[i].L;
    if(L){ const c = comOf(L); posX[i] = c[0]; posY[i] = c[1]; bpx[i] = bodyPxOf(L); continue; }
    const b = annBox(i) || (F[i].src !== 'none' ? F[i].box : null);    // on a lost frame the stored box is the tracker's search area, not the skier
    if(b){ posX[i] = b[0] + b[2]/2; posY[i] = b[1] + b[3]*0.48; bpx[i] = b[3]*0.92; }
  }
  const bodyS = gsmooth(hampel(bpx, ff(0.5), 3.5, 0), fps*0.4);
  const bodyF = fillNull(bodyS);
  const sx = gsmooth(posX, fps*0.05), sy = gsmooth(posY, fps*0.05);

  // ---- 3) Speed: follow-camera forward speed ----
  // Priority: camera GPS > your speed keyframes > slope length (fallback without GPS: the skier covers runLenM metres between
  // Run range start and end, so the average is length / time) > a 15 km/h guess. When GPS has data it is always used as measured:
  // slope length never rescales it.
  const runLen = CFG.runLenM > 0 ? +CFG.runLenM : null, vAvg = runLen ? runLen / ((a1 - a0)/fps) : 15/3.6;
  let prox = null;
  const E = S.ego;
  if(E?.by?.length === N){
    const mb = pct(E.by, 0.5), mx = pct(E.bx, 0.5);
    prox = E.by.map((b,i) => { const x = E.bx[i]; if(b == null && x == null) return null;
      return b != null && x != null ? 0.55*b/mb + 0.45*x/mx : b != null ? b/mb : x/mx; });
    // with weak snow texture (smooth groomer / backlit glare, low tex) flow cannot see motion; a reading ≈0 does not mean stopped → treat as missing and interpolate
    if(E.tex?.length === N) prox = prox.map((p,i) => E.tex[i] != null && E.tex[i] < 25 ? null : p);
    prox = hampel(prox, ff(0.5), 3, 0.15);
    prox = lerpNull(gsmooth(prox, fps*0.5)).map(p => Math.max(0, p ?? 0));
  }
  const Tl = S.tele?.gv?.length === N ? S.tele : null;
  let v, src = 'model', gpsFirst = -1;
  const meanR = a => { let s = 0; for(let i=a0;i<=a1;i++) s += a[i]; return s/(a1-a0+1); };
  const norm = () => { let s = 0; for(let i=a0;i<=a1;i++) s += v[i]; const m = s/(a1-a0+1) || 1; v = v.map(x => x*vAvg/m); };
  if(Tl && Tl.gv.some(x => x != null)){
    // GPS speed (GoPro built-in, 10 Hz): spike removal + smoothing; the opening before GPS lock is filled (see below)
    src = 'gps';
    let gv = gsmooth(hampel(Tl.gv, ff(0.6), 3.5, 1.5), fps*0.35, null, 0.3);
    const first = gv.findIndex(x => x != null); gpsFirst = first;
    if(first > 0){
      // opening without GPS lock: optical flow proved unreliable on this footage (backtest on GPS sections: 22 s of flow fill had 40+ km/h mean error,
      // and the smoother/faster the snow, the worse). Use the best backtested method instead: start at the first GPS reading and, going back with a 10 s time constant,
      // relax toward the whole-run median speed (backtest mean error ≈ 7 km/h)
      const vm = pct(gv, 0.5), v0 = gv[first], tau = fps*10;
      for(let i=0;i<first;i++) gv[i] = vm + (v0 - vm)*Math.exp(-(first - i)/tau);
    }
    v = lerpNull(gv).map(x => x ?? vAvg);          // GPS dropout mid-run: linear bridge between both sides
  } else { v = prox ? prox.slice() : new Array(N).fill(1); norm(); src = prox ? 'flow' : 'model'; }
  for(let it=0; it<3; it++){ v = v.map(x => Math.max(0, x)); v = rateLimit(v, CFG.aMax*g0/fps); if(src !== 'gps') norm(); }
  const lenMode = src !== 'gps' && !!runLen;     // no GPS, slope length known
  v = v.map(x => Math.max(0, x));
  // ---- 3b) The above is the follow camera's (filmer's) speed. Skier speed = camera speed + rate of change of camera→skier distance ----
  // Distance from apparent size: body chain nose→shoulder→hip→knee→ankle (≈ 0.9 × height; segment lengths barely change when crouching).
  // GoPro Wide/SuperView is a fisheye-type lens (≈ equidistant, r = f·θ) → f = (W/2)/(HFOV/2 in rad); Linear mode is a pinhole → f = (W/2)/tan(HFOV/2).
  // (Treating the wide lens as a pinhole under-reads distance — and its rate of change — by ≈ 1.6×.)
  const vCam = v.slice();
  const hf = (CFG.hfov ?? 118)/2/DEG, wide = CFG.lens !== 'linear';
  const fL = wide ? (S.vw/2)/hf : (S.vw/2)/Math.tan(hf), Hb = 0.9*(CFG.height || 1.25);
  const depth = bpx.map((b,i) => {
    if(!(b > 8) || posX[i] == null) return null;
    if(!wide) return fL*Hb/b;                                   // pinhole: px = f·h / depth
    const dx = posX[i] - S.vw/2, dy = posY[i] - S.vh/2, r = Math.hypot(dx, dy), th = r/fL;
    if(th < 1e-3) return fL*Hb/b;
    // fisheye: radial magnification f, tangential f·θ/sinθ; an upright body is tangential beside the centre, radial above/below it
    const k = 1 + (th/Math.sin(th) - 1)*(dx*dx)/(r*r);
    return fL*k*Hb/b*Math.cos(th);                              // range → depth along the camera's forward axis
  });
  // weights: detected poses count fully, interpolated ones little; a bigger skier is measured more precisely (distance error ∝ distance²)
  const wZ = F.map((f,i) => depth[i] == null ? 0 : (f.q === 'det' ? 1 : 0.15)*clamp(((bpx[i] || 0)/200)**2, 0.05, 1));
  // ---- distance scale from the camera height: the skier's feet sit atan(camH / distance) below the direction of travel. With the right
  // scale, that travel direction (a fixed camera pitch) does not drift with distance; fit the scale c that removes the drift (detected frames).
  let zScale = 1;
  { const Zs = [], Yf = [], camH = CFG.camH || 1.7;
    for(let i=0;i<N;i++){ const L = F[i].L; if(F[i].q !== 'det' || !L || depth[i] == null || depth[i] < 3 || depth[i] > 45 || !(bpx[i] > 40)) continue;
      Zs.push(depth[i]); Yf.push((L[27][1] + L[28][1] + L[29][1] + L[30][1])/4); }
    if(Zs.length > 300){
      const n = Zs.length, mz = Zs.reduce((a,b) => a+b, 0)/n, vz = Zs.reduce((a,z) => a + (z-mz)**2, 0);
      const drift = c => { const vp = Yf.map((y,k) => y - fL*Math.atan(camH/(c*Zs[k]))), mv = vp.reduce((a,b) => a+b, 0)/n;
        return vp.reduce((a,v,k) => a + (v-mv)*(Zs[k]-mz), 0)/vz; };
      let best = 1, bd = Infinity; for(let c = 0.5; c <= 2.0001; c += 0.01){ const d = Math.abs(drift(c)); if(d < bd){ bd = d; best = c; } }
      zScale = clamp(best, 0.6, 1.6);
    } }
  const Zk = lerpNull(gsmooth(hampel(depth.map(z => z == null ? null : z*zScale), ff(0.5), 3.5, 0.5), fps*0.8, wZ, 0.02));
  // dZ/dt: skier pulling away (distance growing) = faster than the camera. Close + detected → short window (responsive);
  // far (small in frame) or interpolated poses → long window, since size error grows with distance² and interpolated sizes lag.
  // Clamp ±6 m/s (±22 km/h) only against glitches
  const dzS = gsmooth(deriv(Zk, ff(0.5), fps), fps*0.6), dzL = gsmooth(deriv(Zk, ff(1.0), fps), fps*1.6);
  const detShare = gsmooth(F.map(f => f.q === 'det' ? 1 : 0), fps*0.6);
  const dZ = Zk.map((z,i) => { const b = Math.max(clamp(((z ?? 0) - 10)/25, 0, 1), 1 - (detShare[i] ?? 0));
    const x = dzS[i] == null ? dzL[i] : dzL[i] == null ? dzS[i] : dzS[i]*(1-b) + dzL[i]*b; return x == null ? 0 : clamp(x, -6, 6); });
  // Skier speed (default "size"): camera speed + rate of change of the camera→skier distance (apparent size, scale calibrated by camera height).
  // Skier getting smaller = pulling away = faster than the camera.
  // Your speed keyframes (km/h of the skier at a frame):
  //   before the first GPS fix — they set the camera speed there (keyframe − distance change), linear between keyframes and on to the GPS
  //     where it starts; the skier is camera + distance change in between. Without any keyframe there: estimate lowered by 20%, blended in over 2 s
  //   where GPS exists — an offset (keyframe − computed skier speed), linear between keyframes ≤ 20 s apart, fading out over ±5 s otherwise
  const EST = 0.8, blend = ff(2), mps = 1/3.6;
  const dzAvg = i => { let a = 0, n = 0; for(let k = Math.max(0, i-ff(1)); k <= Math.min(N-1, i+ff(1)); k++){ a += dZ[k]; n++; } return n ? a/n : 0; };
  let keys = (S.ann.speed || []).filter(k => k.i >= 0 && k.i < N && isFinite(k.kmh)).sort((a,b) => a.i-b.i);
  // the automatic 15 km/h start keyframe is only a guess: with a slope length it would fight the measured average
  if(lenMode && keys.length === 1 && keys[0].kmh === 15 && keys[0].i === Math.round(CFG.startF || 0)) keys = [];
  // with a slope length your keyframes correct the speed locally (offsets, like on GPS) instead of replacing it
  const gpsEdge = lenMode ? 0 : gpsFirst < 0 ? N : gpsFirst;
  const preK = keys.filter(k => k.i < gpsEdge);
  if(preK.length){
    const A = preK.map(k => [k.i, Math.max(0, k.kmh*mps - dzAvg(k.i))]);
    if(gpsEdge < N) A.push([gpsEdge, vCam[gpsEdge]]);
    const cam = keyInterp(A, N);
    for(let i=0;i<gpsEdge;i++) vCam[i] = Math.max(0, cam[i]);
  }
  const kid = i => Math.max(0, vCam[i] + dZ[i]), est = i => kid(i)*EST;
  const main = CFG.kidSpeed === 'gps' ? (i => vCam[i]) : kid;
  if(preK.length) v = vCam.map((_,i) => main(i));
  else if(lenMode){ v = vCam.map((_,i) => main(i)); const m = meanR(v) || 1; v = v.map(x => x*vAvg/m); }   // the skier averages length / time
  else if(gpsFirst < 0) v = vCam.map((_,i) => est(i));
  else v = vCam.map((_,i) => { if(i >= gpsFirst) return main(i); const w = clamp((gpsFirst - i)/blend, 0, 1); return est(i)*w + main(i)*(1-w); });
  const postK = keys.filter(k => k.i >= gpsEdge);
  if(postK.length){
    const avgV = i => { let a = 0, n = 0; for(let k = Math.max(0, i-ff(0.5)); k <= Math.min(N-1, i+ff(0.5)); k++){ a += v[k]; n++; } return a/n; };
    const D = postK.map(k => ({ i:k.i, d:k.kmh*mps - avgV(k.i) })), FADE = ff(5), GAP = ff(20);
    v = v.map((x,i) => { let j = 0; while(j < D.length && D[j].i < i) j++; const B = D[j], P = D[j-1]; let d = 0;
      if(B && B.i === i) d = B.d;
      else if(P && B && B.i - P.i <= GAP) d = P.d + (B.d - P.d)*(i-P.i)/(B.i-P.i);
      else { const X = [P,B].filter(Boolean).sort((a,b) => Math.abs(a.i-i) - Math.abs(b.i-i))[0]; if(X) d = X.d*Math.max(0, 1 - Math.abs(X.i-i)/FADE); }
      return Math.max(0, x + d); });
  }

  // ---- 4) Turn shape → lateral acceleration → lean angle (θ: tanθ = centripetal accel / g) ----
  // lateral position of the skier relative to frame centre (m). GoPro footage is already stabilized, so no gyro compensation (it double-compensated and amplified shake)
  // turning of the path itself (GPS course rate) adds its own centripetal acceleration
  let omegaPath = null;
  if(Tl) omegaPath = fillNull(gsmooth(deriv(gsmooth(Tl.course, fps*0.5), ff(0.3), fps), fps*0.6)).map(w => (w ?? 0)/DEG);
  const yLat = posX.map((x,i) => x == null ? null : (x - S.vw/2)*CFG.height/(bodyF[i] || 1));
  // the smaller the skier, the more metres per pixel and the larger the error → weight falls with height², with stronger smoothing
  const wPos = F.map((f,i) => posX[i] == null ? 0 : clamp(((bodyF[i] || 0)/300)**2, 0.04, 1) * (f.q === 'det' ? 1 : 0.5));
  const ys = gsmooth(hampel(yLat, ff(0.4), 3.5, 0.25), fps*0.4, wPos, 0.02);
  const hd = ff(0.12);
  const vLat = gsmooth(deriv(ys, hd, fps), fps*0.2);
  let aLat = gsmooth(deriv(vLat, hd, fps), fps*0.25).map(a => a == null ? null : 0.6*g0*Math.tanh(a/(0.6*g0)));   // soft cap on lateral accel at 0.6 g
  let omega = omegaPath || new Array(N).fill(0);
  if(!omegaPath && E?.yaw?.length === N){
    const fpx = (E.w/2)/Math.tan(CFG.hfov/2/DEG);
    omega = fillNull(gsmooth(hampel(E.yaw, ff(0.4), 3.5, 0.5), fps*0.3)).map(y => -(y ?? 0)*fps/fpx);   // background flowing left = camera turning right
  }
  let aTot = fillNull(aLat.map((a,i) => a == null ? null : a + v[i]*omega[i])).map(a => clamp(a ?? 0, -0.9*g0, 0.9*g0));
  aTot = gsmooth(aTot, fps*0.12).map(a => a ?? 0);
  const thPhys = aTot.map(a => Math.atan(a/g0)*DEG);
  S.dbg = Object.assign(S.dbg || {}, { aLat, omega, v, vCam, Zk, dZ, depth, yLat, ys, bodyF });
  // body tilt from landmarks (≈ lean when filmed from behind), long-term camera-roll bias removed, then fused with the physics model
  const poseLean = F.map(f => { if(!f.L || f.q !== 'det') return null; const c = comOf(f.L), a = ankOf(f.L); return Math.atan2(c[0]-a[0], a[1]-c[1])*DEG; });
  const bias = fillNull(gsmooth(poseLean, fps*6));
  const pl = hampel(poseLean.map((x,i) => x == null ? null : x - (bias[i] ?? 0)), ff(0.3), 3, 4);
  let lean = thPhys.map((t,i) => pl[i] == null ? t : 0.55*t + 0.45*clamp(pl[i], t-12, t+12));
  lean = gsmooth(lean, fps*0.12).map(x => clamp(x ?? 0, -CFG.leanMax, CFG.leanMax));

  // ---- 5) Longitudinal acceleration / G ----
  const aLong = gsmooth(deriv(v, ff(0.25), fps), fps*0.3).map(a => a ?? 0);

  // ---- 6) Slope: manual keyframes first; otherwise average slope + long-term acceleration trend (steeper keeps accelerating) ----
  let slope;
  const ks = keyInterp((S.ann.slope || []).map(k => [k.i, k.deg]), N);
  if(S.manualSlope != null) slope = new Array(N).fill(S.manualSlope);
  else if(ks) slope = gsmooth(ks, fps*1.5).map(x => clamp(x, CFG.slopeMin, CFG.slopeMax));
  else if(Tl && Tl.alt.some(x => x != null)){
    // slope along the path: linear regression of altitude vs horizontal distance within ±slopeWin metres
    const gd = Tl.gd, al = Tl.alt, W = CFG.slopeWin; let lo = 0, hi = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, n = 0;
    const idx = []; for(let i=0;i<N;i++) if(gd[i] != null && al[i] != null) idx.push(i);
    const raw = new Array(N).fill(null);
    for(const i of idx){
      while(hi < idx.length && gd[idx[hi]] <= gd[i] + W){ const j = idx[hi++]; sx += gd[j]; sy += al[j]; sxx += gd[j]**2; sxy += gd[j]*al[j]; n++; }
      while(lo < hi && gd[idx[lo]] < gd[i] - W){ const j = idx[lo++]; sx -= gd[j]; sy -= al[j]; sxx -= gd[j]**2; sxy -= gd[j]*al[j]; n--; }
      const den = n*sxx - sx*sx; if(n > 10 && den > 1e-6) raw[i] = Math.atan(-(n*sxy - sx*sy)/den)*DEG;
    }
    slope = fillNull(gsmooth(hampel(raw, ff(1), 3, 1.5), fps*1.0)).map(x => clamp(x ?? CFG.slopeAvg, CFG.slopeMin, CFG.slopeMax));
  }
  else {
    const base = CFG.dropM && runLen ? Math.asin(Math.min(0.9, CFG.dropM/runLen))*DEG : CFG.slopeAvg;
    const tr = gsmooth(aLong, fps*3).map(a => Math.asin(clamp((a ?? 0)/g0, -0.5, 0.5))*DEG*1.3);
    let m = 0; for(let i=a0;i<=a1;i++) m += tr[i]; m /= (a1-a0+1);
    slope = tr.map(x => clamp(base + x - m, CFG.slopeMin, CFG.slopeMax));
  }

  // ---- 7) CoM height / crouch / fore-aft lean ----
  let offY = F.map((f,i) => { if(!f.L) return null; const c = comOf(f.L), a = ankOf(f.L); return Math.hypot(a[0]-c[0], a[1]-c[1])*CFG.height/(bodyF[i] || 1)*100; });
  offY = fillNull(gsmooth(hampel(offY, ff(0.4), 3, 3), fps*0.4)).map(x => clamp(x ?? CFG.height*55, CFG.height*30, CFG.height*62));
  const stand = pct(offY, 0.95) || CFG.height*55;
  const crouch = offY.map(y => clamp((1 - y/stand)*250));
  // fore-aft lean (+ forward / − back seat): braking needs sitting back to balance (tanφ = a/g); kids habitually sit back a little, more so when crouched deep
  let fa = aLong.map((a,i) => Math.atan(a/g0)*DEG*0.8 - 2 - Math.max(0, crouch[i]-55)*0.08);
  fa = gsmooth(fa, fps*0.25).map(x => clamp(x ?? 0, -20, 15));
  const offX = fa.map((x,i) => Math.sin(x/DEG)*offY[i]);

  // ---- 8) Terrain metrics ----
  const aS = gsmooth(aTot.map(Math.abs), fps*0.5);
  const turn = aS.map(a => clamp((a ?? 0)/(0.45*g0)*100));
  const sgn = gsmooth(aTot, fps*0.4).map(a => Math.sign(a ?? 0) || 1), rf = ff(1.5);
  const flips = sgn.map((_,i) => { let n = 0; for(let j = Math.max(1,i-rf); j <= Math.min(N-1,i+rf); j++) if(sgn[j] !== sgn[j-1]) n++; return n/3; });
  let hardRaw;
  if(Tl){                         // snow hardness: GoPro accelerometer high-frequency vibration (partly normalized by speed)
    hardRaw = gsmooth(Tl.vib, fps*0.4).map((x,i) => x == null ? null : x/Math.sqrt(Math.max(0.3, v[i]/vAvg)));
  } else if(E?.pitch?.length === N){     // snow hardness: high-frequency camera chatter (hardpack / ice chatter more)
    const p = E.pitch.map(x => x ?? null), yw = E.yaw.map(x => x ?? null);
    const lp = gsmooth(p, fps*0.08), ly = gsmooth(yw, fps*0.08);
    const e2 = p.map((x,i) => x == null || lp[i] == null ? null : (x-lp[i])**2 + 0.5*((yw[i] ?? 0)-(ly[i] ?? 0))**2);
    hardRaw = gsmooth(e2, fps*0.5).map((x,i) => x == null ? null : Math.sqrt(x)/Math.max(0.3, v[i]/vAvg));
  } else {
    const ankY = F.map(f => f.q === 'det' && f.L ? ankOf(f.L)[1] : null), ankS = gsmooth(ankY, fps*0.1);
    hardRaw = gsmooth(ankY.map((y,i) => y == null || ankS[i] == null ? null : ((y-ankS[i])/(bodyF[i] || 1))**2), fps*0.5).map(x => x == null ? null : Math.sqrt(x));
  }
  const hard = fillNull(gsmooth(pnorm(hardRaw, 0.05, 0.95).map(x => x == null ? null : 15 + x*0.7), fps*0.6)).map(x => x ?? 40);
  const gstd = aLong.map((_,i) => win(aLong, i, ff(1), std)), tstd = turn.map((_,i) => win(turn, i, rf, std));
  const gN = pnorm(gstd), tN = pnorm(tstd);
  const complex = gsmooth(turn.map((t,i) => 0.3*(gN[i] ?? 0) + 0.3*t + 0.2*hard[i] + 0.2*(tN[i] ?? 0)), fps*0.5).map(x => clamp(x ?? 0));
  const stab = lean.map((_,i) => clamp(100 - (win(lean, i, ff(0.5), std) ?? 0)*3 - (win(fa, i, ff(0.5), std) ?? 0)*6));
  const dirS = gsmooth(vLat, fps*0.4).map(x => x == null ? null : Math.sign(x) || null), dir = fillNull(dirS).map(d => d || 1);

  // ---- Ski line: axial direction (heel→toe of both feet), smoothed over time ----
  // From behind the skis point into the image, so heel and toe nearly overlap (a few px) and the per-frame direction is noise.
  // Doubled-angle averaging (a line has no front/back), weighted by how long the projected foot is (short = unreliable),
  // your skeleton keyframes ×4, interpolated frames ×0.5; σ 0.25 s.
  const skC = new Array(N).fill(null), skS = new Array(N).fill(null), skW = new Array(N).fill(0);
  for(let i=0;i<N;i++){ const L = F[i].L; if(!L) continue;
    const ua = [L[31][0]-L[29][0], L[31][1]-L[29][1]]; let ub = [L[32][0]-L[30][0], L[32][1]-L[30][1]];
    if(ua[0]*ub[0] + ua[1]*ub[1] < 0) ub = [-ub[0], -ub[1]];
    const ux = ua[0]+ub[0], uy = ua[1]+ub[1], len = Math.hypot(ux, uy), bpv = bodyF[i] || bodyPxOf(L); if(!len || !bpv) continue;
    const th = Math.atan2(uy, ux); skC[i] = Math.cos(2*th); skS[i] = Math.sin(2*th);
    skW[i] = Math.min(1, len/(0.16*bpv))**2 * (F[i].manual ? 4 : F[i].q === 'det' ? 1 : 0.5); }
  const sC = fillNull(gsmooth(skC, fps*0.25, skW, 0.02)), sS = fillNull(gsmooth(skS, fps*0.25, skW, 0.02));
  // where the feet disagree (resultant near 0) the axis can still flip quickly → unwrap (mod 180°) and smooth the angle once more (σ 0.2 s)
  const ax0 = sC.map((c,i) => c == null || sS[i] == null ? null : Math.atan2(sS[i], c)/2*DEG);
  let prevA = null; const axU = ax0.map(x => { if(x == null) return null; if(prevA != null){ while(x - prevA > 90) x -= 180; while(x - prevA < -90) x += 180; } return prevA = x; });
  const skiAx = gsmooth(axU, fps*0.2);

  // ---- Write out ----
  const altF = Tl ? fillNull(gsmooth(Tl.alt, fps*1)) : null;
  let dist = 0, drop = 0; const st = { zScale, det:0, interp:0, none:0, peak:0, sum:0, n:0, camSum:0, maxLean:0, vAvg:lenMode ? vAvg*3.6 : null, ego:!!prox, src:lenMode ? 'length' : src, needLen:src !== 'gps' && !runLen };
  for(let i=0;i<N;i++){
    const f = F[i];
    if(f.q === 'det') st.det++; else if(f.q === 'interp' || f.q === 'hold') st.interp++; else st.none++;
    if(f.q === 'pend'){ f.m = null; continue; }
    const sl = slope[i], s = sl/DEG, inRun = i >= a0 && i <= a1;
    dist += inRun ? v[i]/fps : 0; drop += inRun ? v[i]/fps*Math.sin(s) : 0;
    if(altF && altF[i] != null && altF[a0] != null) drop = altF[a0] - altF[i];
    const m = { slope:sl, lean:lean[i], leanRel:fa[i], fa:fa[i], aLat:aTot[i], bp:bodyF[i], dir:dir[i], com:[sx[i], sy[i]], offX:offX[i], offY:offY[i],
      crouch:crouch[i], stab:stab[i], turn:turn[i], turnType:turnType(turn[i], flips[i]), hard:hard[i], hardType:hardType(hard[i]),
      complex:complex[i], cxType:cxType(complex[i]), speed:v[i]*3.6, camSpeed:vCam[i]*3.6, gap:Zk[i], wind:v[i] + CFG.ambient, g:aLong[i]/g0, dist, drop, ski:skiAx[i] };
    if(inRun){ st.peak = Math.max(st.peak, m.speed); st.sum += m.speed; st.camSum += m.camSpeed; st.n++; }
    st.maxLean = Math.max(st.maxLean, Math.abs(lean[i]));
    f.m = m;
  }
  st.avg = st.n ? st.sum/st.n : null; st.camAvg = st.n ? st.camSum/st.n : null;
  const acc = new Array(RADAR.length).fill(0); let an = 0;
  for(let i=a0;i<=a1;i++){ const m = F[i].m; if(!m) continue; radarVals(m).forEach((x,j) => acc[j] += x); an++; }
  st.radarAvg = an ? acc.map(x => x/an) : null;
  S.stats = st;
  if(!S.ann.jumps){ S.ann.jumps = detectJumps(F, fps, raw, bodyF, lean, crouch); saveAnn(); }   // the list is detected once and then fixed; it does not change with edits
  S.events = jumpStatus(S.ann.jumps, fps);
  if((S.ann.boxes || []).some(b => b.fx === undefined)) setTimeout(fitMissingBoxes, 300);
  buildTimeline();
  if(typeof refreshAnnUI === 'function') refreshAnnUI();
  if(typeof drawScrub === 'function') drawScrub();
  if(typeof refreshJumps === 'function') refreshJumps();
}

/* ============ Rendering ============ */
function resize(){
  const dpr = devicePixelRatio || 1;
  for(const c of [overlay, $('#dSpeed'), $('#dRadar'), $('#timeline'), $('#avatar'), $('#scrubBg'), $('#zoom')]){
    c.width = Math.round(c.clientWidth*dpr); c.height = Math.round(c.clientHeight*dpr);
  }
  buildTimeline(); drawScrub(); renderAt(S.cur);
}
addEventListener('resize', resize);
new ResizeObserver(() => resize()).observe(stage);

function renderAt(i, live){
  if(!S.N) return;
  S.cur = i;
  const f = S.frames[i];
  if(S.edit && S.edit.wf !== i){ flushPend(); S.edit.work = null; }
  drawOverlay(f, live);
  drawEditHandles();
  drawPosePanel(i);
  drawDashInfo(f);
  drawDashSpeed(i);
  drawDashRadar(i);
  drawAvatar(i);
  drawZoom(i);
  drawTimelineHead(i);
  syncScrub(i);
  drawTable(i);
}

/* ---- Dashboard · speedometer + ±5 s speed timeline ---- */
function drawDashSpeed(i){
  const [c,W,H,d] = ctx2('#dSpeed'); if(!S.N) return;
  const st = S.stats, f = S.frames[i], spd = f?.m?.speed ?? null, peak = st.peak || 0;
  const max = [10,20,40,60,80,100,140].find(x => x >= peak*1.1) || 140;
  const mono = s => `${s}px "SF Mono",Menlo,monospace`;
  // ---------- Gauge ----------
  const cx = W/2, R = Math.min(W*0.27, H*0.33), cy = 8*d + R + 6*d;
  const a0 = Math.PI*0.8, a1 = Math.PI*2.2, A = v => a0 + (a1-a0)*Math.max(0, Math.min(1, v/max));
  c.lineCap = 'butt';
  c.strokeStyle = 'rgba(120,170,220,.16)'; c.lineWidth = 9*d; c.beginPath(); c.arc(cx,cy,R,a0,a1); c.stroke();
  for(let k=0;k<=20;k++){
    const v = max*k/20, a = A(v), big = k % 5 === 0, r0 = R + 7*d, r1 = R + (big ? 14 : 10)*d;
    c.strokeStyle = big ? 'rgba(200,225,255,.75)' : 'rgba(200,225,255,.25)'; c.lineWidth = (big ? 1.6 : 1)*d;
    c.beginPath(); c.moveTo(cx+Math.cos(a)*r0, cy+Math.sin(a)*r0); c.lineTo(cx+Math.cos(a)*r1, cy+Math.sin(a)*r1); c.stroke();
    if(big){ c.fillStyle = 'rgba(200,225,255,.7)'; c.font = mono(8.5*d); c.textAlign = 'center'; c.fillText(+v.toFixed(1), cx+Math.cos(a)*(R+22*d), cy+Math.sin(a)*(R+22*d)+3*d); }
  }
  if(spd != null){
    const g = c.createConicGradient ? c.createConicGradient(a0, cx, cy) : null;
    if(g){ g.addColorStop(0,'#0e7490'); g.addColorStop(0.5,'#22d3ee'); g.addColorStop(0.78,'#f472b6'); g.addColorStop(1,'#f472b6'); }
    c.strokeStyle = g || '#22d3ee'; c.lineWidth = 9*d; c.lineCap = 'round'; c.shadowColor = '#22d3ee'; c.shadowBlur = 14*d;
    c.beginPath(); c.arc(cx,cy,R,a0,A(spd)); c.stroke(); c.shadowBlur = 0;
    // needle
    const a = A(spd); c.strokeStyle = '#fff'; c.lineWidth = 2*d;
    c.beginPath(); c.moveTo(cx+Math.cos(a)*(R*0.55), cy+Math.sin(a)*(R*0.55)); c.lineTo(cx+Math.cos(a)*(R+4*d), cy+Math.sin(a)*(R+4*d)); c.stroke();
  }
  const mark = (v, col) => { if(!v) return; const a = A(v); c.strokeStyle = col; c.lineWidth = 2.5*d; c.lineCap = 'butt';
    c.beginPath(); c.moveTo(cx+Math.cos(a)*(R-7*d), cy+Math.sin(a)*(R-7*d)); c.lineTo(cx+Math.cos(a)*(R+7*d), cy+Math.sin(a)*(R+7*d)); c.stroke(); };
  mark(peak, '#f472b6'); mark(st.avg, '#fbbf24');
  c.textAlign = 'center'; c.fillStyle = '#fff'; c.shadowColor = '#22d3ee'; c.shadowBlur = 14*d;
  c.font = `700 ${Math.round(R*0.5)}px "SF Mono",Menlo,monospace`; c.fillText(spd != null ? spd.toFixed(1) : '--', cx, cy + R*0.14); c.shadowBlur = 0;
  c.fillStyle = 'rgba(200,225,255,.65)'; c.font = `${9*d}px -apple-system,sans-serif`; c.fillText('km/h', cx, cy + R*0.14 + 13*d);
  // corners: peak / average
  c.font = mono(9*d); c.textAlign = 'left'; c.fillStyle = '#f472b6'; c.fillText('▲ ' + tr('PEAK'), 2*d, 12*d);
  c.font = `700 ${mono(12*d)}`; c.fillText(peak ? peak.toFixed(1) : '--', 2*d, 26*d);
  c.textAlign = 'right'; c.fillStyle = '#fbbf24'; c.font = mono(9*d); c.fillText(tr('AVG') + ' ◆', W - 2*d, 12*d);
  c.font = `700 ${mono(12*d)}`; c.fillText(st.avg != null ? st.avg.toFixed(1) : '--', W - 2*d, 26*d);

  // ---------- Timeline (joined to the gauge: a line from the gauge to the NOW playhead) ----------
  const tT = cy + R*0.62 + 12*d, tB = H - 12*d, th = tB - tT, padX = 2*d, iw = W - padX*2;
  const span = Math.round(S.fps*5), i0 = i - span, i1 = i + span;
  let wmax = 0; for(let j = Math.max(0,i0); j <= Math.min(S.N-1,i1); j++){ const v = S.frames[j].m?.speed; if(v != null && v > wmax) wmax = v; }
  const tmax = Math.max(1, Math.ceil(wmax*1.25*2)/2);   // timeline y-axis adapts to the ±5 s window
  const X = j => padX + (j - i0)/(i1 - i0)*iw, Y = v => tT + (1 - Math.min(1, v/tmax))*th;
  // background + grid
  c.fillStyle = 'rgba(255,255,255,.03)'; c.fillRect(padX, tT, iw, th);
  c.strokeStyle = 'rgba(200,225,255,.08)'; c.lineWidth = 1;
  for(let k=1;k<4;k++){ const y = tT + th*k/4; c.beginPath(); c.moveTo(padX,y); c.lineTo(W-padX,y); c.stroke(); }
  for(let s=-4;s<=4;s++){ if(!s) continue; const x = X(i + s*S.fps); c.beginPath(); c.moveTo(x,tT); c.lineTo(x,tB); c.stroke(); }
  // darken the future half
  c.fillStyle = 'rgba(0,0,0,.25)'; c.fillRect(X(i), tT, W - padX - X(i), th);
  // quality bar
  const bw = Math.max(1, iw/(i1-i0)) + 0.5;
  for(let j = Math.max(0,i0); j <= Math.min(S.N-1,i1); j++){
    const q = S.frames[j].q; c.fillStyle = q === 'det' ? 'rgba(34,211,238,.55)' : q === 'interp' || q === 'hold' ? 'rgba(251,191,36,.6)' : 'rgba(239,68,68,.35)';
    c.fillRect(X(j), tB + 2*d, bw, 2.5*d);
  }
  const pts = [];
  for(let j = Math.max(0,i0); j <= Math.min(S.N-1,i1); j++){ const m = S.frames[j].m; pts.push(m?.speed != null ? [j, m.speed] : null); }
  const ga = c.createLinearGradient(0, tT, 0, tB); ga.addColorStop(0,'rgba(34,211,238,.45)'); ga.addColorStop(1,'rgba(34,211,238,0)');
  const lg = c.createLinearGradient(0, tT, 0, tB); lg.addColorStop(0,'#f472b6'); lg.addColorStop(0.5,'#22d3ee'); lg.addColorStop(1,'#0e7490');
  const seg = (s, future) => {
    if(s.length < 2) return;
    c.globalAlpha = future ? 0.3 : 1;
    c.beginPath(); s.forEach(([j,v],k) => k ? c.lineTo(X(j),Y(v)) : c.moveTo(X(j),Y(v)));
    c.lineTo(X(s[s.length-1][0]), tB); c.lineTo(X(s[0][0]), tB); c.closePath(); c.fillStyle = ga; c.fill();
    c.beginPath(); s.forEach(([j,v],k) => k ? c.lineTo(X(j),Y(v)) : c.moveTo(X(j),Y(v)));
    c.strokeStyle = lg; c.lineWidth = 1.8*d; c.lineCap = 'round'; c.lineJoin = 'round';
    if(!future){ c.shadowColor = '#22d3ee'; c.shadowBlur = 6*d; } c.stroke(); c.shadowBlur = 0; c.globalAlpha = 1;
  };
  for(const future of [false, true]){
    let s = [];
    for(const p of pts){ if(!p || (future ? p[0] < i : p[0] > i)){ seg(s, future); s = []; continue; } s.push(p); }
    seg(s, future);
  }
  // window peak
  const valid = pts.filter(Boolean);
  if(valid.length){
    const pk = valid.reduce((a,b) => b[1] > a[1] ? b : a);
    c.fillStyle = '#f472b6'; c.beginPath(); c.arc(X(pk[0]), Y(pk[1]), 2.5*d, 0, 7); c.fill();
  }
  // playhead + line to the gauge
  const x = X(i), y = spd != null ? Y(spd) : tB;
  c.strokeStyle = 'rgba(255,255,255,.35)'; c.lineWidth = 1*d; c.setLineDash([2*d,3*d]);
  c.beginPath(); c.moveTo(cx, cy + R*0.14 + 18*d); c.lineTo(x, tT); c.stroke(); c.setLineDash([]);
  c.strokeStyle = 'rgba(255,255,255,.85)'; c.lineWidth = 1.2*d; c.beginPath(); c.moveTo(x, tT); c.lineTo(x, tB); c.stroke();
  if(spd != null){ c.fillStyle = '#fff'; c.shadowColor = '#22d3ee'; c.shadowBlur = 10*d; c.beginPath(); c.arc(x, y, 3.5*d, 0, 7); c.fill(); c.shadowBlur = 0; }
  c.font = mono(8*d); c.fillStyle = 'rgba(200,225,255,.55)';
  c.textAlign = 'left'; c.fillText('-5s', padX + 1*d, tB - 3*d);
  c.textAlign = 'right'; c.fillText('+5s', W - padX - 1*d, tB - 3*d);
  c.textAlign = 'left'; c.fillText(`${+tmax.toFixed(1)} km/h`, padX + 1*d, tT + 9*d);
  c.textAlign = 'center'; c.fillStyle = '#fff'; c.fillText(tr('NOW'), x, H - 1*d);
}

/* ---- Dashboard · terrain + posture radar ---- */
function drawDashRadar(i){
  const [c,W,H,d] = ctx2('#dRadar');
  const f = S.frames[i], m = f?.m, n = RADAR.length;
  const cx = W/2, cy = H/2 + 4*d, R = Math.min(W*0.29, H*0.33);
  const A = k => -Math.PI/2 + (k + 0.5)*2*Math.PI/n, P = (k, v) => [cx + Math.cos(A(k))*R*v/100, cy + Math.sin(A(k))*R*v/100];
  const CT = '#a3e635', CP = '#fb923c', grp = k => k < 4 ? CT : CP;
  // half backgrounds: right = terrain, left = posture
  for(const [s, e, col] of [[-Math.PI/2, Math.PI/2, 'rgba(163,230,53,'], [Math.PI/2, Math.PI*1.5, 'rgba(251,146,60,']]){
    const g = c.createRadialGradient(cx,cy,0,cx,cy,R*1.08); g.addColorStop(0, col + '0)'); g.addColorStop(1, col + '.13)');
    c.fillStyle = g; c.beginPath(); c.moveTo(cx,cy); c.arc(cx,cy,R*1.08,s,e); c.closePath(); c.fill();
  }
  c.strokeStyle = 'rgba(200,225,255,.25)'; c.lineWidth = 1*d; c.beginPath(); c.moveTo(cx, cy - R*1.12); c.lineTo(cx, cy + R*1.12); c.stroke();
  // grid
  for(let r=1;r<=4;r++){
    c.beginPath(); for(let k=0;k<=n;k++){ const [x,y] = P(k%n, r*25); k ? c.lineTo(x,y) : c.moveTo(x,y); }
    c.strokeStyle = r === 4 ? 'rgba(200,225,255,.28)' : 'rgba(200,225,255,.1)'; c.lineWidth = 1*d; c.stroke();
  }
  for(let k=0;k<n;k++){ const [x,y] = P(k,100); c.beginPath(); c.moveTo(cx,cy); c.lineTo(x,y); c.strokeStyle = 'rgba(200,225,255,.1)'; c.stroke(); }
  const poly = (vals, fill, stroke, lw, glow) => {
    c.beginPath(); vals.forEach((v,k) => { const [x,y] = P(k, Math.max(3, v)); k ? c.lineTo(x,y) : c.moveTo(x,y); }); c.closePath();
    if(fill){ c.fillStyle = fill; c.fill(); }
    if(stroke){ c.strokeStyle = stroke; c.lineWidth = lw*d; if(glow){ c.shadowColor = stroke; c.shadowBlur = glow*d; } c.stroke(); c.shadowBlur = 0; }
  };
  if(S.stats.radarAvg){ c.setLineDash([3*d,3*d]); poly(S.stats.radarAvg, null, 'rgba(244,114,182,.75)', 1.1); c.setLineDash([]); }
  const back = Math.round(S.fps*0.6), stepB = Math.max(1, Math.round(back/5));
  for(let j = i - back; j < i; j += stepB){ const mm = S.frames[j]?.m; if(!mm) continue; poly(radarVals(mm), null, `rgba(34,211,238,${(1 - (i-j)/back)*0.35})`, 1); }
  let vals = null;
  if(m){
    vals = radarVals(m);
    const gr = c.createRadialGradient(cx,cy,0,cx,cy,R); gr.addColorStop(0,'rgba(34,211,238,.08)'); gr.addColorStop(1,'rgba(34,211,238,.42)');
    poly(vals, gr, '#e6f7ff', 1.6, 10);
    vals.forEach((v,k) => { const [x,y] = P(k, Math.max(3,v)); c.fillStyle = grp(k); c.shadowColor = grp(k); c.shadowBlur = 8*d; c.beginPath(); c.arc(x,y,3*d,0,7); c.fill(); c.shadowBlur = 0; });
  }
  // axis labels: name + value
  const raw = m ? [`${fx(m.slope)}°`, tr(m.turnType), tr(m.hardType), tr(m.cxType),
    `${tr('CoM')} ${fx(m.offY,0)}cm`, `${m.offX >= 0 ? '+' : ''}${fx(m.offX)}cm`, `${tr(m.lean >= 0 ? 'R' : 'L')} ${fx(Math.abs(m.lean))}°`, m.stab == null ? '--' : tr(m.stab > 70 ? 'Stable' : m.stab > 40 ? 'Fair' : 'Wobbly')] : [];
  for(let k=0;k<n;k++){
    const a = A(k), co = Math.cos(a), x = cx + co*(R + 9*d), y = cy + Math.sin(a)*(R + 12*d) + (Math.sin(a) > 0 ? 6*d : -2*d);
    c.textAlign = co > 0.15 ? 'left' : co < -0.15 ? 'right' : 'center';
    c.fillStyle = grp(k); c.font = `600 ${9.5*d}px -apple-system,"PingFang SC",sans-serif`;
    c.fillText(`${tr(RADAR[k])}${vals ? ' ' + vals[k].toFixed(0) : ''}`, x, y);
    if(vals){ c.fillStyle = 'rgba(220,235,255,.75)'; c.font = `${8.5*d}px "SF Mono",Menlo,monospace`; c.fillText(raw[k] ?? '', x, y + 11*d); }
  }
  // corner tags
  c.font = `700 ${9*d}px -apple-system,"PingFang SC",sans-serif`;
  c.textAlign = 'right'; c.fillStyle = CT; c.fillText(tr('TERRAIN') + ' ▸', W - 2*d, 11*d);
  c.textAlign = 'left'; c.fillStyle = CP; c.fillText('◂ ' + tr('POSTURE'), 2*d, 11*d);
  c.font = `${8.5*d}px -apple-system,"PingFang SC",sans-serif`; c.fillStyle = 'rgba(220,235,255,.7)';
  const curL = '━ ' + tr('Current') + '   '; c.fillText(curL, 2*d, H - 3*d); c.fillStyle = '#f472b6'; c.fillText('┅ ' + tr('Run average'), 2*d + c.measureText(curL).width, H - 3*d);
}

function drawDashInfo(f){
  const m = f?.m;
  $('#dFrame').textContent = `F ${S.cur} · ${(S.cur/S.fps).toFixed(2)}s`;
  const it = (k, v, col) => `<span style="--c:${col}"><i>${k}</i>${v}</span>`;
  $('#dStats').innerHTML =
    it(tr('Slope'), `${fx(m?.slope)}°`, '#a3e635') + it(tr('Wind'), `${fx(m?.wind)}<small>m/s</small>`, '#c084fc') +
    it('G', m?.g != null ? (m.g >= 0 ? '+' : '') + m.g.toFixed(2) : '--', '#f472b6') +
    it(tr('Distance'), `${fx(m?.dist, 0)}<small>m</small>`, '#e6f1ff') +
    it(tr('Source'), f ? `<b class="q ${f.q}">${tr(QNAME[f.q]) || '--'}</b>` : '--', '#e6f1ff');
}

/* ---- Avatar · center-of-mass offset ---- */
function drawAvatar(i){
  const [c,W,H,d] = ctx2('#avatar');
  const f = S.frames[i], m = f?.m, L = f?.L;
  // background grid
  c.strokeStyle = '#0f1a26'; c.lineWidth = 1;
  for(let x=0;x<W;x+=24*d){ c.beginPath(); c.moveTo(x,0); c.lineTo(x,H); c.stroke(); }
  for(let y=0;y<H;y+=24*d){ c.beginPath(); c.moveTo(0,y); c.lineTo(W,y); c.stroke(); }
  const ox = W*0.42, oy = H*0.74;   // ankle midpoint
  const slope = m?.slope ?? 0, s = slope/DEG;
  // snow slope
  c.save(); c.translate(ox, oy); c.rotate(s);
  const sg = c.createLinearGradient(0,0,0,H*0.5); sg.addColorStop(0,'rgba(200,230,255,.22)'); sg.addColorStop(1,'rgba(200,230,255,0)');
  c.fillStyle = sg; c.fillRect(-W, 6*d, W*2, H);
  c.strokeStyle = '#cfe8ff'; c.lineWidth = 2*d; c.shadowColor = '#9bd2ff'; c.shadowBlur = 10*d;
  c.beginPath(); c.moveTo(-W, 6*d); c.lineTo(W, 6*d); c.stroke(); c.shadowBlur = 0;
  // balance zone (±5 cm fore-aft under the feet)
  c.restore();
  if(!L || !m){ c.fillStyle = '#7f93ab'; c.font = `${12*d}px -apple-system,sans-serif`; c.textAlign = 'center'; c.fillText(tr('No data this frame'), W/2, H/2); return; }
  const dir = m.dir || 1, an = ankOf(L), bp = m.bp || bodyPxOf(L);
  const sc = (H*0.58)/bp;                         // video px → canvas px
  const T = p => [ox + (p[0]-an[0])*dir*sc, oy + (p[1]-an[1])*sc];
  const cmPx = sc * bp / CFG.height / 100;        // 1 cm → canvas px
  const u = [Math.cos(s), Math.sin(s)], nrm = [Math.sin(s), -Math.cos(s)];   // slope direction (forward) / normal (up)
  // skis
  c.strokeStyle = '#a3e635'; c.lineWidth = 4*d; c.lineCap = 'round'; c.shadowColor = '#a3e635'; c.shadowBlur = 8*d;
  const sk = bp*0.6*sc; c.beginPath(); c.moveTo(ox - u[0]*sk*0.8, oy - u[1]*sk*0.8 + 4*d); c.lineTo(ox + u[0]*sk, oy + u[1]*sk + 4*d); c.stroke(); c.shadowBlur = 0;
  // balance zone
  const bz = 5*cmPx;
  c.strokeStyle = 'rgba(52,211,153,.8)'; c.lineWidth = 6*d;
  c.beginPath(); c.moveTo(ox - u[0]*bz, oy - u[1]*bz + 12*d); c.lineTo(ox + u[0]*bz, oy + u[1]*bz + 12*d); c.stroke();
  // normal
  c.setLineDash([4*d,4*d]); c.strokeStyle = 'rgba(163,230,53,.6)'; c.lineWidth = 1.2*d;
  c.beginPath(); c.moveTo(ox, oy); c.lineTo(ox + nrm[0]*H*0.62, oy + nrm[1]*H*0.62); c.stroke();
  c.strokeStyle = 'rgba(255,255,255,.25)'; c.beginPath(); c.moveTo(ox, oy); c.lineTo(ox, oy - H*0.62); c.stroke(); c.setLineDash([]);
  // body (thick glowing avatar)
  const limb = (a, b, w, col) => { const p = T(L[a]), q = T(L[b]); c.strokeStyle = col; c.lineWidth = w*d; c.beginPath(); c.moveTo(...p); c.lineTo(...q); c.stroke(); };
  const mid = (a,b) => [(L[a][0]+L[b][0])/2, (L[a][1]+L[b][1])/2, 1];
  c.lineCap = 'round'; c.shadowColor = '#22d3ee'; c.shadowBlur = 14*d;
  const body = f.q === 'det' ? '#e6f1ff' : '#fde68a', far = f.q === 'det' ? 'rgba(148,180,210,.6)' : 'rgba(253,230,138,.45)';
  // far-side limbs behind
  for(const [a,b] of [[12,14],[14,16],[24,26],[26,28],[28,32]]) limb(a,b,6,far);
  const sh = T(mid(11,12)), hp = T(mid(23,24));
  c.strokeStyle = body; c.lineWidth = 12*d; c.beginPath(); c.moveTo(...sh); c.lineTo(...hp); c.stroke();
  for(const [a,b] of [[11,13],[13,15],[23,25],[25,27],[27,31]]) limb(a,b,7,body);
  const hd = T(L[0]); c.fillStyle = body; c.beginPath(); c.arc(hd[0], hd[1], bp*0.06*sc, 0, 7); c.fill();
  c.shadowBlur = 0;
  // CoM trail
  const back = Math.round(S.fps*0.8);
  for(let j = Math.max(0, i - back); j < i; j++){
    const mm = S.frames[j]?.m; if(mm?.offX == null) continue;
    const px = ox + (u[0]*mm.offX + nrm[0]*mm.offY)*cmPx, py = oy + (u[1]*mm.offX + nrm[1]*mm.offY)*cmPx;
    c.fillStyle = `rgba(251,146,60,${(1 - (i-j)/back)*0.5})`; c.beginPath(); c.arc(px, py, 2.5*d, 0, 7); c.fill();
  }
  // current CoM + offset vector
  const cpx = ox + (u[0]*m.offX + nrm[0]*m.offY)*cmPx, cpy = oy + (u[1]*m.offX + nrm[1]*m.offY)*cmPx;
  const fpx = ox + u[0]*m.offX*cmPx, fpy = oy + u[1]*m.offX*cmPx;   // CoM projected on the slope
  c.setLineDash([3*d,3*d]); c.strokeStyle = 'rgba(251,146,60,.8)'; c.lineWidth = 1.2*d;
  c.beginPath(); c.moveTo(cpx, cpy); c.lineTo(fpx, fpy); c.stroke(); c.setLineDash([]);
  const ok = Math.abs(m.offX) <= 5, col = ok ? '#34d399' : Math.abs(m.offX) <= 12 ? '#fbbf24' : '#ef4444';
  c.strokeStyle = col; c.lineWidth = 3*d; c.shadowColor = col; c.shadowBlur = 10*d;
  c.beginPath(); c.moveTo(ox, oy + 12*d); c.lineTo(fpx, fpy + 12*d); c.stroke();
  c.beginPath(); c.arc(fpx, fpy + 12*d, 3.5*d, 0, 7); c.fillStyle = col; c.fill(); c.shadowBlur = 0;
  const pulse = 1 + 0.25*Math.sin(performance.now()/180);
  c.strokeStyle = '#fb923c'; c.lineWidth = 2*d; c.beginPath(); c.arc(cpx, cpy, 11*d*pulse, 0, 7); c.stroke();
  c.fillStyle = '#fb923c'; c.shadowColor = '#fb923c'; c.shadowBlur = 16*d; c.beginPath(); c.arc(cpx, cpy, 6*d, 0, 7); c.fill(); c.shadowBlur = 0;
  c.strokeStyle = '#fff'; c.lineWidth = 1*d; c.beginPath(); c.moveTo(cpx-14*d,cpy); c.lineTo(cpx+14*d,cpy); c.moveTo(cpx,cpy-14*d); c.lineTo(cpx,cpy+14*d); c.stroke();
  c.fillStyle = '#fb923c'; c.font = `700 ${11*d}px "SF Mono",Menlo,monospace`; c.textAlign = 'left'; c.fillText('COM', cpx + 15*d, cpy - 6*d);
  // fore-aft balance bar
  const bx = W - 30*d - 160*d, by = 16*d, bw = 160*d, rng = 30;
  c.fillStyle = 'rgba(5,10,16,.8)'; rr(c, bx - 10*d, by - 6*d, bw + 20*d, 82*d, 6*d); c.fill(); c.strokeStyle = '#1b2a3a'; c.lineWidth = 1; c.stroke();
  c.fillStyle = '#7f93ab'; c.font = `${10*d}px -apple-system,"PingFang SC",sans-serif`; c.textAlign = 'left'; c.fillText(tr('Back'), bx, by + 8*d); c.textAlign = 'right'; c.fillText(tr('Forward'), bx + bw, by + 8*d);
  c.textAlign = 'center'; c.fillText(tr('Fore-aft') + ' cm', bx + bw/2, by + 8*d);
  const BX = v => bx + (clamp(v, -rng, rng) + rng)/(2*rng)*bw, yb = by + 22*d;
  const grd = c.createLinearGradient(bx,0,bx+bw,0); grd.addColorStop(0,'#ef4444'); grd.addColorStop(0.35,'#fbbf24'); grd.addColorStop(0.5,'#34d399'); grd.addColorStop(0.65,'#fbbf24'); grd.addColorStop(1,'#ef4444');
  c.fillStyle = grd; c.globalAlpha = 0.35; c.fillRect(bx, yb, bw, 8*d); c.globalAlpha = 1;
  c.fillStyle = '#fff'; c.beginPath(); c.moveTo(BX(m.offX), yb - 2*d); c.lineTo(BX(m.offX) - 5*d, yb - 9*d); c.lineTo(BX(m.offX) + 5*d, yb - 9*d); c.fill();
  c.fillStyle = col; c.fillRect(BX(m.offX) - 1.5*d, yb, 3*d, 8*d);
  c.font = `700 ${16*d}px "SF Mono",Menlo,monospace`; c.fillStyle = col;
  c.fillText(`${m.offX >= 0 ? '+' : ''}${m.offX.toFixed(1)}`, bx + bw/2, yb + 30*d);
  c.font = `${10*d}px "SF Mono",Menlo,monospace`; c.fillStyle = '#9fb3c8';
  c.fillText(`${tr('CoM')} ${m.offY.toFixed(0)} cm · ${tr('Lean')} ${fx(m.leanRel)}°`, bx + bw/2, yb + 46*d);
  // bottom-left legend
  c.textAlign = 'left'; c.font = `${10*d}px -apple-system,"PingFang SC",sans-serif`; c.fillStyle = '#7f93ab';
  c.fillText(`${tr('Slope')} ${fx(slope)}° · dashed = slope normal · green = ±5 cm balance zone${f.q !== 'det' ? ' · ' + tr('Interpolated') : ''}`, 8*d, H - 8*d);
  $('#avInfo').textContent = tr(ok ? 'Balanced' : m.offX > 0 ? 'Too far forward' : 'Too far back');
}

const fx = (v, d=1) => v == null || !isFinite(v) ? '--' : v.toFixed(d);
function drawOverlay(f, live){
  const c = octx, W = overlay.width, H = overlay.height;
  c.clearRect(0,0,W,H);
  if(!S.vw) return;
  const k = W / S.vw, X = x => x*k;
  const fs = Math.max(11, W/80), lw = Math.max(1.5, W/500);
  c.lineCap = 'round'; c.lineJoin = 'round';

  // slope calibration
  if(S.slopePts.length){
    c.strokeStyle = c.fillStyle = C.slope; c.lineWidth = lw; c.setLineDash([lw*3,lw*2]);
    c.beginPath(); S.slopePts.forEach((p,j) => j ? c.lineTo(X(p.x),X(p.y)) : c.moveTo(X(p.x),X(p.y))); c.stroke(); c.setLineDash([]);
    S.slopePts.forEach(p => { c.beginPath(); c.arc(X(p.x),X(p.y),lw*2.5,0,7); c.fill(); });
  }
  // box being drawn
  if(S.drag){ const d = S.drag; brackets(c, X(Math.min(d.x0,d.x1)), X(Math.min(d.y0,d.y1)), X(Math.abs(d.x1-d.x0)), X(Math.abs(d.y1-d.y0)), C.speed, lw, fs, 'TARGET'); }
  // lock box / tracking box
  const box = live && S.liveBox ? [S.liveBox.x,S.liveBox.y,S.liveBox.w,S.liveBox.h] : f && f.box;
  const lockSt = { alpha:0.2, width:2*(devicePixelRatio || 1) };   // lock box following the skier: faint so it does not hide them
  if(box) brackets(c, X(box[0]), X(box[1]), X(box[2]), X(box[3]), f && f.q === 'det' ? C.det : C.interp, lw, fs, live ? 'TRACKING' : 'LOCK', lockSt);
  else if(S.lock && S.lock.frame === S.cur && !S.drag) brackets(c, X(S.lock.x), X(S.lock.y), X(S.lock.w), X(S.lock.h), C.speed, lw, fs, 'LOCK', lockSt);

  // manual boxes (magenta dashed)
  const ab = S.pick === 'box' || S.pickAnn ? annBoxAt(S.cur, true) : null;      // "My box" hidden except while drawing a box
  if(ab){
    c.globalAlpha = ab.exact ? 1 : 0.5; if(!ab.exact) c.setLineDash([lw*3, lw*2]);
    brackets(c, X(ab.box[0]), X(ab.box[1]), X(ab.box[2]), X(ab.box[3]), '#e879f9', lw, fs, ab.exact ? `${tr('My box')} F${S.cur}` : `${tr('My box')} ~`, { width: 2*(devicePixelRatio || 1) });
    c.setLineDash([]); c.globalAlpha = 1;
  }
  // trail
  const r = Math.round(S.fps*1.5);
  // tracking lines and dots: 1 px lines, 2 px dots (screen px), translucent
  const dpr = devicePixelRatio || 1, LN = 1*dpr, PT = 1*dpr, TA = 0.55;
  c.globalAlpha = TA; c.lineWidth = LN;
  for(let j = Math.max(1, S.cur - r); j <= S.cur; j++){
    const a = S.frames[j-1].m, b = S.frames[j].m;
    if(!a || !b || a.com[0] == null || b.com[0] == null) continue;
    c.strokeStyle = `rgba(34,211,238,${(1 - (S.cur-j)/r)*0.9})`;
    c.beginPath(); c.moveTo(X(a.com[0]),X(a.com[1])); c.lineTo(X(b.com[0]),X(b.com[1])); c.stroke();
  }
  c.globalAlpha = 1;
  if(f?.cand && $('#fShow')?.checked){        // the two detections behind the fused skeleton: MediaPipe blue, the skier's model pink
    c.lineWidth = Math.max(1, lw*0.7); c.setLineDash([lw*2, lw*1.5]);
    for(const [L, col] of [[f.cand.mp, '#38bdf8'], [f.cand.pm, '#f472b6']]){
      if(!L) continue; c.strokeStyle = col; c.globalAlpha = 0.85; c.beginPath();
      for(const [a, b] of BONES){ c.moveTo(X(L[a][0]), X(L[a][1])); c.lineTo(X(L[b][0]), X(L[b][1])); }
      c.stroke();
    }
    c.setLineDash([]); c.globalAlpha = 1;
  }
  if(S.edit?.on) return;      // in edit mode drawEditHandles draws the skeleton
  if(!f || !f.L){
    if(f && f.q !== 'pend'){ c.fillStyle = 'rgba(0,0,0,.6)'; c.fillRect(10,10,fs*9,fs*1.8); c.fillStyle = C.none; c.font = `600 ${fs}px sans-serif`; c.fillText(tr('No data this frame'), 18, 10+fs*1.25); }
    return;
  }
  const L = f.L, interp = f.q !== 'det', col = interp ? C.interp : '#ffffff';
  c.globalAlpha = TA;
  c.strokeStyle = col; c.lineWidth = LN; if(interp) c.setLineDash([LN*3, LN*3]);
  for(const [a,b] of BONES){ if(L[a][2] < .25 || L[b][2] < .25) continue; c.beginPath(); c.moveTo(X(L[a][0]),X(L[a][1])); c.lineTo(X(L[b][0]),X(L[b][1])); c.stroke(); }
  c.setLineDash([]);
  c.fillStyle = interp ? C.interp : C.det;
  for(const j of [0,11,12,13,14,15,16,23,24,25,26,27,28,31,32]){ if(L[j][2] < .25) continue; c.beginPath(); c.arc(X(L[j][0]),X(L[j][1]),PT,0,7); c.fill(); }
  const m = f.m, com = comOf(L), ank = ankOf(L), bp = m?.bp || bodyPxOf(L);
  // ski line
  let skx = 0, sky = 0;
  if(m?.ski != null){ skx = Math.cos(m.ski/DEG); sky = Math.sin(m.ski/DEG); }      // smoothed ski axis (postProcess)
  else for(const [h,t] of [[29,31],[30,32]]){ let ux = L[t][0]-L[h][0], uy = L[t][1]-L[h][1]; if(ux < 0){ ux=-ux; uy=-uy; } skx += ux; sky += uy; }
  const sl = Math.hypot(skx,sky) || 1, len = bp*0.55;
  c.strokeStyle = C.slope; c.lineWidth = LN;
  c.beginPath(); c.moveTo(X(ank[0]-skx/sl*len), X(ank[1]-sky/sl*len)); c.lineTo(X(ank[0]+skx/sl*len), X(ank[1]+sky/sl*len)); c.stroke();
  // vertical + CoM line + lean arc
  const R = bp*0.55*k;
  c.setLineDash([LN*3,LN*3]); c.strokeStyle = '#ffffff'; c.lineWidth = LN;
  c.beginPath(); c.moveTo(X(ank[0]),X(ank[1])); c.lineTo(X(ank[0]), X(ank[1]) - R*1.25); c.stroke(); c.setLineDash([]);
  c.strokeStyle = C.lean; c.lineWidth = LN;
  c.beginPath(); c.moveTo(X(ank[0]),X(ank[1])); c.lineTo(X(com[0]),X(com[1])); c.stroke();
  if(m?.lean != null){ const a0 = -Math.PI/2, a1 = a0 + m.lean/DEG; c.lineWidth = LN; c.beginPath(); c.arc(X(ank[0]),X(ank[1]),R*0.45,Math.min(a0,a1),Math.max(a0,a1)); c.stroke(); }
  c.fillStyle = C.lean;
  c.beginPath(); c.arc(X(com[0]),X(com[1]),PT,0,7); c.fill();
  c.globalAlpha = 1;
  // label
  const top = Math.min(...[0,11,12,15,16].map(j => L[j][1]))*k;
  const rows = [[tr('SPD'), m?.speed != null ? fx(m.speed)+' km/h' : '--', C.speed], [tr('SLP'), fx(m?.slope)+'°', C.slope], [tr('LEAN'), fx(m?.lean)+'°', C.lean]];
  c.font = `600 ${fs}px "SF Mono",Menlo,monospace`;
  const bw = fs*9.5, bh = fs*1.35*rows.length + fs*0.6;
  const bx = Math.min(X(com[0]) + fs*1.5, W - bw - 6), by = Math.max(6, top - bh - fs*0.4);
  c.globalAlpha = 0.8;   // floating panel translucent
  c.fillStyle = 'rgba(5,10,16,.75)'; rr(c, bx, by, bw, bh, fs*0.35); c.fill();
  c.strokeStyle = interp ? C.interp : C.det; c.lineWidth = 1; c.stroke();
  rows.forEach(([kk,vv,cc],j) => { const yy = by + fs*1.25 + j*fs*1.35; c.fillStyle = 'rgba(255,255,255,.55)'; c.fillText(kk, bx+fs*0.5, yy); c.fillStyle = cc; c.fillText(vv, bx+fs*3.3, yy); });
  if(interp){ c.fillStyle = C.interp; c.font = `600 ${fs*0.8}px sans-serif`; c.fillText(tr('Interpolated'), bx, by - fs*0.3); }
  c.globalAlpha = 1;
}
function brackets(c, x, y, w, h, col, lw, fs, label, opt){
  const l = Math.min(w,h)*0.22, a0 = c.globalAlpha;
  if(opt?.alpha != null) c.globalAlpha = a0*opt.alpha;
  c.strokeStyle = col; c.lineWidth = opt?.width ?? lw*1.4; c.shadowColor = col; c.shadowBlur = opt ? 0 : 8;
  c.beginPath();
  c.moveTo(x,y+l); c.lineTo(x,y); c.lineTo(x+l,y); c.moveTo(x+w-l,y); c.lineTo(x+w,y); c.lineTo(x+w,y+l);
  c.moveTo(x+w,y+h-l); c.lineTo(x+w,y+h); c.lineTo(x+w-l,y+h); c.moveTo(x+l,y+h); c.lineTo(x,y+h); c.lineTo(x,y+h-l);
  c.stroke(); c.shadowBlur = 0;
  c.fillStyle = col; c.font = `700 ${fs*0.75}px "SF Mono",Menlo,monospace`; c.fillText(label, x, y - fs*0.35);
  c.globalAlpha = a0;
}
function rr(c,x,y,w,h,r){ c.beginPath(); c.moveTo(x+r,y); c.arcTo(x+w,y,x+w,y+h,r); c.arcTo(x+w,y+h,x,y+h,r); c.arcTo(x,y+h,x,y,r); c.arcTo(x,y,x+w,y,r); c.closePath(); }

function ctx2(id){ const cv = $(id), c = cv.getContext('2d'); c.clearRect(0,0,cv.width,cv.height); return [c, cv.width, cv.height, devicePixelRatio || 1]; }

/* ---- Timeline ---- */
const TRACKS = [['speed','Speed',' km/h',C.speed,false],['slope','Slope',' °',C.slope,false],['lean','Lean',' °',C.lean,true],['wind','Wind',' m/s',C.wind,false]];
function buildTimeline(){
  const cv = $('#timeline'); if(!cv.width || !S.N) return;
  const W = cv.width, H = cv.height, d = devicePixelRatio || 1;
  const off = S.tlCache || (S.tlCache = document.createElement('canvas'));
  off.width = W; off.height = H; const c = off.getContext('2d'); c.clearRect(0,0,W,H);
  const padL = 70*d, padR = 8*d, qH = 8*d, gap = 6*d, th = (H - qH - gap*5)/4, iw = W - padL - padR;
  const X = i => padL + i/(Math.max(1,S.N-1))*iw;
  S.tlGeom = { padL, padR, iw, X };
  // quality bar
  const cols = { det:C.det, interp:C.interp, hold:C.interp, none:C.none, pend:'#1b2a3a' };
  const bw = Math.max(1, iw/S.N);
  for(const f of S.frames){ c.fillStyle = cols[f.q] || '#1b2a3a'; c.fillRect(X(f.i), 0, bw+0.5, qH); }
  c.fillStyle = '#7f93ab'; c.font = `${10*d}px -apple-system,sans-serif`; c.fillText(tr('Source'), 4*d, qH);
  TRACKS.forEach(([key,label,unit,col,sym], ti) => {
    const y0 = qH + gap + ti*(th+gap);
    const vals = S.frames.map(f => f.m ? f.m[key] : null);
    const vv = vals.filter(v => v != null && isFinite(v));
    let lo = vv.length ? Math.min(...vv) : 0, hi = vv.length ? Math.max(...vv) : 1;
    if(sym){ const mm = Math.max(10, Math.abs(lo), Math.abs(hi)); lo = -mm; hi = mm; } else { lo = Math.min(0, lo); hi = hi*1.1 + 0.5; }
    const Y = v => y0 + (1 - (v-lo)/(hi-lo)) * th;
    c.fillStyle = 'rgba(16,27,39,.6)'; c.fillRect(padL, y0, iw, th);
    c.fillStyle = col; c.font = `${10*d}px -apple-system,sans-serif`; c.fillText(tr(label) + unit, 4*d, y0 + 12*d);
    c.fillStyle = '#5b6f86'; c.font = `${9*d}px "SF Mono",Menlo,monospace`; c.fillText(hi.toFixed(0), 4*d, y0 + 24*d); c.fillText(lo.toFixed(0), 4*d, y0 + th);
    if(sym){ c.strokeStyle = '#2a3b4e'; c.lineWidth = 1; c.beginPath(); c.moveTo(padL, Y(0)); c.lineTo(padL+iw, Y(0)); c.stroke(); }
    const gr = c.createLinearGradient(0,y0,0,y0+th); gr.addColorStop(0, col+'55'); gr.addColorStop(1, col+'05');
    // draw by continuous segments
    let seg = [];
    const flush = () => {
      if(seg.length > 1){
        const base = sym ? Y(0) : y0 + th;
        c.beginPath(); seg.forEach(([i,v],j) => j ? c.lineTo(X(i),Y(v)) : c.moveTo(X(i),Y(v)));
        c.lineTo(X(seg[seg.length-1][0]), base); c.lineTo(X(seg[0][0]), base); c.closePath(); c.fillStyle = gr; c.fill();
        c.beginPath(); seg.forEach(([i,v],j) => j ? c.lineTo(X(i),Y(v)) : c.moveTo(X(i),Y(v)));
        c.strokeStyle = col; c.lineWidth = 1.5*d; c.stroke();
      }
      seg = [];
    };
    vals.forEach((v,i) => { if(v == null || !isFinite(v)) flush(); else seg.push([i,v]); }); flush();
    if(key === 'speed'){          // reference: the camera's own (GPS) speed; the gap between the lines is the skier pulling away / closing in
      c.save(); c.setLineDash([4*d, 3*d]); c.strokeStyle = '#94a3b8'; c.lineWidth = 1*d; c.beginPath(); let on = false;
      S.frames.forEach((f,i) => { const v = f.m?.camSpeed; if(v == null || !isFinite(v)){ on = false; return; } on ? c.lineTo(X(i), Y(v)) : c.moveTo(X(i), Y(v)); on = true; });
      c.stroke(); c.restore();
      c.fillStyle = '#94a3b8'; c.font = `${9*d}px -apple-system,sans-serif`; c.fillText('┄ ' + tr('Camera speed'), 4*d, y0 + th - 12*d);
      // your speed keyframes: white diamonds at the speed you set (double-click the track to add one)
      S.tlGeom.speedY = [y0, y0 + th];
      for(const k of S.ann.speed || []){ if(!(k.i >= 0 && k.i < S.N)) continue; const x = X(k.i), y = clamp(Y(k.kmh), y0 + 4*d, y0 + th - 4*d), r = 4.5*d;
        c.beginPath(); c.moveTo(x, y - r); c.lineTo(x + r, y); c.lineTo(x, y + r); c.lineTo(x - r, y); c.closePath();
        c.fillStyle = '#fff'; c.fill(); c.strokeStyle = C.speed; c.lineWidth = 1.5*d; c.stroke(); }
    }
  });
}
function drawTimelineHead(i){
  const cv = $('#timeline'), c = cv.getContext('2d'); c.clearRect(0,0,cv.width,cv.height);
  if(S.tlCache) c.drawImage(S.tlCache, 0, 0);
  if(!S.tlGeom) return;
  const d = devicePixelRatio || 1, x = S.tlGeom.X(i);
  c.strokeStyle = '#fff'; c.lineWidth = 1.5*d; c.shadowColor = '#22d3ee'; c.shadowBlur = 8*d;
  c.beginPath(); c.moveTo(x,0); c.lineTo(x,cv.height); c.stroke(); c.shadowBlur = 0;
  c.fillStyle = '#fff'; c.font = `${10*d}px "SF Mono",Menlo,monospace`; c.textAlign = x > cv.width - 90*d ? 'right' : 'left';
  c.fillText(` ${(i/S.fps).toFixed(2)}s `, x, cv.height - 4*d); c.textAlign = 'left';
}
$('#timeline').addEventListener('click', e => {
  if(!S.tlGeom || S.analyzing) return;
  const r = e.target.getBoundingClientRect(), d = devicePixelRatio || 1;
  const x = (e.clientX - r.left)*d, { padL, iw } = S.tlGeom;
  stepTo(Math.round((x - padL)/iw * (S.N-1)));
});
// double-click the Speed track: set the skier's speed at that frame
$('#timeline').addEventListener('dblclick', e => {
  if(!S.tlGeom?.speedY || S.analyzing) return;
  const r = e.target.getBoundingClientRect(), d = devicePixelRatio || 1, y = (e.clientY - r.top)*d, [y0, y1] = S.tlGeom.speedY;
  if(y < y0 || y > y1) return;
  const { padL, iw } = S.tlGeom; stepTo(clamp(Math.round(((e.clientX - r.left)*d - padL)/iw * (S.N-1)), 0, S.N-1)); setSpeedKey();
});

/* ---- Data table ---- */
function drawTable(i){
  const rows = [], R = 6;
  for(let j = Math.max(0, i-R); j <= Math.min(S.N-1, i+R); j++){
    const f = S.frames[j], m = f.m || {};
    rows.push(`<tr class="${j === i ? 'cur' : ''}"><td>${j}</td><td>${(j/S.fps).toFixed(3)}</td><td><span class="q ${f.q}">${tr(QNAME[f.q]) || '--'}</span></td>` +
      `<td>${fx(m.speed)}</td><td>${fx(m.camSpeed)}</td><td>${fx(m.gap)}</td><td>${fx(m.slope)}</td><td>${fx(m.lean)}</td><td>${fx(m.leanRel)}</td><td>${fx(m.offX)}</td><td>${m.turnType ? tr(m.turnType) : '--'}</td><td>${fx(m.hard,0)}</td><td>${fx(m.complex,0)}</td><td>${fx(m.wind)}</td><td>${fx(m.g,2)}</td><td>${fx(m.dist,1)}</td><td>${fx(m.bp,0)}</td></tr>`);
  }
  $('#tbody').innerHTML = rows.join('');
  $('#tblInfo').textContent = `${S.N} ${tr('frames')} · ${S.fps.toFixed(2)} fps`;
}

/* ============ Import / export ============ */
function refreshButtons(){
  const has = !!S.N, a = S.analyzing, done = S.frames.some(f => f.src && f.src !== 'pend');
  for(const id of ['#btnPlay','#btnPrev','#btnNext','#btnLock','#btnSlope']) $(id).disabled = !has || a;
  $('#btnRun').disabled = $('#btnRunFrom').disabled = $('#btnRunBox').disabled = !has || a || !S.lm;
  $('#btnStop').disabled = !a;
  $('#btnJson').disabled = $('#btnCsv').disabled = !done || a;
  for(const id of ['#fps','#step','#minFrac']) $(id).disabled = a;
}
function download(name, text, type){ const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([text], { type })); a.download = name; a.click(); }
// metadata for export (also read by ski_clips/make_final.py: "pose" = the solved skeleton per frame, "metrics" = computed values)
function buildMeta(){
  return {
    format:'ski-telemetry', version:1, createdAt:new Date().toISOString(),
    video:{ name:S.name, file:S.file, width:S.vw, height:S.vh, duration:video.duration, fps:S.fps, frames:S.N },
    settings:{ ...CFG, manualSlope:S.manualSlope, lock:S.lock }, boxFormat:'xywh',
    annotations:S.ann, ego:S.ego || undefined, tele:S.tele || undefined,
    landmarkNames:'MediaPipe Pose 33 landmarks, source-video pixel coords [x,y,visibility]',
    frames:S.frames.map(f => {
      const m = f.m ? Object.fromEntries(Object.entries(f.m).map(([k,v]) => [k, Array.isArray(v) ? v.map(x => x == null ? null : +x.toFixed(1)) : typeof v === 'number' ? +v.toFixed(3) : v ?? null])) : null;
      const pose = f.L ? f.L.map(p => [Math.round(p[0]), Math.round(p[1]), +(+p[2]).toFixed(2)]) : null;
      return { i:f.i, t:+f.t.toFixed(4), src:f.src, q:f.q, box:f.box || null, lm:f.lm || null, pose, metrics:m, ...(f.cand ? { cand:f.cand } : {}) };
    }),
    stats:{ peak:S.stats.peak, avg:S.stats.avg, radarAvg:S.stats.radarAvg },
  };
}
$('#btnJson').onclick = () => saveText(jsonName(), JSON.stringify(buildMeta()), 'application/json', '.json');
// save next to the video: granted folder → overwrite directly; else a save dialog (defaulting to the video folder and name); else a normal download
async function saveText(name, text, type, ext){
  try{
    if(S.srvVideo){
      const r = await fetch(`/api/videos/${encodeURIComponent(name)}`, { method:'PUT', headers:{ 'Content-Type':type }, body:text });
      if(r.ok){ setStatus('ok', `✓ Saved to video/${name}`); return true; }
      const err = (await r.json().catch(() => ({}))).error || `${r.status}`;
      if(r.status === 409 || r.status === 400){ setStatus('warn', `Not saved: ${err}`); alert(`Not saved: ${err}`); return false; }   // the server refused (wrong video): no fallback download either
      console.warn('server save failed', r.status, err);
    }
    if(S.vDir && await dirPerm(S.vDir, true)){
      const fh = await S.vDir.getFileHandle(name, { create:true }), w = await fh.createWritable();
      await w.write(new Blob([text], { type })); await w.close();
      setStatus('ok', `✓ Saved next to the video: ${name}`); return;
    }
    if('showSaveFilePicker' in window){
      let fh; try{ fh = await showSaveFilePicker({ suggestedName:name, startIn:S.vHandle || 'videos', id:'ski-video', types:[{ description:ext.slice(1).toUpperCase(), accept:{ [type]:[ext] } }] }); }catch(e){ if(e.name === 'AbortError') return; throw e; }
      const w = await fh.createWritable(); await w.write(new Blob([text], { type })); await w.close();
      setStatus('ok', `✓ Saved: ${fh.name}`); return;
    }
  }catch(err){ console.warn(err); }
  download(name, text, type);
}
$('#btnCsv').onclick = () => {
  const rows = [['frame','time_s','source','speed_kmh','camera_speed_kmh','gap_m','slope_deg','lean_deg','lean_vs_normal_deg','com_offset_fore_cm','com_height_cm','turn_score','turn_type','hardness','hardness_type','complexity','complexity_type','wind_ms','g','dist_m','drop_m','body_px','com_x','com_y']];
  for(const f of S.frames){ const m = f.m || {}; rows.push([f.i, f.t.toFixed(4), f.q, fx(m.speed,2), fx(m.camSpeed,2), fx(m.gap,2), fx(m.slope,2), fx(m.lean,2), fx(m.leanRel,2),
    fx(m.offX,1), fx(m.offY,1), fx(m.turn,0), m.turnType ?? '', fx(m.hard,0), m.hardType ?? '', fx(m.complex,0), m.cxType ?? '', fx(m.wind,2), fx(m.g,3), fx(m.dist,2), fx(m.drop,2), fx(m.bp,0), fx(m.com?.[0],1), fx(m.com?.[1],1)].map(x => x === '--' ? '' : x)); }
  saveText(`${S.name}.csv`, '﻿' + rows.map(r => r.join(',')).join('\n'), 'text/csv', '.csv');
};
$('#btnImport').onclick = () => SRV.on ? SRV.pickMeta() : $('#fileMeta').click();
$('#fileMeta').onchange = e => { importMeta(e.target.files[0]); e.target.value = ''; };
async function importMeta(file, opts = {}){
  if(!file) return;
  try{
    const meta = JSON.parse(await file.text());
    if(meta.format !== 'ski-telemetry') throw new Error('not metadata exported by this tool');
    if(!S.vw){ alert('Open the matching video first, then import the metadata'); return; }
    // a json from another video must never land on this one (the next export would overwrite this video's json with it).
    // Resolution alone cannot tell: videos from the same camera share it, so compare the length too.
    const mN = meta.frames?.length || 0, mD = +meta.video?.duration || mN / (meta.video?.fps || S.fps), mv = meta.video || {};
    // which video it was exported from (older files: name only, and some say just "video" → the length decides)
    const other = mv.file ? mv.file !== S.file : mv.name && mv.name !== 'video' && mv.name !== S.name;
    if(other || Math.abs(mN - S.N) > 2 || Math.abs(mD - video.duration) > 0.5){
      const why = `${file.name} is for a different video (${mv.file || (mv.name !== 'video' && mv.name) || ''} ${mD.toFixed(1)} s, ${mN} frames); the open video is ${S.file}, ${video.duration.toFixed(1)} s, ${S.N} frames`;
      if(opts.auto) setStatus('warn', `Not loaded: ${why}`); else alert(`Import refused: ${why}. Open its video first.`);
      return;
    }
    if(meta.video.width !== S.vw || meta.video.height !== S.vh) if(!confirm('The metadata resolution does not match the current video. Import anyway?')) return;
    S.fps = meta.video.fps; $('#fps').value = S.fps;
    Object.assign(CFG, meta.settings || {});
    CFG.height = SRV.height?.() || CFG.height;          // the selected skier's profile wins over the height saved in the json
    $('#ambient').value = CFG.ambient; $('#minFrac').value = CFG.minFrac; $('#step').value = CFG.step;
    S.manualSlope = meta.settings?.manualSlope ?? null; S.lock = meta.settings?.lock ?? null;
    S.N = meta.frames.length;
    const xyxy = (meta.boxFormat ?? (meta.target ? 'xyxy' : 'xywh')) === 'xyxy';
    const bx = b => !b ? undefined : xyxy ? [b[0], b[1], b[2]-b[0], b[3]-b[1]] : b;
    S.frames = meta.frames.map(f => ({ i:f.i, t:f.t, src:f.src, box:bx(f.box), lm:f.lm || undefined, bp:f.lm ? bodyPxOf(f.lm) : undefined, cand:f.cand || undefined }));
    S.ego = meta.ego || null; S.tele = meta.tele || null;
    // annotations: keep the browser auto-save if it is newer than the json (edited but not exported yet), so an older file does not overwrite it
    const local = loadAnnRec(), jt = Date.parse(meta.createdAt) || 0;
    // your annotations (the automatic 15 km/h start keyframe alone does not count)
    const spN = a => { const k = a.speed || []; return k.length === 1 && k[0].kmh === 15 ? 0 : k.length; };
    const cnt = a => a ? (a.pose?.length || 0) + (a.boxes?.length || 0) + (a.slope?.length || 0) + spN(a) + (a.fuse?.length || 0) : -1;
    // an empty auto-save (fresh browser: opening the video saves an empty record) never beats the file
    const keepLocal = opts.auto && local?.ann && cnt(local.ann) > 0 && annFits(local.ann, S.N) && (local.t ? local.t > jt + 1000 : cnt(local.ann) > cnt(meta.annotations));
    S.ann = (keepLocal ? local.ann : meta.annotations) || local?.ann || { slope:[], boxes:[] };
    if(keepLocal && local.cfg) Object.assign(CFG, local.cfg);
    legacyEn();
    if(!meta.settings?.fuse) delete CFG.fuse;
    refuse();
    if(CFG.endF == null || CFG.endF >= S.N) CFG.endF = S.N - 1;
    fillCfgUI(); saveAnn();
    postProcess(); refreshButtons(); renderAt(idxAt(video.currentTime)); refreshFuseUI();
    setStatus('ok', `${opts.auto ? `Auto-loaded ${file.name} from next to the video` : 'Metadata imported'}: ${S.N} frames · detected ${S.stats.det} · interpolated ${S.stats.interp}` +
      (keepLocal ? ' · using the newer annotations from this browser (remember to export again)' : '') + (S.ego ? ' · includes camera motion (speed calibrated)' : ' · no camera-motion data') + speedHint());
  }catch(err){ if(opts.auto) setStatus('warn', `Auto-loading ${file.name} failed: ${err.message}`); else alert('Import failed: ' + err.message); }
}

/* ============ Trail settings · annotations ============ */
const CAL = [['#cTrail','trail',String],['#cLen','runLenM',x => x === '' || !(+x > 0) ? null : +x],['#cDrop','dropM',x => x === '' ? null : +x],['#cStart','startF',Number],['#cEnd','endF',Number],
  ['#cLens','lens',String],['#cKid','kidSpeed',String],['#cCamH','camH',Number],['#cAmax','aMax',Number],['#cSlope','slopeAvg',Number],['#cSmin','slopeMin',Number],['#cSmax','slopeMax',Number],
  ['#cLean','leanMax',Number],['#cFov','hfov',Number],['#pRange','poseRange',Number]];
// files saved by the earlier Chinese UI: translate stored labels (jump types, default trail name) to English
const LEGACY = { '缺少可靠识别':'No reliable detection', '骨骼跳点':'Skeleton jump', '姿态突变':'Pose jump', '左右翻转':'L/R flip', '倾角急变':'Lean jump', '下蹲急变':'Crouch jump' };
function legacyEn(){
  if(typeof CFG.trail === 'string') CFG.trail = CFG.trail.replace('（绿道）', ' (green)');
  for(const e of S.ann?.jumps || []) if(Array.isArray(e.types)) e.types = e.types.map(t => LEGACY[t] || t);
}
/* pose rules (rules.js): switches saved with the settings; prior = typical foot shape learned by tools/pose_rules.mjs */
const RULE_UI = [['#rFeet','ruleFeet',true],['#rLegs','ruleLegs',true],['#rSide','ruleSide',false],['#rPost','rulePost',true]];
for(const [,k,d] of RULE_UI) CFG[k] ??= d;
const poseOpts = () => ({ rules: { feet: { ...DEFAULT_RULES.feet, on: !!CFG.ruleFeet }, legs: { on: !!CFG.ruleLegs },
  side: { ...DEFAULT_RULES.side, on: !!CFG.ruleSide }, post: !!CFG.rulePost }, prior: CFG.posePrior || undefined });
for(const [id,k] of RULE_UI) $(id).addEventListener('change', () => { CFG[k] = $(id).checked; annChanged(); });
$('#rPrior').addEventListener('change', async e => { const f = e.target.files[0]; if(!f) return;
  try{ const p = JSON.parse(await f.text()); if(!p.foot || !p.orient) throw new Error('not a pose prior'); CFG.posePrior = p; annChanged(`Pose prior loaded (${p.n} keyframes)`); }
  catch(err){ setStatus('warn', 'Pose prior: ' + err.message); } });
function fillCfgUI(){ for(const [id,k] of CAL) $(id).value = CFG[k] ?? ''; for(const [id,k,d] of RULE_UI) $(id).checked = CFG[k] ?? d; }
const annKey = () => `ski-ann:${S.name}`;
// annotations that point past the end of the video came from another (longer) video
const annFits = (a, N) => !a || ['slope', 'boxes', 'pose', 'speed'].every(k => !Array.isArray(a[k]) || a[k].every(e => !(e?.i >= N)));
function loadAnnRec(){ try{ return JSON.parse(localStorage.getItem(annKey()) || 'null'); }catch{ return null; } }
function loadAnn(){ const j = loadAnnRec(); if(j?.cfg) Object.assign(CFG, j.cfg); return j?.ann || null; }
function saveAnn(){ try{ const cfg = Object.fromEntries([...CAL.map(([,k]) => k), ...RULE_UI.map(([,k]) => k), 'posePrior', 'fuse'].map(k => [k, CFG[k]])); localStorage.setItem(annKey(), JSON.stringify({ ann:S.ann, cfg, t:Date.now() })); }catch{} }
function annChanged(msg){ saveAnn(); if(S.N){ postProcess(); renderAt(S.cur); } if(msg) setStatus('ok', msg); }
for(const [id,k,conv] of CAL) $(id).addEventListener('change', () => { const v = conv($(id).value); if(typeof v === 'number' && !isFinite(v)) return; CFG[k] = v; annChanged(); });
$('#bStart').onclick = () => { CFG.startF = S.cur; fillCfgUI(); annChanged(`Run start set to frame ${S.cur}`); };
$('#bEnd').onclick = () => { CFG.endF = S.cur; fillCfgUI(); annChanged(`Run end set to frame ${S.cur}`); };
$('#bKSlope').onclick = () => { const v = +$('#kSlope').value; if(!$('#kSlope').value || !isFinite(v)) { $('#kSlope').focus(); return; }
  S.ann.slope = S.ann.slope.filter(k => k.i !== S.cur); S.ann.slope.push({ i:S.cur, deg:v }); annChanged(`Frame ${S.cur} slope set to ${v}°`); };
/* Speed keyframe at the current frame: the skier's speed you know (e.g. from another GPS, a friend's watch, or by eye).
   Click the speed gauge in the telemetry panel, double-click the Speed track in the timeline, or press S. Empty = remove it. */
function setSpeedKey(){
  if(!S.N) return;
  const i = S.cur, cur = (S.ann.speed || []).find(k => k.i === i), est = S.frames[i]?.m?.speed;
  const s = prompt(`Skier speed at F${i} (${(i/S.fps).toFixed(2)} s), km/h.\n${cur ? `Keyframe here: ${cur.kmh} km/h. ` : ''}` +
    `Current estimate: ${est != null ? est.toFixed(1) : '--'} km/h. Leave empty to remove this frame's keyframe.`, cur ? cur.kmh : est != null ? Math.round(est) : '');
  if(s == null) return;
  S.ann.speed = (S.ann.speed || []).filter(k => k.i !== i);
  if(s.trim() === ''){ annChanged(cur ? `Speed keyframe at F${i} removed` : undefined); return; }
  const v = +s.replace(',', '.'); if(!isFinite(v) || v < 0 || v > 200){ alert('Enter a speed in km/h (0–200)'); return; }
  S.ann.speed.push({ i, kmh:+v.toFixed(1) }); annChanged(`Frame ${i}: skier speed set to ${+v.toFixed(1)} km/h`);
}
$('#dSpeed').addEventListener('click', setSpeedKey);
$('#dSpeed').title = 'Click: set the skier\'s speed at this frame (speed keyframe) · S';
$('#bKSpeed').onclick = () => { const v = +$('#kSpeed').value; if(!$('#kSpeed').value || !isFinite(v) || v < 0) { $('#kSpeed').focus(); return; }
  S.ann.speed = (S.ann.speed || []).filter(k => k.i !== S.cur); S.ann.speed.push({ i:S.cur, kmh:v }); annChanged(`Frame ${S.cur} speed set to ${v} km/h`); };
$('#bKBox').onclick = () => {
  if(!S.N) return;
  if(S.pickAnn){ endPick(); return; }
  if(S.pick) endPick();
  startPick('box'); S.pickAnn = true; $('#bKBox').classList.add('on');
  $('#hint').textContent = `Continuous boxing: box the skier → auto-advance ${CFG.annStep} s · press → or Shift+→ to skip if out of frame · Esc to finish`;
};
// gentle reminder (status line) when the speed is only a guess: no GPS, no slope length, no keyframe of your own
const speedHint = () => S.stats?.needLen && !(S.ann.speed || []).some(k => !(k.kmh === 15 && k.i === Math.round(CFG.startF || 0)))
  ? ' · ⚠ no GPS: speed is a guess. Set the slope length (Trail settings) or speed keyframes (click the speed gauge / press S)' : '';
// no GPS → ask for the slope length (fallback speed source: average = length / time over the run range)
function askSlopeLength(){
  const a0 = CFG.startF || 0, a1 = CFG.endF ?? S.N-1, sec = (a1 - a0)/S.fps;
  const s = prompt(`This video has no GPS speed. How long is the slope the skier covers from F${a0} to F${a1} (${sec.toFixed(0)} s)?\n` +
    `Metres, or add km / mi (e.g. 850, 1.2 km, 0.6 mi). Your speed keyframes still take priority.`, CFG.runLenM ?? '');
  if(s == null) return;
  const m = /^\s*([\d.]+)\s*(km|mi|m)?\s*$/i.exec(s); const x = m ? +m[1] * ({ km:1000, mi:1609.344 }[(m[2] || '').toLowerCase()] || 1) : NaN;
  if(s.trim() === '') CFG.runLenM = null; else if(x > 0) CFG.runLenM = Math.round(x); else { alert('Enter a length, e.g. 850 or 1.2 km'); return; }
  fillCfgUI(); annChanged();
}
$('#calKv').addEventListener('click', e => { if(e.target.closest('.setLen')){ e.preventDefault(); askSlopeLength(); } });
$('#annList').addEventListener('click', e => {
  const el = e.target.closest('span'); if(!el) return; const i = +el.dataset.i, kind = el.dataset.k;
  if(e.target.tagName === 'I'){ S.ann[kind] = S.ann[kind].filter(x => x.i !== i); annChanged(); }
  else stepTo(i);
});
function refreshAnnUI(){
  const st = S.stats || {}, N = S.N, fps = S.fps;
  const sl = S.ann.slope.slice().sort((a,b) => a.i-b.i).map(k => `<span class="s" data-k="slope" data-i="${k.i}" title="Jump to frame">⛰ F${k.i} · ${k.deg}°<i title="Delete">×</i></span>`);
  const bx = S.ann.boxes.slice().sort((a,b) => a.i-b.i).map(k => `<span class="b" data-k="boxes" data-i="${k.i}" title="Jump to frame">▣ F${k.i}<i title="Delete">×</i></span>`);
  const sk = (S.ann.speed || []).slice().sort((a,b) => a.i-b.i).map(k => `<span class="s" data-k="speed" data-i="${k.i}" title="Jump to frame">⏱ F${k.i} · ${k.kmh} km/h<i title="Delete">×</i></span>`);
  $('#annList').innerHTML = sk.concat(sl, bx).join('') || '<span style="cursor:default;color:var(--muted)">No annotations</span>';
  const ps = (S.ann.pose || []).slice().sort((a,b) => a.i-b.i).map(k => `<span class="p" data-k="pose" data-i="${k.i}" title="Jump to frame">🦴 F${k.i}${k.swap ? ' ⇄' : ''} · ${Object.keys(k.p || {}).length} pts<i title="Delete">×</i></span>`);
  $('#poseList').innerHTML = ps.join('') || '<span style="cursor:default;color:var(--muted)">No skeleton edits</span>';
  $('#poseInfo').textContent = (S.ann.pose || []).length ? `${S.ann.pose.length} edited frames` : '';
  const a0 = CFG.startF || 0, a1 = CFG.endF ?? N-1;
  const srcName = { gps:'GPS', length:'Slope length / time (no GPS)', flow:'Speed keyframes (no GPS)', model:'Speed keyframes (no GPS)' }[st.src] || '--';
  $('#calKv').innerHTML = N ? `Speed source <b>${srcName}</b> · range ${((a1-a0)/fps).toFixed(0)} s · ` +
    (st.needLen ? `<a href="#" class="setLen">⚠ no GPS: set the slope length for a better speed estimate</a> · ` : st.vAvg != null ? `length / time ${fx(st.vAvg)} km/h · ` : '') +
    `camera avg <b>${fx(st.camAvg)}</b> km/h · skier avg <b>${fx(st.avg)}</b> · skier max <b>${fx(st.peak)}</b> km/h · distance scale from camera height ×<b>${fx(st.zScale, 2)}</b> · ` +
    `distance <b>${fx(S.frames[a1]?.m?.dist, 0)}</b> m · drop <b>${fx(S.frames[a1]?.m?.drop, 0)}</b> m` : '';
  $('#calInfo').textContent = S.tele ? 'GPS + IMU telemetry loaded' : S.ego ? 'Camera flow loaded' : '';
}
/* Manual boxes: the keyframe itself / interpolated between neighbours (≤3 s apart) / held ±0.7 s around a lone keyframe */
/* Box → the skier's actual horizontal position: boxes are usually looser than the body (poles included) and the skier often sits to one side.
   Crop the box → pixels that differ strongly from the snow at the box edge are foreground (blue jacket weighted) → densest column run = body → its centroid = fx (fraction of box width) */
function fitPerson(d, W, H){
  const ring = [], m = Math.max(2, Math.round(Math.min(W,H)*0.06));
  for(let y=0;y<H;y++) for(let x=0;x<W;x++) if(x < m || x >= W-m || y < m){ const k = (y*W+x)*4; ring.push([d[k], d[k+1], d[k+2]]); }
  const md = c => { const v = ring.map(p => p[c]).sort((a,b) => a-b); return v[v.length >> 1]; };
  const bg = [md(0), md(1), md(2)], fg = new Float32Array(W*H);
  for(let i=0;i<W*H;i++){ const r = d[i*4], g = d[i*4+1], b = d[i*4+2];
    let v = Math.hypot(r-bg[0], g-bg[1], b-bg[2]) > 50 ? 1 : 0; if(v && b > r + 40 && b > g + 5 && b > bg[2] - 60) v = 2.5; fg[i] = v; }
  const col = new Float32Array(W); for(let x=0;x<W;x++){ let s = 0; for(let y=0;y<H;y++) s += fg[y*W+x]; col[x] = s; }
  const r = Math.max(1, Math.round(W*0.04));
  const cs = Array.from(col, (_, x) => { let s = 0, n = 0; for(let k=-r;k<=r;k++) if(x+k >= 0 && x+k < W){ s += col[x+k]; n++; } return s/n; });
  let xm = 0; for(let x=1;x<W;x++) if(cs[x] > cs[xm]) xm = x;
  if(cs[xm] < H*0.15) return null;
  const thr = cs[xm]*0.35; let a = xm, b = xm; while(a > 0 && cs[a-1] > thr) a--; while(b < W-1 && cs[b+1] > thr) b++;
  let sw = 0, sx = 0; for(let x=a;x<=b;x++){ sw += cs[x]; sx += cs[x]*x; }
  const fx = (sx/sw + 0.5)/W;
  return fx > 0.08 && fx < 0.92 ? fx : null;
}
function fitBoxFrom(src, box){
  try{
    const [x, y, w, h] = box, H = 96, W = Math.max(8, Math.round(w/h*H));
    const c = document.createElement('canvas'); c.width = W; c.height = H;
    const g = c.getContext('2d', { willReadFrequently:true }); g.drawImage(src, x, y, w, h, 0, 0, W, H);
    return fitPerson(g.getImageData(0, 0, W, H).data, W, H);
  }catch{ return null; }
}
// older boxes have no fx: compute it once in the background with a hidden video seeking frame by frame (saved with the annotations, not repeated)
let boxFitting = false;
async function fitMissingBoxes(){
  if(boxFitting || !video.src || !S.vw || !S.fps) return;
  const todo = (S.ann.boxes || []).filter(b => b.fx === undefined); if(!todo.length) return;
  boxFitting = true;
  const v = document.createElement('video'); v.muted = true; v.preload = 'auto'; v.src = video.src;
  try{
    await new Promise((res, rej) => { v.onloadeddata = res; v.onerror = rej; });
    let n = 0;
    for(const b of todo){
      v.currentTime = Math.min((b.i + 0.5)/S.fps, v.duration - 0.001);
      await new Promise(res => { v.onseeked = res; setTimeout(res, 4000); });
      b.fx = fitBoxFrom(v, b.box); n++;
      setStatus('', `Locating the skier inside boxes ${n}/${todo.length}…`);
    }
    annChanged(`✓ Located the skier inside ${todo.length} boxes`);
  }catch{ /* decode failed: keep the box ratio */ }
  finally{ boxFitting = false; v.removeAttribute('src'); v.load(); }
}
function annBoxAt(i, withKind){ return boxAt(S.ann?.boxes, S.fps, i, withKind); }
/* ============ Skeleton correction ============ */
const JN = {0:'Head',11:'L shoulder',12:'R shoulder',13:'L elbow',14:'R elbow',15:'L wrist',16:'R wrist',23:'L hip',24:'R hip',25:'L knee',26:'R knee',27:'L ankle',28:'R ankle',29:'L heel',30:'R heel',31:'L toe',32:'R toe'};
const HANDLES = [0,11,12,13,14,15,16,23,24,25,26,27,28,29,30,31,32];
const PGROUPS = [['Head',[0]],['Torso',[11,12,23,24]],['L arm',[13,15]],['R arm',[14,16]],['L leg',[25,27,29,31]],['R leg',[26,28,30,32]]];
const FOLLOW = {0:[1,2,3,4,5,6,7,8,9,10],15:[17,19,21],16:[18,20,22]};          // small head / hand points follow
const CHAIN = {11:[13,15],12:[14,16],13:[15],14:[16],23:[25,27,29,31],24:[26,28,30,32],25:[27,29,31],26:[28,30,32],27:[29,31],28:[30,32]};
S.edit = { on:false, sel:null, drag:null, work:null, wf:-1, pend:null };
// a frame's "pre-edit" skeleton: its own → nearest within 2 s (moved to the box) → default pose from the manual / detection box
function poseBaseAt(F, i, fps){
  if(F[i]?.L) return F[i].L.map(p => p.slice());
  const b = annBoxAt(i) || F[i]?.box;
  for(let r=1; r<=fps*2; r++) for(const j of [i-r, i+r]) if(F[j]?.L && !F[j].manual){
    const L = F[j].L; if(!b) return L.map(p => p.slice());
    const c = comOf(L), cx = b[0] + b[2]/2, cy = b[1] + b[3]*0.48; return L.map(p => [p[0]-c[0]+cx, p[1]-c[1]+cy, p[2]]);
  }
  return b ? poseTemplate(b) : null;
}
function applyPoseEdits(F, fps){
  for(const f of F) f.manual = false;
  S.ann.pose ||= [];
  const E = S.ann.pose.filter(e => F[e.i]).sort((a,b) => a.i-b.i);
  if(!E.length) return;
  const R = Math.max(1, Math.round(fps*(CFG.poseRange ?? 0.5)));
  const K = [];
  for(const e of E){
    let base = poseBaseAt(F, e.i, fps); if(!base) continue;
    if(e.swap) base = swapLR(base);
    K.push({ i:e.i, swap:!!e.swap, base, p:e.p || {}, D: base.map((q,j) => e.p?.[j] ? [e.p[j][0]-q[0], e.p[j][1]-q[1]] : [0,0]) });
  }
  if(!K.length) return;
  const out = [];
  let k = 0;
  for(let i = Math.max(0, K[0].i - R); i <= Math.min(F.length-1, K[K.length-1].i + R); i++){
    while(k < K.length && K[k].i < i) k++;
    const B = K[k], A = K[k-1];
    let D, swap, src;
    if(B && B.i === i){ D = B.D; swap = B.swap; src = B; }
    else if(A && B && B.i - A.i <= 2*R){ const t = (i-A.i)/(B.i-A.i); D = A.D.map((d,j) => [d[0] + (B.D[j][0]-d[0])*t, d[1] + (B.D[j][1]-d[1])*t]); src = t < 0.5 ? A : B; swap = src.swap; }
    else { const X = [A,B].filter(Boolean).sort((x,y) => Math.abs(x.i-i) - Math.abs(y.i-i))[0];
      if(!X || Math.abs(X.i-i) > R) continue; const w = poseW(Math.abs(X.i-i), R); D = X.D.map(d => [d[0]*w, d[1]*w]); swap = X.swap; src = X; }
    const f = F[i], own = !!f.L;
    const L0 = own ? (swap ? swapLR(f.L) : f.L) : src.base;
    out.push([i, L0.map((q,j) => [q[0] + D[j][0], q[1] + D[j][1], src.i === i && src.p[j] ? 1 : q[2]]), src.i === i, own]);
  }
  for(const [i, L, key, own] of out){ const f = F[i]; f.L = L; if(key){ f.q = 'det'; f.manual = true; } else if(!own) f.q = 'interp'; }
}
const edJ = (ent, j) => !!(ent?.mv ? ent.mv.includes(j) : ent?.p?.[j]);   // joints you moved by hand
const editEntry = (i, create) => { S.ann.pose ||= []; let e = S.ann.pose.find(x => x.i === i); if(!e && create){ e = { i, p:{}, swap:false }; S.ann.pose.push(e); } return e; };
const withFollow = js => { const s = new Set(js); for(const j of js) for(const x of FOLLOW[j] || []) s.add(x); return [...s]; };
function moveSet(j, mode){
  if(mode === 'all') return [...Array(33).keys()];
  if(mode === 'group'){ const g = PGROUPS.find(([,js]) => js.includes(j)); return withFollow(g ? g[1].concat(g[0] === 'Torso' ? [] : []) : [j]); }
  return withFollow([j, ...($('#pChain').checked ? CHAIN[j] || [] : [])]);
}
function workPose(){
  if(S.edit.work && S.edit.wf === S.cur) return S.edit.work;
  const L = S.frames[S.cur]?.L ? S.frames[S.cur].L.map(p => p.slice()) : poseBaseAt(S.frames, S.cur, S.fps);
  S.edit.work = L; S.edit.wf = S.cur; return L;
}
function commitPose(i, L, moved){
  const e = editEntry(i, true);
  for(let j=0;j<33;j++) e.p[j] = [Math.round(L[j][0]*10)/10, Math.round(L[j][1]*10)/10];
  e.mv = [...new Set([...(e.mv || []), ...moved])];
  S.edit.work = null;
  annChanged(`F${i} skeleton corrected (${e.mv.length} joints moved; the whole pose follows your edit and blends toward neighbouring keyframes)`);
}
function toggleEdit(on){
  if(!S.N) return;
  S.edit.on = on ?? !S.edit.on; S.edit.sel = null; S.edit.work = null; S.edit.drag = null;
  if(S.edit.on){ if(S.pick) endPick(); video.pause(); }
  stage.classList.toggle('edit', S.edit.on); stage.classList.remove('grab','grabbing'); $('#zwrap').classList.toggle('edit', S.edit.on);
  $('#pEdit').classList.toggle('on', S.edit.on); $('#pEdit').textContent = S.edit.on ? '✓ Editing (E to exit)' : '🦴 Edit skeleton';
  $('#hint').textContent = 'Edit skeleton: drag joints · Shift group · Alt whole · - / = scale · arrows nudge · , . frame · Esc exit';
  $('#hint').classList.toggle('show', S.edit.on);
  if(S.edit.on && !S.frames[S.cur]?.L && !poseBaseAt(S.frames, S.cur, S.fps)) setStatus('warn', 'No skeleton near this frame: box the skier with "🎯 Select target → save as box" to get a default pose to adjust');
  renderAt(S.cur);
}
function nearestHandle(L, p, kc){
  kc ??= overlay.clientWidth / S.vw; let best = null, bd = 14;
  for(const j of HANDLES){ const d = Math.hypot(L[j][0]-p.x, L[j][1]-p.y)*kc; if(d < bd){ bd = d; best = j; } }
  return best;
}
function editDown(e, p, kc, el){
  const L = workPose(); if(!L){ setStatus('warn', 'No skeleton on this frame: box the skier first'); return; }
  p ??= toVid(e); el ??= overlay; const j = nearestHandle(L, p, kc);
  if(j == null){ S.edit.sel = null; renderAt(S.cur); return; }
  S.edit.sel = j;
  S.edit.drag = { j, x:p.x, y:p.y, set:moveSet(j, e.altKey ? 'all' : e.shiftKey ? 'group' : 'one'), orig:L.map(q => q.slice()), moved:false };
  el.setPointerCapture?.(e.pointerId); stage.classList.add('grabbing'); $('#zwrap').classList.add('grabbing'); renderAt(S.cur);
}
function editMove(e, p, kc, hov){
  p ??= toVid(e); hov ??= stage; const dr = S.edit.drag;
  if(dr){ const L = workPose(), dx = p.x - dr.x, dy = p.y - dr.y;
    for(const j of dr.set) L[j] = [dr.orig[j][0] + dx, dr.orig[j][1] + dy, 1];
    dr.moved = dr.moved || Math.hypot(dx, dy) > 0.5; renderAt(S.cur); return; }
  const L = S.edit.work && S.edit.wf === S.cur ? S.edit.work : S.frames[S.cur]?.L || null;
  hov.classList.toggle('grab', !!(L && nearestHandle(L, p, kc) != null));
}
function editUp(){
  const dr = S.edit.drag; if(!dr) return; S.edit.drag = null; stage.classList.remove('grabbing'); $('#zwrap').classList.remove('grabbing');
  if(dr.moved) commitPose(S.cur, workPose(), dr.set); else renderAt(S.cur);
}
function nudge(dx, dy, mult){
  const j = S.edit.sel; if(j == null) return; const L = workPose(); if(!L) return;
  const st = +$('#pStep').value * (mult || 1), set = moveSet(j, 'one');
  for(const k of set) L[k] = [L[k][0] + dx*st, L[k][1] + dy*st, 1];
  const i = S.cur; S.edit.pend = S.edit.pend && S.edit.pend.i === i ? S.edit.pend : { i, set:new Set() };
  for(const k of set) S.edit.pend.set.add(k);
  renderAt(i);
  clearTimeout(S.edit.pt); S.edit.pt = setTimeout(() => { const pd = S.edit.pend; S.edit.pend = null; if(pd && S.edit.work && S.edit.wf === pd.i) commitPose(pd.i, S.edit.work, pd.set); }, 450);
}
// whole-skeleton scale: around the selected joint (fixed) or the hip centre, uniformly scale all joints
function flushPend(){
  const pd = S.edit?.pend; if(!pd) return; clearTimeout(S.edit.pt); S.edit.pend = null;
  if(S.edit.work && S.edit.wf === pd.i) commitPose(pd.i, S.edit.work, pd.set);
}
function scalePose(f){
  if(!S.edit.on) toggleEdit(true);
  const L = workPose(); if(!L){ setStatus('warn', 'No skeleton on this frame: box the skier first'); return; }
  const j = S.edit.sel, o = j != null ? [L[j][0], L[j][1]] : [(L[23][0]+L[24][0])/2, (L[23][1]+L[24][1])/2];
  for(let k=0;k<33;k++) L[k] = [o[0] + (L[k][0]-o[0])*f, o[1] + (L[k][1]-o[1])*f, 1];
  const i = S.cur; S.edit.pend = S.edit.pend && S.edit.pend.i === i ? S.edit.pend : { i, set:new Set() };
  for(let k=0;k<33;k++) S.edit.pend.set.add(k);
  S.edit.sc = { i, v:(S.edit.sc?.i === i ? S.edit.sc.v : 1) * f };
  setStatus('ok', `Skeleton scale ×${S.edit.sc.v.toFixed(2)} (around ${j != null ? JN[j] : 'hips'})`);
  renderAt(i);
  clearTimeout(S.edit.pt); S.edit.pt = setTimeout(() => { const pd = S.edit.pend; S.edit.pend = null; if(pd && S.edit.work && S.edit.wf === pd.i) commitPose(pd.i, S.edit.work, pd.set); }, 450);
}
function editKey(e){
  const c = e.code;
  if((c === 'Minus' || c === 'Equal' || c === 'NumpadSubtract' || c === 'NumpadAdd') && !e.metaKey && !e.ctrlKey){ e.preventDefault();
    const st = e.shiftKey ? 0.10 : 0.03; scalePose(c === 'Minus' || c === 'NumpadSubtract' ? 1/(1+st) : 1+st); return true; }
  if(c === 'Comma' || c === 'Period'){ e.preventDefault(); stepTo(S.cur + (c === 'Period' ? 1 : -1)*(e.shiftKey ? 10 : 1)); return true; }
  if(S.edit.sel != null && c.startsWith('Arrow')){ e.preventDefault();
    nudge(c === 'ArrowLeft' ? -1 : c === 'ArrowRight' ? 1 : 0, c === 'ArrowUp' ? -1 : c === 'ArrowDown' ? 1 : 0, e.shiftKey ? 3 : 1); return true; }
  if(c === 'Tab'){ e.preventDefault(); const k = HANDLES.indexOf(S.edit.sel); S.edit.sel = HANDLES[(k + (e.shiftKey ? HANDLES.length-1 : 1)) % HANDLES.length]; renderAt(S.cur); return true; }
  if(c === 'Escape'){ e.preventDefault(); if(S.edit.sel != null){ S.edit.sel = null; renderAt(S.cur); } else toggleEdit(false); return true; }
  return false;
}
function drawEditHandles(){
  if(!S.edit?.on || !S.vw) return;
  const L = S.edit.work && S.edit.wf === S.cur ? S.edit.work : S.frames[S.cur]?.L || poseBaseAt(S.frames, S.cur, S.fps); if(!L) return;
  const c = octx, k = overlay.width / S.vw, d = devicePixelRatio || 1, ent = editEntry(S.cur);
  c.save(); c.lineCap = 'round';
  const hCss = bodyPxOf(L)*k/d, hr = clamp(hCss/24, 2.2, 5);        // smaller skier → smaller joint handles, so they do not pile up
  for(const [a,b] of BONES){ c.strokeStyle = 'rgba(255,255,255,.85)'; c.lineWidth = Math.min(1.5, hr/3)*d; c.beginPath(); c.moveTo(L[a][0]*k, L[a][1]*k); c.lineTo(L[b][0]*k, L[b][1]*k); c.stroke(); }
  for(const j of HANDLES){
    const x = L[j][0]*k, y = L[j][1]*k, sel = S.edit.sel === j, ed = edJ(ent, j);
    c.beginPath(); c.arc(x, y, (sel ? hr*1.45 : hr)*d, 0, 7);
    c.fillStyle = sel ? '#e879f9' : ed ? 'rgba(232,121,249,.6)' : 'rgba(5,10,16,.55)'; c.fill();
    c.strokeStyle = j === 0 ? '#ffffff' : j % 2 ? '#22d3ee' : '#fb923c'; c.lineWidth = Math.min(1.6, hr/2.5)*d; c.stroke();
  }
  if(S.edit.sel != null){ const j = S.edit.sel, x = L[j][0]*k, y = L[j][1]*k;
    c.font = `700 ${11*d}px -apple-system,"PingFang SC",sans-serif`; const t = JN[j], w = c.measureText(t).width + 10*d;
    c.fillStyle = 'rgba(5,10,16,.85)'; rr(c, x + 9*d, y - 22*d, w, 17*d, 4*d); c.fill(); c.fillStyle = '#e879f9'; c.fillText(t, x + 14*d, y - 9*d); }
  c.restore();
}
const ang3 = (a,b,c) => { const u = [a[0]-b[0], a[1]-b[1]], v = [c[0]-b[0], c[1]-b[1]]; return Math.acos(clamp((u[0]*v[0] + u[1]*v[1])/((Math.hypot(...u)*Math.hypot(...v)) || 1), -1, 1))*DEG; };
function drawPosePanel(i){
  const btn = $('#pEdit'); if(!btn) return; btn.disabled = !S.N;
  if(!$('#pGroups').childElementCount){
    $('#pGroups').innerHTML = PGROUPS.map(([g,js]) => `<div>${g}${js.map(j => `<button data-j="${j}" class="${j === 0 ? '' : j % 2 ? 'L' : 'R'}">${JN[j]}</button>`).join('')}</div>`).join('');
  }
  const ent = editEntry(i);
  for(const b of $('#pGroups').querySelectorAll('button')){ const j = +b.dataset.j; b.classList.toggle('sel', S.edit.on && S.edit.sel === j); b.classList.toggle('ed', !!edJ(ent, j)); }
  const L = S.edit.work && S.edit.wf === i ? S.edit.work : S.frames[i]?.L;
  const j = S.edit.sel;
  $('#pSel').textContent = j != null && L ? `${JN[j]}  x ${L[j][0].toFixed(0)}  y ${L[j][1].toFixed(0)}${edJ(ent, j) ? ' · edited' : ''}` : (S.frames[i]?.manual ? 'This frame is manually edited' : 'No joint selected');
  if(!L){ $('#pAngles').textContent = ''; return; }
  const m = (a,b) => [(L[a][0]+L[b][0])/2, (L[a][1]+L[b][1])/2], sh = m(11,12), hp = m(23,24);
  const trunk = Math.atan2(sh[0]-hp[0], hp[1]-sh[1])*DEG, neck = Math.atan2(L[0][0]-sh[0], sh[1]-L[0][1])*DEG - trunk;
  const f0 = v => v.toFixed(0);
  $('#pAngles').textContent = `Torso ${f0(trunk)}° · Neck ${f0(neck)}° · Elbow L${f0(ang3(L[11],L[13],L[15]))}/R${f0(ang3(L[12],L[14],L[16]))}° · Hip L${f0(ang3(L[11],L[23],L[25]))}/R${f0(ang3(L[12],L[24],L[26]))}° · Knee L${f0(ang3(L[23],L[25],L[27]))}/R${f0(ang3(L[24],L[26],L[28]))}°`;
}
$('#pEdit').onclick = () => toggleEdit();
$('#pZoomIn').onclick = e => scalePose(1 + (e.shiftKey ? 0.10 : 0.03));
$('#pZoomOut').onclick = e => scalePose(1/(1 + (e.shiftKey ? 0.10 : 0.03)));
const wheelScale = e => { e.preventDefault(); scalePose(Math.exp(-Math.max(-60, Math.min(60, e.deltaY)) * (e.shiftKey ? 0.003 : 0.0012))); };
$('#pGroups').addEventListener('click', e => { const b = e.target.closest('button'); if(!b) return; if(!S.edit.on) toggleEdit(true); S.edit.sel = +b.dataset.j; renderAt(S.cur); });
for(const b of document.querySelectorAll('.pose .nudge button')) b.onclick = () => { if(!S.edit.on) toggleEdit(true); nudge(+b.dataset.dx, +b.dataset.dy, 1); };
$('#pSwap').onclick = () => { if(!S.N) return; const e = editEntry(S.cur, true); e.swap = !e.swap; annChanged(`F${S.cur} left/right ${e.swap ? 'swapped' : 'restored'}`); };
$('#pReset').onclick = () => { if(!S.N) return; S.ann.pose = (S.ann.pose || []).filter(e => e.i !== S.cur); S.edit.work = null; annChanged(`F${S.cur} skeleton edit cleared`); };
$('#pCopy').onclick = () => {
  if(!S.N) return; const prev = (S.ann.pose || []).filter(e => e.i < S.cur).sort((a,b) => b.i-a.i)[0];
  if(!prev){ setStatus('warn', 'No earlier edited frame'); return; }
  const P = S.frames[prev.i].L, C = S.frames[S.cur].L || poseBaseAt(S.frames, S.cur, S.fps); if(!P || !C) return;
  const hp = L => [(L[23][0]+L[24][0])/2, (L[23][1]+L[24][1])/2], a = hp(P), b = hp(C);
  const e = editEntry(S.cur, true); e.swap = false;
  for(let j=0;j<33;j++) e.p[j] = [Math.round((P[j][0]-a[0]+b[0])*10)/10, Math.round((P[j][1]-a[1]+b[1])*10)/10];
  annChanged(`F${S.cur} copied the pose from F${prev.i} (aligned at the hips)`);
};
$('#poseList').addEventListener('click', e => {
  const el = e.target.closest('span'); if(!el || el.dataset.i == null) return; const i = +el.dataset.i;
  if(e.target.tagName === 'I'){ S.ann.pose = S.ann.pose.filter(x => x.i !== i); annChanged(); } else stepTo(i);
});

/* ============ Close-up (zoomed source) ============ */
function zoomRegion(i){
  if(S.zoomR && S.zoomR.f === i && (S.edit.drag || S.edit.on)) return S.zoomR;   // view is fixed while editing the same frame: dragging / scaling the skeleton does not move the view
  const f = S.frames[i], m = f?.m, L = S.edit.work && S.edit.wf === i ? S.edit.work : f?.L || (S.edit.on ? poseBaseAt(S.frames, i, S.fps) : null);
  let cx, cy, h;
  if(L){ const xs = L.filter(p => p[2] > 0.2).map(p => p[0]), ys = L.filter(p => p[2] > 0.2).map(p => p[1]);
    cx = (Math.min(...xs) + Math.max(...xs))/2; cy = (Math.min(...ys) + Math.max(...ys))/2; h = Math.max(m?.bp || 0, bodyPxOf(L), Math.max(...ys) - Math.min(...ys)); }
  else { const b = annBoxAt(i) || f?.box; if(!b) return null; cx = b[0] + b[2]/2; cy = b[1] + b[3]/2; h = b[3]; }
  const cv = $('#zoom'), ar = cv.width / Math.max(1, cv.height), rh = Math.max(60, h*1.45*1.1), rw = rh*ar;
  return S.zoomR = { x:cx - rw/2, y:cy - rh/2, w:rw, h:rh, f:i };
}
function drawZoom(i){
  const [c,W,H,d] = ctx2('#zoom'); c.fillStyle = '#000'; c.fillRect(0,0,W,H);
  const R = zoomRegion(i);
  if(!R){ c.fillStyle = '#7f93ab'; c.font = `${12*d}px -apple-system,"PingFang SC",sans-serif`; c.textAlign = 'center'; c.fillText(tr('No skier position on this frame · box it first'), W/2, H/2); return; }
  const vw = video.videoWidth, k = vw ? vw / S.vw : 1;
  if(vw){ // clip to the frame manually; out-of-bounds stays black
    const sx0 = Math.max(0, R.x), sy0 = Math.max(0, R.y), sx1 = Math.min(S.vw, R.x + R.w), sy1 = Math.min(S.vh, R.y + R.h);
    if(sx1 > sx0 && sy1 > sy0) c.drawImage(video, sx0*k, sy0*k, (sx1-sx0)*k, (sy1-sy0)*k, (sx0-R.x)/R.w*W, (sy0-R.y)/R.h*H, (sx1-sx0)/R.w*W, (sy1-sy0)/R.h*H);
  }
  const T = (x, y) => [(x - R.x)/R.w*W, (y - R.y)/R.h*H];
  const f = S.frames[i], ed = S.edit.on;
  const L = S.edit.work && S.edit.wf === i ? S.edit.work : f?.L || (ed ? poseBaseAt(S.frames, i, S.fps) : null);
  const ab = S.pick === 'box' || S.pickAnn ? annBoxAt(i, true) : null;
  if(ab){ const [x0,y0] = T(ab.box[0], ab.box[1]), [x1,y1] = T(ab.box[0]+ab.box[2], ab.box[1]+ab.box[3]);
    c.setLineDash([4*d,3*d]); c.strokeStyle = 'rgba(232,121,249,.8)'; c.lineWidth = 2*d; c.strokeRect(x0, y0, x1-x0, y1-y0); c.setLineDash([]); }
  if(L){
    const ent = editEntry(i), hr = ed ? 6 : 2.5;
    c.lineCap = 'round';
    for(const [a,b] of BONES){ const [x0,y0] = T(L[a][0], L[a][1]), [x1,y1] = T(L[b][0], L[b][1]);
      c.strokeStyle = ed ? 'rgba(255,255,255,.9)' : f?.q === 'det' ? 'rgba(255,255,255,.6)' : 'rgba(251,191,36,.6)'; c.lineWidth = (ed ? 2 : 1.2)*d;
      c.beginPath(); c.moveTo(x0,y0); c.lineTo(x1,y1); c.stroke(); }
    for(const j of HANDLES){ const [x,y] = T(L[j][0], L[j][1]), sel = ed && S.edit.sel === j;
      c.beginPath(); c.arc(x, y, (sel ? hr*1.4 : hr)*d, 0, 7);
      c.fillStyle = sel ? '#e879f9' : edJ(ent, j) ? 'rgba(232,121,249,.65)' : ed ? 'rgba(5,10,16,.55)' : (j === 0 ? '#fff' : j % 2 ? '#22d3ee' : '#fb923c'); c.fill();
      if(ed){ c.strokeStyle = j === 0 ? '#fff' : j % 2 ? '#22d3ee' : '#fb923c'; c.lineWidth = 2*d; c.stroke(); } }
    if(ed && S.edit.sel != null){ const j = S.edit.sel, [x,y] = T(L[j][0], L[j][1]);
      c.font = `700 ${12*d}px -apple-system,"PingFang SC",sans-serif`; const t = JN[j], w = c.measureText(t).width + 12*d;
      c.fillStyle = 'rgba(5,10,16,.85)'; rr(c, x + 12*d, y - 26*d, w, 20*d, 5*d); c.fill(); c.fillStyle = '#e879f9'; c.textAlign = 'left'; c.fillText(t, x + 18*d, y - 11*d); }
  }
  // corner tag
  c.font = `600 ${10*d}px "SF Mono",Menlo,monospace`; c.textAlign = 'left';
  c.fillStyle = 'rgba(5,10,16,.7)'; rr(c, 6*d, 6*d, 150*d, 18*d, 4*d); c.fill();
  c.fillStyle = '#9fb3c8'; c.fillText(`×${(W/d / (R.w * $('#overlay').clientWidth / S.vw)).toFixed(1)} zoom · F${i}${f?.manual ? ' · manual' : ''}`, 12*d, 19*d);
  const ev = (S.events || []).find(e => i >= e.a && i <= e.b);
  if(ev){ c.fillStyle = ev.done ? 'rgba(148,163,184,.9)' : ev.sev >= 2 ? '#ef4444' : '#fb923c'; c.font = `700 ${11*d}px -apple-system,"PingFang SC",sans-serif`; c.textAlign = 'right';
    c.fillText(`${ev.done ? '✓ resolved · ' : '⚠ '}${ev.types.join(' · ')}`, W - 8*d, H - 10*d); }
  if(ed){ c.fillStyle = '#e879f9'; c.font = `${10*d}px -apple-system,"PingFang SC",sans-serif`; c.textAlign = 'left'; c.fillText('Editing: drag joints · wheel scales skeleton', 8*d, H - 10*d); }
  { const Rr = Math.max(1, Math.round(S.fps*(CFG.poseRange ?? 0.5))), ks = (S.ann.pose || []).map(e => e.i), nk = ks.length ? ks.reduce((b,k) => Math.abs(k-i) < Math.abs(b-i) ? k : b) : null;
    const txt = nk === i ? '✎ your edited frame' : nk != null && Math.abs(nk-i) < Rr ? `${Math.round(poseW(Math.abs(nk-i), Rr)*100)}% from the F${nk} edit` : null;
    if(txt){ c.font = `700 ${11*d}px -apple-system,"PingFang SC",sans-serif`; c.textAlign = 'right'; const tw = c.measureText(txt).width + 12*d;
      c.fillStyle = 'rgba(5,10,16,.75)'; rr(c, W - tw - 6*d, 6*d, tw, 20*d, 4*d); c.fill(); c.fillStyle = nk === i ? '#e879f9' : '#c4b5fd'; c.fillText(txt, W - 12*d, 20*d); } }
}
const zc = $('#zoom');
const zoomPt = e => { const r = zc.getBoundingClientRect(), R = S.zoomR; return R ? { p:{ x:R.x + (e.clientX - r.left)/r.width*R.w, y:R.y + (e.clientY - r.top)/r.height*R.h }, kc:r.width/R.w } : null; };
zc.addEventListener('pointerdown', e => { if(!S.N) return; if(!S.edit.on){ toggleEdit(true); return; } const z = zoomPt(e); if(z) editDown(e, z.p, z.kc, zc); });
zc.addEventListener('pointermove', e => { if(!S.edit.on) return; const z = zoomPt(e); if(z) editMove(e, z.p, z.kc, $('#zwrap')); });
zc.addEventListener('pointerup', () => { if(S.edit.on) editUp(); });
zc.addEventListener('wheel', e => { if(S.edit.on && S.N) wheelScale(e); }, { passive:false });
overlay.addEventListener('wheel', e => { if(S.edit.on && S.N && e.altKey) wheelScale(e); }, { passive:false });

/* ============ Sudden-change detection ============ */
// four kinds: skeleton jump (raw far from smoothed), pose jump (body shape changes too fast), L/R flip, lean / crouch jump
function detectJumps(F, fps, raw, bodyF, lean, crouch){
  const N = F.length, CJ = [0,11,12,13,14,15,16,23,24,25,26,27,28], h = Math.max(1, Math.round(fps*0.1));
  const score = new Array(N).fill(0), kinds = new Array(N).fill(null);
  const bump = (i, v, t) => { if(v > score[i]){ score[i] = v; } if(v >= 1) (kinds[i] ||= new Set()).add(t); };
  const hipC = L => [(L[23][0]+L[24][0])/2, (L[23][1]+L[24][1])/2];
  const sgn = raw.map(L => L ? Math.sign(L[24][0] - L[23][0]) : 0);
  // near your edits the raw detection was already overruled, so it is not used to judge jumps / flips
  const Rk = Math.max(1, Math.round(fps*(CFG.poseRange ?? 0.5))), near = new Uint8Array(N);
  for(const e of S.ann.pose || []) for(let i = Math.max(0, e.i - Rk); i <= Math.min(N-1, e.i + Rk); i++) near[i] = 1;
  for(let i=0;i<N;i++){
    const L = F[i].L, bp = bodyF[i] || 1; if(!L || F[i].manual) continue;
    const R0 = raw[i];
    const PI = S.poseInfo, v2 = PI && CFG.poseSolver !== 'v1';
    if(v2 && PI.dS[i] > fps*0.8 && PI.dB[i] > fps) bump(i, PI.dS[i]/(fps*0.8), 'No reliable detection');   // skeleton is all guesswork
    if(R0 && !near[i] && (!v2 || PI.acc[i])){   // a detection that matches after L/R swap also counts (the detector often reverses L/R; the solver swaps it back)
      const dev = Q => { let s = 0, n = 0; for(const j of CJ) if(Q[j][2] > 0.3){ s += Math.hypot(Q[j][0]-L[j][0], Q[j][1]-L[j][1])/bp; n++; } return n ? s/n : null; };
      const d1 = dev(R0), d2 = dev(swapLR(R0)), d = d1 == null ? d2 : d2 == null ? d1 : Math.min(d1, d2);
      if(d != null) bump(i, d/0.26, 'Skeleton jump'); }
    const P = F[i-h]?.L, Q = F[i+h]?.L;
    if(P && Q){ const cp = hipC(P), cq = hipC(Q); let s = 0;
      for(const j of CJ) s += Math.hypot((Q[j][0]-cq[0]) - (P[j][0]-cp[0]), (Q[j][1]-cq[1]) - (P[j][1]-cp[1]))/bp;
      bump(i, (s/CJ.length)/(2*h/fps)/1.6, 'Pose jump'); }
    if(R0 && sgn[i] && !near[i] && !v2){   // the new solver swaps L/R back automatically let maj = 0; for(let k = Math.max(0,i-fps); k <= Math.min(N-1,i+fps); k++) maj += sgn[k];
      if(Math.sign(maj) && Math.sign(maj) !== sgn[i] && Math.abs(R0[24][0]-R0[23][0]) > 0.06*bp) bump(i, 1.3, 'L/R flip'); }
    if(i >= h && i + h < N){ bump(i, Math.abs(lean[i+h] - lean[i-h])/12, 'Lean jump'); bump(i, Math.abs(crouch[i+h] - crouch[i-h])/35, 'Crouch jump'); }
  }
  // merge into events (gaps < 0.5 s count as one)
  const ev = []; let cur = null;
  for(let i=0;i<N;i++){
    if(score[i] >= 1){ if(cur && i - cur.b <= fps*0.5){ cur.b = i; } else { cur = { a:i, b:i, peak:i, sev:0, t:new Set(), hot:[] }; ev.push(cur); }
      cur.hot.push(i);
      if(score[i] > cur.sev){ cur.sev = score[i]; cur.peak = i; } for(const t of kinds[i] || []) cur.t.add(t); }
  }
  // return only the fixed list: location + per-frame severity; jumpStatus works out resolved status live from your edits
  return ev.filter(e => e.b - e.a >= 1 || e.sev >= 1.5).map(e => ({ a:e.a, b:e.b, peak:e.peak, sev:+e.sev.toFixed(2), types:[...e.t], hot:e.hot, hs:e.hot.map(i => +score[i].toFixed(2)) }));
}
function jumpStatus(base, fps){
  const pk = (S.ann.pose || []).map(e => e.i).sort((a,b) => a-b), R = Math.max(1, Math.round(fps*(CFG.poseRange ?? 0.5))), cov = R*0.6;
  return base.map(e => {
    const kf = pk.filter(k => k >= e.a - R && k <= e.b + R);
    const un = e.hot.map((i,k) => [i, e.hs[k]]).filter(([i]) => !kf.some(k => Math.abs(k - i) <= cov));   // sudden-change frames not yet covered by your edits
    const done = kf.length > 0 && un.length === 0, part = kf.length > 0 && !done;
    const go = kf.length ? kf.reduce((b,k) => Math.abs(k - e.peak) < Math.abs(b - e.peak) ? k : b, kf[0]) : e.peak;   // has edited frames → go back to your edit
    const todo = part ? un.reduce((b,x) => x[1] > b[1] ? x : b, un[0])[0] : go;                                         // partly resolved → the worst remaining frame
    return { ...e, go, todo, kf, done, part, left:un.length };
  });
}
function refreshJumps(){
  const E = S.events || [], el = $('#jmpList'); if(!el) return;
  const left = E.filter(e => !e.done).length, part = E.filter(e => e.part).length;
  $('#jmpInfo').textContent = E.length ? `${E.length} total · resolved ${E.length - left} · partial ${part} · unresolved ${left - part} (red = severe, ◐ = long span, needs one more edit)` : 'None found';
  el.innerHTML = E.map((e,k) => `<span class="j${e.sev >= 2 ? ' hi' : ''}${e.done ? ' ok' : ''}${e.part ? ' pt' : ''}" data-k="${k}" title="F${e.a}–F${e.b} · severity ${e.sev.toFixed(1)}${e.kf.length ? ' · your edits ' + e.kf.map(x => 'F' + x).join(' ') : ''}">${e.done ? '✓' : e.part ? '◐' : '⚠'} ${fmtT(e.go)} ${e.types.join('·')}</span>`).join('');
}
function jumpEvent(dir, onlyTodo){
  const all = S.events || []; const list = onlyTodo ? all.filter(e => !e.done) : all;
  if(!list.length){ setStatus('ok', onlyTodo ? 'All sudden changes resolved ✓' : 'No sudden changes detected'); return; }
  const inE = all.find(e => S.cur >= e.a - 15 && S.cur <= e.b + 15 && (e.kf.includes(S.cur) || (S.cur >= e.a && S.cur <= e.b)));
  if(onlyTodo && dir > 0 && inE?.part && inE.todo !== S.cur){ goToEvent(inE, true); return; }   // current one not finished → finish it first
  const t = dir > 0 ? list.find(e => e.a > (inE ? inE.b : S.cur)) || list[0] : [...list].reverse().find(e => e.b < (inE ? inE.a : S.cur)) || list[list.length-1];
  goToEvent(t, onlyTodo);
}
function goToEvent(t, todo){
  const f = todo ? t.todo : t.go; goFrame(f); if(!S.edit.on) toggleEdit(true);
  for(const s of $('#jmpList').querySelectorAll('span')) s.classList.toggle('cur', (S.events || [])[+s.dataset.k] === t);
  setStatus('ok', t.part && todo ? `Partly resolved: this span is long (F${t.a}–F${t.b}); jumped to uncovered F${f}, edit this frame too`
    : t.kf.length ? `Back to your edit F${f} (span F${t.a}–F${t.b}${t.part ? ', some frames still uncovered, press J' : ', resolved'})`
    : `Sudden change ${fmtT(t.a)}–${fmtT(t.b)} (F${t.a}–F${t.b}) · ${t.types.join(', ')} · drag the joints to the right place in the close-up; your edit wins`);
}
$('#jPrev').onclick = () => jumpEvent(-1);
$('#jNext').onclick = () => jumpEvent(1);
$('#jTodo').onclick = () => jumpEvent(1, true);
$('#jRedo').onclick = () => { if(!S.N) return; S.ann.jumps = null; annChanged(`Re-detected from current data: ${(S.events || []).length}`); setStatus('ok', `Re-detected from current data: ${S.events.length} sudden changes`); };
$('#jmpList').addEventListener('click', e => { const el = e.target.closest('span'); if(!el || el.dataset.k == null) return; goToEvent(S.events[+el.dataset.k]); });

/* ============ Scrubber (quick navigation) ============ */
const fmtT = i => { const t = i/S.fps, m = Math.floor(t/60); return `${String(m).padStart(2,'0')}:${(t - m*60).toFixed(1).padStart(4,'0')}`; };
// gaps: no raw landmarks for ≥ 1 s in a row (where manual boxes help most)
function gapRuns(){
  const F = S.frames, out = []; let a = -1;
  for(let i=0;i<=F.length;i++){
    const bad = i < F.length && F[i].src !== 'pend' && (!F[i].lm || F[i].src === 'none');
    if(bad && a < 0) a = i;
    if(!bad && a >= 0){ if(i - a >= S.fps) out.push([a, i-1]); a = -1; }
  }
  // each box covers ±1 s; a gap counts as done at ≥ 90% coverage
  const bx = (S.ann?.boxes || []).map(b => b.i), r = S.fps*1.0;
  return out.map(([a,b]) => { let c = 0; for(let i=a;i<=b;i++) if(bx.some(j => Math.abs(j-i) <= r)) c++;
    const cov = c/(b-a+1), n = bx.filter(j => j >= a - r && j <= b + r).length; return { a, b, cov, n, done: cov >= 0.9 }; });
}
function drawScrub(){
  const cv = $('#scrubBg'); if(!cv || !cv.width) return;
  const c = cv.getContext('2d'), W = cv.width, H = cv.height, N = S.N, d = devicePixelRatio || 1;
  c.fillStyle = '#0b121b'; c.fillRect(0,0,W,H);
  const R = $('#scrubR'); R.max = Math.max(0, N-1); R.disabled = !N;
  for(const id of ['#gapPrev','#gapNext','#gapTodo']) $(id).disabled = !N;
  if(!N) return;
  const qy = H*0.3, qh = H*0.4;
  for(let x=0;x<W;x++){
    const i0 = Math.floor(x/W*N), i1 = Math.max(i0+1, Math.floor((x+1)/W*N)); let det = 0, sm = 0, no = 0;
    for(let i=i0;i<i1;i++){ const f = S.frames[i]; if(!f || f.src === 'pend') continue; if(f.lm && f.src === 'det') det++; else if(f.lm && f.src === 'small') sm++; else no++; }
    const n = det + sm + no; if(!n) continue;
    c.fillStyle = no/n > 0.5 ? 'rgba(239,68,68,.85)' : sm/n > 0.5 ? 'rgba(251,191,36,.7)' : 'rgba(34,211,238,.55)';
    c.fillRect(x, qy, 1, qh);
  }
  // dim gaps already annotated
  for(const b of S.ann?.boxes || []){ const x0 = (b.i - S.fps)/N*W, x1 = (b.i + S.fps)/N*W; c.fillStyle = 'rgba(11,18,27,.6)'; c.fillRect(x0, qy, Math.max(1, x1-x0), qh); }
  // dim outside the run range
  const a0 = CFG.startF || 0, a1 = CFG.endF ?? N-1;
  c.fillStyle = 'rgba(0,0,0,.55)'; c.fillRect(0, 0, a0/N*W, H); c.fillRect((a1+1)/N*W, 0, W, H);
  // annotations: boxes (magenta, top), slope keyframes (green, bottom)
  for(const b of S.ann?.boxes || []){ c.fillStyle = '#e879f9'; c.fillRect(Math.round(b.i/N*W) - d, 0, 2*d, qy); }
  for(const ev of S.events || []){ c.fillStyle = ev.done ? 'rgba(148,163,184,.6)' : ev.part ? '#fde68a' : ev.sev >= 2 ? '#ef4444' : '#fb923c'; const x0 = ev.a/N*W; c.fillRect(x0, H - 4*d, Math.max(2*d, (ev.b-ev.a+1)/N*W), 4*d); }
  for(const k of S.ann?.pose || []){ c.fillStyle = 'rgba(255,255,255,.85)'; c.fillRect(Math.round(k.i/N*W) - d/2, 0, d, H); }
  for(const k of S.ann?.slope || []){ c.fillStyle = '#a3e635'; c.fillRect(Math.round(k.i/N*W) - d, qy + qh, 2*d, H - qy - qh); }
  // minute ticks
  c.fillStyle = 'rgba(255,255,255,.35)'; c.font = `${8*d}px "SF Mono",Menlo,monospace`; c.textAlign = 'left';
  for(let t=60; t < N/S.fps; t+=60){ const x = t*S.fps/N*W; c.fillRect(x, 0, 1, H); c.fillText(`${t/60}:00`, x + 2*d, 8*d); }
  const g = gapRuns(), left = g.filter(x => !x.done).length;
  $('#gapInfo').textContent = g.length ? `${g.length} gaps · done ${g.length - left} · todo ${left}` : '';
}
let scrubbing = false;
function syncScrub(i){
  if(!scrubbing) $('#scrubR').value = i;
  $('#scrubT').textContent = `${fmtT(i)} · F ${i} / ${S.N-1}`;
}
$('#scrubR').addEventListener('input', e => {
  if(!S.N || S.analyzing) return;
  scrubbing = true; video.pause();
  const i = +e.target.value; video.currentTime = (i + 0.5)/S.fps; renderAt(i);
});
$('#scrubR').addEventListener('change', e => { scrubbing = false; e.target.blur(); if(S.N) stepTo(+e.target.value); });
document.addEventListener('click', e => { const b = e.target.closest('button'); if(b) b.blur(); });   // drop focus after clicking a button so Space / arrows do not re-trigger it
$('#scrubR').addEventListener('mousemove', e => {
  if(!S.N) return; const r = e.currentTarget.getBoundingClientRect(), i = Math.round(clamp((e.clientX - r.left)/r.width, 0, 1)*(S.N-1));
  const f = S.frames[i]; $('#scrubH').textContent = `→ ${fmtT(i)} · F${i}${f && (!f.lm || f.src === 'none') ? ' · no data' : ''}`;
});
$('#scrubR').addEventListener('mouseleave', () => $('#scrubH').textContent = '');
const gapStatus = t => setStatus('ok', `Gap ${fmtT(t.a)}–${fmtT(t.b)} (F${t.a}–F${t.b}) · ${t.n} boxes · ${Math.round(t.cov*100)}% covered${t.done ? ' ✓' : ''}`);
const goFrame = j => { renderAt(j); stepTo(j).catch(() => {}); };
function jumpGap(dir, onlyTodo){
  const all = gapRuns(); if(!all.length) return;
  const list = onlyTodo ? all.filter(x => !x.done) : all;
  if(!list.length){ setStatus('ok', 'All gaps annotated ✓'); return; }
  const inGap = all.find(x => S.cur >= x.a && S.cur <= x.b);
  const t = dir > 0 ? list.find(x => x.a > (inGap ? inGap.b : S.cur)) || list[0]
                    : [...list].reverse().find(x => x.b < (inGap ? inGap.a : S.cur)) || list[list.length-1];
  // unfinished gap: land on the first uncovered spot
  let j = t.a + Math.round(S.fps*0.3);
  const bx = (S.ann?.boxes || []).map(b => b.i);
  for(let i = t.a; i <= t.b; i++) if(!bx.some(k => Math.abs(k-i) <= S.fps)){ j = i; break; }
  goFrame(Math.min(t.b, j)); gapStatus(t);
}
$('#gapPrev').onclick = () => jumpGap(-1);
$('#gapNext').onclick = () => jumpGap(1);
$('#gapTodo').onclick = () => jumpGap(1, true);

fillCfgUI();
resize(); refreshButtons();
$('#btnDash').onclick = () => { const on = $('#dash').classList.toggle('hide'); $('#btnDash').classList.toggle('on', !on); };
$('#lang').innerHTML = LANGS.map(([k,n]) => `<option value="${k}"${k === LANG ? ' selected' : ''}>${n}</option>`).join('');
$('#lang').onchange = e => { LANG = e.target.value; try{ localStorage.setItem('ski-lang', LANG); }catch{} applyLang(); if(S.N) renderAt(S.cur); };
applyLang();
$('#btnFull').onclick = () => document.fullscreenElement ? document.exitFullscreen() : sw.requestFullscreen?.();
document.addEventListener('fullscreenchange', () => { $('#btnFull').textContent = document.fullscreenElement ? '⛶ Exit fullscreen' : '⛶ Fullscreen'; setTimeout(resize, 50); });
document.addEventListener('keydown', e => { if(e.target.closest?.('input,select,textarea') || document.querySelector('dialog[open]')) return; if(e.key === 'd' || e.key === 'D') $('#btnDash').click(); if((e.key === 'e' || e.key === 'E') && !e.metaKey && !e.ctrlKey) $('#pEdit').click(); if((e.key === 'j' || e.key === 'J') && !e.metaKey && !e.ctrlKey) (e.shiftKey ? $('#jPrev') : $('#jTodo')).click(); if(e.key === 'f' || e.key === 'F') $('#btnFull').click(); if((e.key === 's' || e.key === 'S') && !e.metaKey && !e.ctrlKey) setSpeedKey(); });
window.SKI = { S, CFG, postProcess, renderAt, resize, fitPerson, buildMeta };   // for debugging

/* ============ Skier profiles · video/ folder · personal training (people.js, needs npm start) ============ */
initPeople({ S, CFG, video, setStatus, importMeta, openServerVideo, openFile, goFrame, onCfg, refreshFuseUI, saveMeta: () => saveText(jsonName(), JSON.stringify(buildMeta()), 'application/json', '.json') });

/* ============ Fusion fine-tuning (only shown when frames carry both detections) ============ */
function refreshFuseUI(){
  const has = S.frames.some(f => f.cand), P = fuseParams();
  $('#fuseRow').hidden = $('#fuseRow2').hidden = !has;
  if(!has) return;
  $('#fBias').value = P.bias; $('#fBiasV').textContent = `${Math.round((1 - P.bias)*100)} : ${Math.round(P.bias*100)}`;
  $('#fAgree').value = P.agree;
  $('#fWho').textContent = PM.name || 'skier model';
  $('#fDef').disabled = !CFG.fuse;
  const n = { both:0, mp:0, pm:0 }; for(const f of S.frames) if(f.cand && f.fu) n[f.fu]++;
  $('#fInfo').textContent = `${n.both} frames fused · ${n.mp} MediaPipe only · ${n.pm} skier model only · ${(S.ann?.fuse || []).length} overrides` +
    (CFG.fuse ? ' · your settings' : PM.fusion ? ' · tuned on this skier\'s held-out keyframes' : ' · default settings');
  fuseFrameInfo();
}
function fuseFrameInfo(){
  const f = S.frames[S.cur], o = (S.ann?.fuse || []).find(o => Math.abs(o.i - S.cur) <= (o.r || 0));
  const lab = { both:'fused', mp:'MediaPipe', pm:'skier model' };
  $('#fCur').textContent = !f?.cand ? `F${S.cur}: no candidates` : `F${S.cur}: ${o ? `forced ${o.use === 'mp' ? 'MediaPipe' : 'skier model'} (F${o.i}±${o.r})` : lab[f.fu] || '--'}` +
    (f.ag != null ? ` · disagreement ${(f.ag*100).toFixed(0)} % torso` : '');
  for(const [id, u] of [['#fAuto', null], ['#fMp', 'mp'], ['#fPm', 'pm']]) $(id).classList.toggle('on', (o?.use || null) === u);
}
function fuseChanged(){ refuse(); saveAnn(); postProcess(); renderAt(S.cur); refreshFuseUI(); }
$('#fBias').addEventListener('input', () => { CFG.fuse = { ...(CFG.fuse || {}), bias:+$('#fBias').value }; fuseChanged(); });
$('#fAgree').addEventListener('change', () => { const v = +$('#fAgree').value; if(v > 0){ CFG.fuse = { ...(CFG.fuse || {}), agree:v }; fuseChanged(); } });
$('#fDef').onclick = () => { delete CFG.fuse; fuseChanged(); };
$('#fShow').onchange = () => renderAt(S.cur);
function setOverride(use){
  if(!S.N) return;
  const r = Math.max(0, Math.round(S.fps * (CFG.poseRange ?? 0.5)));
  S.ann.fuse = (S.ann.fuse || []).filter(o => Math.abs(o.i - S.cur) > (o.r || 0));
  if(use) S.ann.fuse.push({ i:S.cur, use, r });
  fuseChanged();
}
$('#fAuto').onclick = () => setOverride(null);
$('#fMp').onclick = () => setOverride('mp');
$('#fPm').onclick = () => setOverride('pm');
video.addEventListener('seeked', () => { if(!$('#fuseRow2').hidden) fuseFrameInfo(); });
