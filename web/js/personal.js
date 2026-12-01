/* The selected skier's own skeleton model (record/<name>/training/model.onnx, YOLO11-pose with the 33 MediaPipe landmarks),
   run in the page with onnxruntime-web (WebGPU when available, otherwise WebAssembly).
   Crops and decoding match pipeline/train_person.py's evaluation (class Personal there), so the page sees what was measured:
   the crop is a square of PAD × the skier's landmark box (the tracked box already carries +12 %), resized to the model's size. */
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
const BOX_PAD = 1.24;          // tracked box = landmark box + 12 % on each side (lmBox in app.js)
let ortP = null;
const loadOrt = () => ortP ||= import(ORT + 'ort.webgpu.min.mjs').then(ort => { ort.env.wasm.wasmPaths = ORT; return ort; });

export const PM = {
  name:null, ready:false, loading:null, size:256, pad:1.25, ep:'', sess:null, ort:null, fusion:null,
  canvas:null, ctx:null,

  // load (or switch to) a skier's model; null unloads it → Analyze all uses MediaPipe only
  async use(person){
    if(!person?.training?.hasOnnx){ this.unload(); return false; }
    if(this.name === person.name && (this.ready || this.loading)) return this.loading || true;
    this.unload(); this.name = person.name;
    this.size = person.training.imgsz || 256; this.pad = person.training.pad || 1.25; this.fusion = person.training.fusion || null;
    this.loading = (async () => {
      const ort = this.ort = await loadOrt();
      const url = `/api/people/${encodeURIComponent(person.name)}/model.onnx`;
      let sess = null, ep = '';
      for(const e of ['webgpu', 'wasm']){
        try{ sess = await ort.InferenceSession.create(url, { executionProviders:[e], graphOptimizationLevel:'all' }); ep = e; break; }catch(err){ console.warn(`skier model on ${e} failed`, err); }
      }
      if(!sess || this.name !== person.name) return false;
      this.sess = sess; this.ep = ep; this.ready = true;
      this.canvas = document.createElement('canvas'); this.canvas.width = this.canvas.height = this.size;
      this.ctx = this.canvas.getContext('2d', { willReadFrequently:true });
      return true;
    })().catch(e => { console.warn(e); return false; }).finally(() => { this.loading = null; });
    return this.loading;
  },
  unload(){ this.sess?.release?.(); Object.assign(this, { name:null, ready:false, sess:null, fusion:null, loading:null }); },

  /* box: the tracked / guide box {x,y,w,h} in source px. → { lm:33×[x,y,conf], score } or null */
  async detect(src, box, vw, vh){
    if(!this.ready || !box) return null;
    const S = this.size, side = Math.max(Math.max(box.w, box.h) * this.pad / BOX_PAD, 64);
    const sx = box.x + box.w/2 - side/2, sy = box.y + box.h/2 - side/2, c = this.ctx;
    c.fillStyle = '#000'; c.fillRect(0, 0, S, S);
    const x0 = Math.max(0, sx), y0 = Math.max(0, sy), x1 = Math.min(vw, sx + side), y1 = Math.min(vh, sy + side);
    if(x1 <= x0 || y1 <= y0) return null;
    const k = S / side;
    c.imageSmoothingQuality = 'high';
    c.drawImage(src, x0, y0, x1 - x0, y1 - y0, (x0 - sx)*k, (y0 - sy)*k, (x1 - x0)*k, (y1 - y0)*k);
    const px = c.getImageData(0, 0, S, S).data, n = S*S, inp = new Float32Array(3*n);
    for(let i = 0; i < n; i++){ inp[i] = px[4*i] / 255; inp[n + i] = px[4*i + 1] / 255; inp[2*n + i] = px[4*i + 2] / 255; }
    const feeds = { [this.sess.inputNames[0]]:new this.ort.Tensor('float32', inp, [1, 3, S, S]) };
    const out = (await this.sess.run(feeds))[this.sess.outputNames[0]];
    const [, C, A] = out.dims, d = out.data;          // (1, 4 + 1 + 33·3, anchors)
    let j = 0, best = -1; for(let a = 0; a < A; a++) if(d[4*A + a] > best){ best = d[4*A + a]; j = a; }
    if(best < 0.25 || C < 5 + 99) return null;
    const lm = Array.from({ length:33 }, (_, q) => [
      +(sx + d[(5 + 3*q)*A + j] / k).toFixed(1), +(sy + d[(6 + 3*q)*A + j] / k).toFixed(1), +d[(7 + 3*q)*A + j].toFixed(3)]);
    return { lm, score:best };
  },
};
