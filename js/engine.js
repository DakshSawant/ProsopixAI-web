// ProsopixAI engine: SCRFD face detection + ArcFace embeddings on ONNX Runtime Web.
// Pure functions work on { data: RGBA bytes, width, height } so they run in the browser and in Node tests.
export const DET_SIZE = 640;
const STRIDES = [8, 16, 32];
const ARC = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];

export function resizeBilinear(img, nw, nh) {
  const { data, width: w, height: h } = img, out = new Uint8ClampedArray(nw * nh * 4);
  const sx = w / nw, sy = h / nh;
  for (let y = 0; y < nh; y++) {
    const fy = Math.max(0, (y + 0.5) * sy - 0.5), y0 = Math.min(h - 1, fy | 0), y1 = Math.min(h - 1, y0 + 1), wy = fy - y0;
    for (let x = 0; x < nw; x++) {
      const fx = Math.max(0, (x + 0.5) * sx - 0.5), x0 = Math.min(w - 1, fx | 0), x1 = Math.min(w - 1, x0 + 1), wx = fx - x0;
      for (let c = 0; c < 3; c++) {
        const a = data[(y0 * w + x0) * 4 + c], b = data[(y0 * w + x1) * 4 + c];
        const d = data[(y1 * w + x0) * 4 + c], e = data[(y1 * w + x1) * 4 + c];
        out[(y * nw + x) * 4 + c] = (a * (1 - wx) + b * wx) * (1 - wy) + (d * (1 - wx) + e * wx) * wy + 0.5;
      }
      out[(y * nw + x) * 4 + 3] = 255;
    }
  }
  return { data: out, width: nw, height: nh };
}

function nms(dets, thr) {
  dets.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const d of dets) {
    let ok = true;
    for (const k of keep) {
      const iw = Math.min(d.box[2], k.box[2]) - Math.max(d.box[0], k.box[0]) + 1;
      const ih = Math.min(d.box[3], k.box[3]) - Math.max(d.box[1], k.box[1]) + 1;
      if (iw <= 0 || ih <= 0) continue;
      const inter = iw * ih, ad = (d.box[2] - d.box[0] + 1) * (d.box[3] - d.box[1] + 1), ak = (k.box[2] - k.box[0] + 1) * (k.box[3] - k.box[1] + 1);
      if (inter / (ad + ak - inter) > thr) { ok = false; break; }
    }
    if (ok) keep.push(d);
  }
  return keep;
}

// Least-squares similarity transform (no reflection) mapping src points onto dst points.
function similarity(src, dst) {
  const n = src.length; let msx = 0, msy = 0, mdx = 0, mdy = 0;
  for (let i = 0; i < n; i++) { msx += src[i][0]; msy += src[i][1]; mdx += dst[i][0]; mdy += dst[i][1]; }
  msx /= n; msy /= n; mdx /= n; mdy /= n;
  let num1 = 0, num2 = 0, den = 0;
  for (let i = 0; i < n; i++) {
    const sx = src[i][0] - msx, sy = src[i][1] - msy, dx = dst[i][0] - mdx, dy = dst[i][1] - mdy;
    num1 += sx * dx + sy * dy; num2 += sx * dy - sy * dx; den += sx * sx + sy * sy;
  }
  const a = num1 / den, b = num2 / den;
  return { a, b, tx: mdx - (a * msx - b * msy), ty: mdy - (b * msx + a * msy) };
}

export function alignFace(img, kps) {
  const { a, b, tx, ty } = similarity(kps, ARC), det = a * a + b * b, S = 112;
  const { data, width: w, height: h } = img, out = new Float32Array(3 * S * S);
  const px = (xx, yy, c) => (xx < 0 || yy < 0 || xx >= w || yy >= h) ? 0 : data[(yy * w + xx) * 4 + c];
  for (let v = 0; v < S; v++) for (let u = 0; u < S; u++) {
    const x = (a * (u - tx) + b * (v - ty)) / det, y = (-b * (u - tx) + a * (v - ty)) / det;
    const x0 = Math.floor(x), y0 = Math.floor(y), wx = x - x0, wy = y - y0;
    for (let c = 0; c < 3; c++) {
      const val = (px(x0, y0, c) * (1 - wx) + px(x0 + 1, y0, c) * wx) * (1 - wy) + (px(x0, y0 + 1, c) * (1 - wx) + px(x0 + 1, y0 + 1, c) * wx) * wy;
      out[c * S * S + v * S + u] = (val - 127.5) / 127.5;
    }
  }
  return out;
}

export class Engine {
  constructor(ort) { this.ort = ort; this.provider = "wasm"; }

  async load(base, onStatus = () => {}) {
    const ort = this.ort;
    for (const eps of [["webgpu", "wasm"], ["wasm"]]) {
      try {
        const opt = { executionProviders: eps, graphOptimizationLevel: "all" };
        onStatus("Loading face model…");
        this.det = await ort.InferenceSession.create(base + "det_500m.onnx", opt);
        this.rec = await ort.InferenceSession.create(base + "w600k_mbf.onnx", opt);
        const probe = new ort.Tensor("float32", new Float32Array(3 * DET_SIZE * DET_SIZE), [1, 3, DET_SIZE, DET_SIZE]);
        await this.det.run({ [this.det.inputNames[0]]: probe });
        this.provider = eps[0];
        return this.provider;
      } catch (e) { console.warn("provider failed", eps, e); }
    }
    throw new Error("Could not start the face model");
  }

  async detect(img, thresh = 0.5) {
    const ort = this.ort, S = DET_SIZE, ratio = img.height / img.width;
    const nh = ratio > 1 ? S : Math.floor(S * ratio), nw = ratio > 1 ? Math.floor(S / ratio) : S;
    const scale = nh / img.height, r = resizeBilinear(img, nw, nh);
    const blob = new Float32Array(3 * S * S).fill(-127.5 / 128);
    for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) for (let c = 0; c < 3; c++)
      blob[c * S * S + y * S + x] = (r.data[(y * nw + x) * 4 + c] - 127.5) / 128;
    const out = await this.det.run({ [this.det.inputNames[0]]: new ort.Tensor("float32", blob, [1, 3, S, S]) });
    const names = this.det.outputNames, dets = [];
    STRIDES.forEach((stride, i) => {
      const sc = out[names[i]].data, bb = out[names[i + 3]].data, kp = out[names[i + 6]].data, gw = S / stride;
      for (let idx = 0; idx < sc.length; idx++) {
        if (sc[idx] < thresh) continue;
        const cell = idx >> 1, cx = (cell % gw) * stride, cy = Math.floor(cell / gw) * stride;
        const box = [(cx - bb[idx * 4] * stride) / scale, (cy - bb[idx * 4 + 1] * stride) / scale,
                     (cx + bb[idx * 4 + 2] * stride) / scale, (cy + bb[idx * 4 + 3] * stride) / scale];
        const kps = [];
        for (let k = 0; k < 5; k++) kps.push([(cx + kp[idx * 10 + k * 2] * stride) / scale, (cy + kp[idx * 10 + k * 2 + 1] * stride) / scale]);
        dets.push({ box, kps, score: sc[idx] });
      }
    });
    return nms(dets, 0.4);
  }

  async embed(img, kps) {
    const input = alignFace(img, kps);
    const out = await this.rec.run({ [this.rec.inputNames[0]]: new this.ort.Tensor("float32", input, [1, 3, 112, 112]) });
    const e = Float32Array.from(out[this.rec.outputNames[0]].data);
    let n = 0; for (const v of e) n += v * v; n = Math.sqrt(n) || 1;
    for (let i = 0; i < e.length; i++) e[i] /= n;
    return e;
  }

  async analyze(img) {
    const faces = await this.detect(img);
    for (const f of faces) f.emb = await this.embed(img, f.kps);
    return faces;
  }
}

export const area = (f) => Math.max(0, f.box[2] - f.box[0]) * Math.max(0, f.box[3] - f.box[1]);
export function meanEmbedding(list) {
  const m = new Float32Array(list[0].length);
  for (const e of list) for (let i = 0; i < m.length; i++) m[i] += e[i] / list.length;
  let n = 0; for (const v of m) n += v * v; n = Math.sqrt(n) || 1;
  return m.map((v) => v / n);
}
export function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
