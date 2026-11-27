/* ============================================================
 * DiffusionLab — REAL diffusion training engine (Web Worker)
 * ------------------------------------------------------------
 * A toy-scale but fully real pixel-space DDPM:
 *   - U-Net with GroupNorm + SiLU + Conv2d, optional multi-head
 *     self-attention, sinusoidal time embeddings
 *   - hand-written reverse-mode autodiff over a layer DAG
 *   - im2col + GEMM convolutions on Float32Arrays
 *   - AdamW / Adam / SGD, global grad-norm clipping, weight EMA
 *   - real DDPM / DDIM samplers
 *   - procedural synthetic shape dataset generator
 *   - pooled-pixel Fréchet distance, diversity, nearest-neighbour
 * No frameworks, no imports — plain JS, trained on your CPU.
 * ============================================================ */
"use strict";

/* ---------------- utilities ---------------- */

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(rng) {
  let u1 = rng();
  while (u1 < 1e-12) u1 = rng();
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function sigmoid(x) {
  if (x > 30) return 1;
  if (x < -30) return 0;
  return 1 / (1 + Math.exp(-x));
}

const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());

/* global param registry: [{w, gw, name}] */
const PARAMS = [];
function regParam(w, gw, name) {
  PARAMS.push({ w, gw, name });
  return w;
}

/* ---------------- tensors ---------------- */

function T(data, B, C, H, W) {
  return { data, B, C, H, W };
}

/* ---------------- GEMM kernels (row-major) ----------------
 * A: [M,K], W: [N,K], Y: [M,N] = A · Wᵀ (+b)
 */
function gemmNT(M, N, K, A, Wm, bias, Y, HW) {
  /* A: [M,K] pixel-major (m = b*HW + p) · W: [N,K]ᵀ → Y: NCHW [B,N,HW] */
  const NB = HW > 0 ? M / HW : M;
  for (let n = 0; n < N; n++) {
    const wOff = n * K;
    const bb = bias ? bias[n] : 0;
    const w0 = Wm[wOff] || 0;
    for (let b = 0; b < NB; b++) {
      const yBase = (b * N + n) * HW;
      const aBase = b * HW * K;
      for (let p = 0; p < HW; p++) {
        const aOff = aBase + p * K;
        let s = bb;
        let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        let k = 0;
        const kEnd = K - 3;
        for (; k < kEnd; k += 4) {
          s0 += A[aOff + k] * Wm[wOff + k];
          s1 += A[aOff + k + 1] * Wm[wOff + k + 1];
          s2 += A[aOff + k + 2] * Wm[wOff + k + 2];
          s3 += A[aOff + k + 3] * Wm[wOff + k + 3];
        }
        for (; k < K; k++) s += A[aOff + k] * Wm[wOff + k];
        Y[yBase + p] = s + ((s0 + s1) + (s2 + s3));
      }
    }
  }
}
/* dW[N,K] += dYᵀ[M,N] · X[M,K] */
function gemmDW(M, N, K, dY, X, dW) {
  for (let m = 0; m < M; m++) {
    const dOff = m * N;
    const xOff = m * K;
    for (let n = 0; n < N; n++) {
      const v = dY[dOff + n];
      if (v === 0) continue;
      const wOff = n * K;
      for (let k = 0; k < K; k++) dW[wOff + k] += v * X[xOff + k];
    }
  }
}
/* dX[M,K] += dY[M,N] · W[N,K] */
function gemmDX(M, N, K, dY, Wm, dX) {
  for (let m = 0; m < M; m++) {
    const dOff = m * N;
    const xOff = m * K;
    for (let n = 0; n < N; n++) {
      const v = dY[dOff + n];
      if (v === 0) continue;
      const wOff = n * K;
      for (let k = 0; k < K; k++) dX[xOff + k] += v * Wm[wOff + k];
    }
  }
}

/* buffer cache helper for layers (shapes fixed per batch size).
 * Keys are prefixed with FWD_PASS so architectures that run several
 * top-level forward passes per step (GAD's two-branch forward, AR +
 * diffusion stages, autoregressive token sampling) never clobber each
 * other's saved activations. The map is flushed when it grows so stale
 * passes don't leak memory. */
let FWD_PASS = 0;
function bufCache() {
  const map = new Map();
  return function (key, len) {
    key = FWD_PASS + "|" + key;
    let a = map.get(key);
    if (!a || a.length !== len) {
      if (map.size > 24) map.clear();
      a = new Float32Array(len);
      map.set(key, a);
    }
    return a;
  };
}

let PHASE = "train"; // "train" | "eval"
let DROPOUT_P = 0;
let DROPOUT_RNG = mulberry32(0xd120);
// weight-init RNG — re-seeded on every buildModel so a given config always
// produces the identical initial weights, no matter what ran before it
let RNG_INIT = mulberry32(0xa11ce5);

/* ================= layers =================
 * Each layer: fwd(...) returns tensor; stores this.outT / this.inT.
 * backward(g, accum) returns array of input grads (or null entries).
 * Param grads accumulate into .gw / .gb registered globally.
 */

class Conv2d {
  constructor(inCh, outCh, k, { stride = 1, pad = 0, zeroInit = false, name = "conv" } = {}) {
    this.inCh = inCh; this.outCh = outCh; this.k = k; this.stride = stride; this.pad = pad;
    const fanIn = inCh * k * k;
    const std = Math.sqrt(2 / fanIn);
    this.w = new Float32Array(outCh * fanIn);
    if (!zeroInit) {
      for (let i = 0; i < this.w.length; i++) this.w[i] = gauss(RNG_INIT) * std;
    }
    this.b = new Float32Array(outCh);
    this.gw = new Float32Array(this.w.length);
    this.gb = new Float32Array(outCh);
    regParam(this.w, this.gw, name + ".w");
    regParam(this.b, this.gb, name + ".b");
    this.buf = bufCache();
  }
  fwd(x) {
    const { B, C, H, W } = x;
    const k = this.k, s = this.stride, p = this.pad;
    const oH = Math.floor((H + 2 * p - k) / s) + 1;
    const oW = Math.floor((W + 2 * p - k) / s) + 1;
    const M = B * oH * oW, K = C * k * k, N = this.outCh;
    const cols = this.buf("cols" + B, M * K);
    const out = this.buf("out" + B, M * N);
    for (let b = 0; b < B; b++)
      for (let oy = 0; oy < oH; oy++)
        for (let ox = 0; ox < oW; ox++) {
          const m = (b * oH + oy) * oW + ox;
          let ci = m * K;
          for (let c = 0; c < C; c++)
            for (let ky = 0; ky < k; ky++) {
              const iy = oy * s + ky - p;
              for (let kx = 0; kx < k; kx++) {
                const ix = ox * s + kx - p;
                if (iy >= 0 && iy < H && ix >= 0 && ix < W)
                  cols[ci] = x.data[((b * C + c) * H + iy) * W + ix];
                else cols[ci] = 0;
                ci++;
              }
            }
        }
    gemmNT(M, N, K, cols, this.w, this.b, out, oH * oW);
    const t = T(out, B, N, oH, oW);
    this.outT = t; this.inT = [x]; this._cols = cols; this._shape = { B, M, N, K, HW: oH * oW };
    return t;
  }
  backward(g) {
    const { B, M, N, K, HW } = this._shape;
    // g arrives NCHW [B,N,HW] — transpose to pixel-major [M,N] for the GEMM kernels
    const gMN = this.buf("gmn" + B, M * N);
    for (let b = 0; b < B; b++)
      for (let p = 0; p < HW; p++)
        for (let n = 0; n < N; n++)
          gMN[(b * HW + p) * N + n] = g[(b * N + n) * HW + p];
    for (let m = 0; m < M; m++) for (let n = 0; n < N; n++) this.gb[n] += gMN[m * N + n];
    gemmDW(M, N, K, gMN, this._cols, this.gw);
    const dCols = this.buf("dcols" + B, M * K);
    dCols.fill(0);
    gemmDX(M, N, K, gMN, this.w, dCols);
    const x = this.inT[0];
    const { C, H, W } = x;
    const k = this.k, s = this.stride, p = this.pad;
    const oH = this.outT.H, oW = this.outT.W;
    const dx = new Float32Array(x.data.length);
    for (let b = 0; b < B; b++)
      for (let oy = 0; oy < oH; oy++)
        for (let ox = 0; ox < oW; ox++) {
          const m = (b * oH + oy) * oW + ox;
          let ci = m * K;
          for (let c = 0; c < C; c++)
            for (let ky = 0; ky < k; ky++) {
              const iy = oy * s + ky - p;
              for (let kx = 0; kx < k; kx++) {
                const ix = ox * s + kx - p;
                const v = dCols[ci];
                if (v !== 0 && iy >= 0 && iy < H && ix >= 0 && ix < W)
                  dx[((b * C + c) * H + iy) * W + ix] += v;
                ci++;
              }
            }
        }
    return [dx];
  }
}

class GroupNorm {
  constructor(C, name = "gn") {
    this.C = C;
    this.G = C % 8 === 0 ? 8 : C % 4 === 0 ? 4 : 1;
    this.eps = 1e-5;
    this.gamma = new Float32Array(C).fill(1);
    this.beta = new Float32Array(C);
    this.ggamma = new Float32Array(C);
    this.gbeta = new Float32Array(C);
    regParam(this.gamma, this.ggamma, name + ".gamma");
    regParam(this.beta, this.gbeta, name + ".beta");
    this.buf = bufCache();
  }
  fwd(x) {
    const { B, C, H, W } = x;
    const G = this.G, cg = C / G, n = cg * H * W;
    const mean = this.buf("mean" + B, B * G);
    const rstd = this.buf("rstd" + B, B * G);
    const out = this.buf("out" + B, x.data.length);
    for (let b = 0; b < B; b++)
      for (let gi = 0; gi < G; gi++) {
        const base = b * C * H * W + gi * cg * H * W;
        let s = 0;
        for (let i = 0; i < n; i++) s += x.data[base + i];
        const mu = s / n;
        let v = 0;
        for (let i = 0; i < n; i++) {
          const d = x.data[base + i] - mu;
          v += d * d;
        }
        v /= n;
        const rs = 1 / Math.sqrt(v + this.eps);
        mean[b * G + gi] = mu;
        rstd[b * G + gi] = rs;
        for (let i = 0; i < n; i++) {
          const c = gi * cg + ((i / (H * W)) | 0);
          out[base + i] = (x.data[base + i] - mu) * rs * this.gamma[c] + this.beta[c];
        }
      }
    const t = T(out, B, C, H, W);
    this.outT = t; this.inT = [x]; this._mean = mean; this._rstd = rstd;
    return t;
  }
  backward(g) {
    const x = this.inT[0];
    const { B, C, H, W } = x;
    const G = this.G, cg = C / G, n = cg * H * W;
    const dx = new Float32Array(x.data.length);
    for (let b = 0; b < B; b++)
      for (let gi = 0; gi < G; gi++) {
        const base = b * C * H * W + gi * cg * H * W;
        const rs = this._rstd[b * G + gi];
        const mu = this._mean[b * G + gi];
        let S1 = 0, S2 = 0;
        for (let i = 0; i < n; i++) {
          const c = gi * cg + ((i / (H * W)) | 0);
          const xh = (x.data[base + i] - mu) * rs;
          const dyG = g[base + i] * this.gamma[c];
          S1 += dyG;
          S2 += dyG * xh;
          this.ggamma[c] += g[base + i] * xh;
          this.gbeta[c] += g[base + i];
        }
        const c1 = S1 / n, c2 = S2 / n;
        for (let i = 0; i < n; i++) {
          const c = gi * cg + ((i / (H * W)) | 0);
          const xh = (x.data[base + i] - mu) * rs;
          const dyG = g[base + i] * this.gamma[c];
          dx[base + i] = rs * (dyG - c1 - xh * c2);
        }
      }
    return [dx];
  }
}

class SiLU {
  constructor() { this.buf = bufCache(); }
  fwd(x) {
    const out = this.buf("out" + x.B + "_" + x.data.length, x.data.length);
    for (let i = 0; i < x.data.length; i++) {
      const v = x.data[i];
      out[i] = v * sigmoid(v);
    }
    const t = x.N !== undefined ? ST(out, x.B, x.N, x.D) : T(out, x.B, x.C, x.H, x.W);
    this.outT = t; this.inT = [x];
    return t;
  }
  backward(g) {
    const x = this.inT[0];
    const dx = new Float32Array(x.data.length);
    for (let i = 0; i < x.data.length; i++) {
      const v = x.data[i];
      const s = sigmoid(v);
      dx[i] = g[i] * s * (1 + v * (1 - s));
    }
    return [dx];
  }
}

class Linear {
  /* x: {data, B, D} */
  constructor(Din, Dout, { zeroInit = false, name = "lin" } = {}) {
    this.Din = Din; this.Dout = Dout;
    const std = Math.sqrt(2 / Din);
    this.w = new Float32Array(Dout * Din);
    if (!zeroInit) for (let i = 0; i < this.w.length; i++) this.w[i] = gauss(RNG_INIT) * std;
    this.b = new Float32Array(Dout);
    this.gw = new Float32Array(this.w.length);
    this.gb = new Float32Array(Dout);
    regParam(this.w, this.gw, name + ".w");
    regParam(this.b, this.gb, name + ".b");
    this.buf = bufCache();
  }
  fwd(x) {
    const B = rowsOf(x), Din = this.Din, Dout = this.Dout;
    const out = this.buf("out" + B, B * Dout);
    gemmNT(B, Dout, Din, x.data, this.w, this.b, out, 1);
    const t = x.N !== undefined ? ST(out, x.B, x.N, Dout) : T(out, B, Dout, 1, 1);
    this.outT = t; this.inT = [x];
    return t;
  }
  backward(g) {
    const x = this.inT[0], B = rowsOf(x), Din = this.Din, Dout = this.Dout;
    for (let b = 0; b < B; b++) for (let o = 0; o < Dout; o++) this.gb[o] += g[b * Dout + o];
    gemmDW(B, Dout, Din, g, x.data, this.gw);
    const dx = new Float32Array(B * Din);
    gemmDX(B, Dout, Din, g, this.w, dx);
    return [dx];
  }
}

class Add {
  constructor() { this.buf = bufCache(); }
  fwd(a, b) {
    const out = this.buf("out" + a.B + "_" + a.data.length, a.data.length);
    for (let i = 0; i < a.data.length; i++) out[i] = a.data[i] + b.data[i];
    const t = T(out, a.B, a.C, a.H, a.W);
    this.outT = t; this.inT = [a, b];
    return t;
  }
  backward(g) {
    return [g, new Float32Array(g)];
  }
}

class AddT {
  /* h [B,C,H,W] + proj.outT [B,C] broadcast over spatial */
  constructor(proj) { this.proj = proj; this.buf = bufCache(); }
  fwd(h) {
    const out = this.buf("out" + h.B, h.data.length);
    const { B, C, H, W } = h;
    for (let b = 0; b < B; b++)
      for (let c = 0; c < C; c++) {
        const t = this.proj.outT.data[b * C + c];
        const base = (b * C + c) * H * W;
        for (let i = 0; i < H * W; i++) out[base + i] = h.data[base + i] + t;
      }
    const t = T(out, B, C, H, W);
    this.outT = t; this.inT = [h];
    return t;
  }
  backward(g, accum) {
    const h = this.inT[0];
    const { B, C, H, W } = h;
    const dT = new Float32Array(B * C);
    for (let b = 0; b < B; b++)
      for (let c = 0; c < C; c++) {
        const base = (b * C + c) * H * W;
        let s = 0;
        for (let i = 0; i < H * W; i++) s += g[base + i];
        dT[b * C + c] = s;
      }
    accum(this.proj.outT, dT);
    return [g];
  }
}

class Concat {
  constructor() { this.buf = bufCache(); }
  fwd(a, b) {
    const B = a.B, C1 = a.C, C2 = b.C, H = a.H, W = a.W;
    const out = this.buf("out" + B + "_" + (C1 + C2) + "_" + H, B * (C1 + C2) * H * W);
    const sz1 = C1 * H * W, sz2 = C2 * H * W, per = sz1 + sz2;
    for (let bi = 0; bi < B; bi++) {
      out.set(a.data.subarray(bi * sz1, (bi + 1) * sz1), bi * per);
      out.set(b.data.subarray(bi * sz2, (bi + 1) * sz2), bi * per + sz1);
    }
    const t = T(out, B, C1 + C2, H, W);
    this.outT = t; this.inT = [a, b]; this._c1 = C1;
    return t;
  }
  backward(g) {
    const a = this.inT[0], b = this.inT[1];
    const { B, H, W } = a;
    const C1 = this._c1, C2 = b.C;
    const sz1 = C1 * H * W, sz2 = C2 * H * W, per = sz1 + sz2;
    const da = new Float32Array(B * sz1);
    const db = new Float32Array(B * sz2);
    for (let bi = 0; bi < B; bi++) {
      da.set(g.subarray(bi * per, bi * per + sz1), bi * sz1);
      db.set(g.subarray(bi * per + sz1, (bi + 1) * per), bi * sz2);
    }
    return [da, db];
  }
}

class Dropout {
  constructor(p) { this.p = p; this.buf = bufCache(); }
  fwd(x) {
    const out = this.buf("out" + x.B, x.data.length);
    if (PHASE !== "train" || this.p <= 0) {
      out.set(x.data);
      const t = T(out, x.B, x.C, x.H, x.W);
      this.outT = t; this.inT = [x];
      return t;
    }
    const mask = this.buf("mask" + x.B, x.data.length);
    const scale = 1 / (1 - this.p);
    for (let i = 0; i < x.data.length; i++) {
      const keep = DROPOUT_RNG() >= this.p ? 1 : 0;
      mask[i] = keep;
      out[i] = x.data[i] * keep * scale;
    }
    const t = T(out, x.B, x.C, x.H, x.W);
    this.outT = t; this.inT = [x];
    return t;
  }
  backward(g) {
    if (PHASE !== "train" || this.p <= 0) return [g];
    const x = this.inT[0];
    const mask = this.buf("mask" + x.B, x.data.length);
    const scale = 1 / (1 - this.p);
    const dx = new Float32Array(x.data.length);
    for (let i = 0; i < dx.length; i++) dx[i] = g[i] * mask[i] * scale;
    return [dx];
  }
}

class Upsample2 {
  constructor() { this.buf = bufCache(); }
  fwd(x) {
    const { B, C, H, W } = x;
    const out = this.buf("out" + B + "_" + H, B * C * H * W * 4);
    for (let b = 0; b < B; b++)
      for (let c = 0; c < C; c++)
        for (let y = 0; y < H; y++)
          for (let x2 = 0; x2 < W; x2++) {
            const v = x.data[((b * C + c) * H + y) * W + x2];
            const ob = ((b * C + c) * (2 * H) + 2 * y) * (2 * W) + 2 * x2;
            out[ob] = v; out[ob + 1] = v;
            out[ob + 2 * W] = v; out[ob + 2 * W + 1] = v;
          }
    const t = T(out, B, C, 2 * H, 2 * W);
    this.outT = t; this.inT = [x];
    return t;
  }
  backward(g) {
    const x = this.inT[0];
    const { B, C, H, W } = x;
    const dx = new Float32Array(B * C * H * W);
    for (let b = 0; b < B; b++)
      for (let c = 0; c < C; c++)
        for (let y = 0; y < H; y++)
          for (let x2 = 0; x2 < W; x2++) {
            const ob = ((b * C + c) * (2 * H) + 2 * y) * (2 * W) + 2 * x2;
            dx[((b * C + c) * H + y) * W + x2] =
              g[ob] + g[ob + 1] + g[ob + 2 * W] + g[ob + 2 * W + 1];
          }
    return [dx];
  }
}

/* ---------------- attention block ---------------- */

class AttentionBlock {
  constructor(C, heads, name = "attn") {
    if (C % heads !== 0) heads = 1;
    this.C = C; this.heads = heads; this.hd = C / heads;
    this.gn = new GroupNorm(C, name + ".gn");
    this.qkv = new Conv2d(C, 3 * C, 1, { name: name + ".qkv" });
    this.proj = new Conv2d(C, C, 1, { zeroInit: true, name: name + ".proj" });
    this.buf = bufCache();
  }
  fwd(x) {
    const h = this.gn.fwd(x);
    const q = this.qkv.fwd(h); // [B, 3C, H, W] — flat N view
    const B = q.B, Ch = this.C, N = q.H * q.W;
    const heads = this.heads, hd = this.hd;
    const scale = 1 / Math.sqrt(hd);
    const P = this.buf("P" + B + "_" + N, B * heads * N * N);
    const ao = this.buf("ao" + B, B * Ch * N);
    const S = this.buf("S" + B + "_" + N, N * N);
    const row = this.buf("row" + B + "_" + N, N);
    for (let b = 0; b < B; b++) {
      for (let h2 = 0; h2 < heads; h2++) {
        const qBase = (b * 3 * Ch + h2 * hd) * N;
        const kBase = (b * 3 * Ch + Ch + h2 * hd) * N;
        const vBase = (b * 3 * Ch + 2 * Ch + h2 * hd) * N;
        const pBase = (b * heads + h2) * N * N;
        for (let i = 0; i < N; i++) {
          for (let j = 0; j < N; j++) {
            let s = 0;
            for (let c = 0; c < hd; c++) s += q.data[qBase + c * N + i] * q.data[kBase + c * N + j];
            S[i * N + j] = s * scale;
          }
          let mx = -Infinity;
          for (let j = 0; j < N; j++) if (S[i * N + j] > mx) mx = S[i * N + j];
          let sum = 0;
          for (let j = 0; j < N; j++) { const e = Math.exp(S[i * N + j] - mx); row[j] = e; sum += e; }
          const inv = 1 / sum;
          for (let j = 0; j < N; j++) P[pBase + i * N + j] = row[j] * inv;
        }
        const oBase = (b * Ch + h2 * hd) * N;
        for (let c = 0; c < hd; c++)
          for (let i = 0; i < N; i++) {
            let s = 0;
            for (let j = 0; j < N; j++) s += P[pBase + i * N + j] * q.data[vBase + c * N + j];
            ao[oBase + c * N + i] = s;
          }
      }
    }
    const aoT = T(ao, B, Ch, N, 1);
    this._aoT = aoT; this._P = P; this._q = q; this._N = N;
    const po = this.proj.fwd(aoT); // [B, C, N, 1] — same memory layout as [B,C,H,W]
    const out = this.buf("out" + B, x.data.length);
    for (let i = 0; i < x.data.length; i++) out[i] = x.data[i] + po.data[i];
    const t = T(out, x.B, x.C, x.H, x.W);
    this.outT = t; this.inT = [x]; this._po = po;
    return t;
  }
  backward(g, accum) {
    const x = this.inT[0];
    const { B, C } = x;
    const N = this._N, heads = this.heads, hd = this.hd;
    const scale = 1 / Math.sqrt(hd);
    const P = this._P, q = this._q;
    const dX = new Float32Array(x.data.length);
    for (let i = 0; i < g.length; i++) dX[i] = g[i];
    const dao = this.proj.backward(g)[0]; // grad wrt attention output (aoT input)
    const dQKV = this.buf("dqkv" + B + "_" + this._q.data.length, q.data.length);
    dQKV.fill(0);
    const dP = this.buf("dP" + B + "_" + N, N * N);
    const dS = this.buf("dS" + B + "_" + N, N * N);
    const dRowSum = this.buf("drs" + B + "_" + N, N);
    for (let b = 0; b < B; b++) {
      for (let h2 = 0; h2 < heads; h2++) {
        const qBase = (b * 3 * C + h2 * hd) * N;
        const kBase = (b * 3 * C + C + h2 * hd) * N;
        const vBase = (b * 3 * C + 2 * C + h2 * hd) * N;
        const pBase = (b * heads + h2) * N * N;
        const oBase = (b * C + h2 * hd) * N;
        // dV[c,j] = Σ_i P[i,j]·dO[c,i]
        for (let c = 0; c < hd; c++)
          for (let j = 0; j < N; j++) {
            let s = 0;
            for (let i = 0; i < N; i++) s += P[pBase + i * N + j] * dao[oBase + c * N + i];
            dQKV[vBase + c * N + j] = s;
          }
        // dP[i,j] = Σ_c dO[c,i]·V[c,j]
        for (let i = 0; i < N; i++)
          for (let j = 0; j < N; j++) {
            let s = 0;
            for (let c = 0; c < hd; c++)
              s += dao[oBase + c * N + i] * q.data[vBase + c * N + j];
            dP[i * N + j] = s;
          }
        // softmax backward
        for (let i = 0; i < N; i++) {
          let s = 0;
          for (let j = 0; j < N; j++) s += dP[i * N + j] * P[pBase + i * N + j];
          dRowSum[i] = s;
        }
        for (let i = 0; i < N; i++)
          for (let j = 0; j < N; j++)
            dS[i * N + j] = P[pBase + i * N + j] * (dP[i * N + j] - dRowSum[i]);
        // dQ[:,i] = scale·Σ_j dS[i,j]·K[:,j]
        for (let c = 0; c < hd; c++)
          for (let i = 0; i < N; i++) {
            let s = 0;
            for (let j = 0; j < N; j++) s += dS[i * N + j] * q.data[kBase + c * N + j];
            dQKV[qBase + c * N + i] = s * scale;
          }
        // dK[:,j] = scale·Σ_i dS[i,j]·Q[:,i]
        for (let c = 0; c < hd; c++)
          for (let j = 0; j < N; j++) {
            let s = 0;
            for (let i = 0; i < N; i++) s += dS[i * N + j] * q.data[qBase + c * N + i];
            dQKV[kBase + c * N + j] = s * scale;
          }
      }
    }
    const dh = this.qkv.backward(dQKV)[0];
    const dxn = this.gn.backward(dh)[0];
    for (let i = 0; i < dX.length; i++) dX[i] += dxn[i];
    return [dX];
  }
}

/* ---------------- residual block ---------------- */

function makeResBlock(layers, inCh, outCh, hidden, name) {
  const gn1 = new GroupNorm(inCh, name + ".gn1");
  const silu1 = new SiLU();
  const conv1 = new Conv2d(inCh, outCh, 3, { pad: 1, name: name + ".c1" });
  const tproj = new Linear(hidden, outCh, { name: name + ".tproj" });
  const addT = new AddT(tproj);
  const gn2 = new GroupNorm(outCh, name + ".gn2");
  const silu2 = new SiLU();
  const drop = new Dropout(DROPOUT_P);
  const conv2 = new Conv2d(outCh, outCh, 3, { pad: 1, name: name + ".c2" });
  const skipConv = inCh !== outCh ? new Conv2d(inCh, outCh, 1, { name: name + ".skip" }) : null;
  const add = new Add();
  layers.push(gn1, silu1, conv1, tproj, addT, gn2, silu2, drop, conv2);
  if (skipConv) layers.push(skipConv);
  layers.push(add);
  return {
    fwd(x, temb) {
      const h1 = gn1.fwd(x);
      const a1 = silu1.fwd(h1);
      const c1 = conv1.fwd(a1);
      tproj.fwd(temb);
      const s = addT.fwd(c1);
      const h2 = gn2.fwd(s);
      const a2 = silu2.fwd(h2);
      const d = drop.fwd(a2);
      const c2 = conv2.fwd(d);
      const sk = skipConv ? skipConv.fwd(x) : x;
      return add.fwd(sk, c2);
    },
  };
}

/* ---------------- U-Net ---------------- */

function sinusoidalFeat(ts, D, B) {
  const out = new Float32Array(B * D);
  const half = D >> 1;
  const freqs = new Float32Array(half);
  for (let i = 0; i < half; i++) freqs[i] = Math.exp((-Math.log(10000) * i) / Math.max(half - 1, 1));
  for (let b = 0; b < B; b++) {
    const t = ts[b];
    for (let i = 0; i < half; i++) {
      const arg = t * freqs[i];
      out[b * D + 2 * i] = Math.sin(arg);
      out[b * D + 2 * i + 1] = Math.cos(arg);
    }
  }
  return out;
}

function buildUNet(cfg) {
  const m = cfg.model;
  const layers = [];
  const levels = m.channelMult.length;
  const chs = m.channelMult.map((mm) => m.baseCh * mm);
  const hidden = 4 * m.baseCh;
  let heads = m.attnHeads;
  chs.forEach((c) => { if (c % heads !== 0) heads = 1; });

  const t1 = new Linear(m.timeEmbDim, hidden, { name: "temb.1" });
  const tSilu = new SiLU();
  const t2 = new Linear(hidden, hidden, { name: "temb.2" });
  layers.push(t1, tSilu, t2);

  const convIn = new Conv2d(m.channels, chs[0], 3, { pad: 1, name: "in" });
  layers.push(convIn);

  const downBlocks = [];
  const downSamples = [];
  let curCh = chs[0];
  for (let i = 0; i < levels; i++) {
    const blocks = [];
    for (let j = 0; j < m.numResBlocks; j++) {
      const rb = makeResBlock(layers, curCh, chs[i], hidden, `d${i}.${j}`);
      let attn = null;
      if (m.attnLevels[i]) { attn = new AttentionBlock(chs[i], heads, `d${i}.${j}.attn`); layers.push(attn); }
      blocks.push({ rb, attn });
      curCh = chs[i];
    }
    downBlocks.push(blocks);
    if (i < levels - 1) {
      const ds = new Conv2d(chs[i], chs[i], 3, { stride: 2, pad: 1, name: `down${i}` });
      layers.push(ds);
      downSamples.push(ds);
    }
  }

  const mid1 = makeResBlock(layers, curCh, curCh, hidden, "mid.0");
  const midAttn = m.midAttn ? new AttentionBlock(curCh, heads, "mid.attn") : null;
  if (midAttn) layers.push(midAttn);
  const mid2 = makeResBlock(layers, curCh, curCh, hidden, "mid.1");

  const upBlocks = [];
  const upSamples = []; // aligned with ui (levels from deepest-1 .. 0)
  for (let i = levels - 1; i >= 0; i--) {
    const blocks = [];
    for (let j = 0; j < m.numResBlocks; j++) {
      const cat = new Concat(); // static: must sit inside the backward walk
      layers.push(cat);
      const rb = makeResBlock(layers, curCh + chs[i], chs[i], hidden, `u${i}.${j}`);
      let attn = null;
      if (m.attnLevels[i]) { attn = new AttentionBlock(chs[i], heads, `u${i}.${j}.attn`); layers.push(attn); }
      blocks.push({ rb, attn, cat });
      curCh = chs[i];
    }
    upBlocks.push(blocks);
    if (i > 0) {
      const up = new Upsample2();
      const conv = new Conv2d(chs[i], chs[i - 1], 3, { pad: 1, name: `up${i}` });
      layers.push(up, conv);
      upSamples.push({ up, conv });
      curCh = chs[i - 1]; // channels after this upsample
    }
  }

  const gnF = new GroupNorm(chs[0], "out.gn");
  const siluF = new SiLU();
  const convOut = new Conv2d(chs[0], m.channels, 3, { pad: 1, zeroInit: true, name: "out" });
  layers.push(gnF, siluF, convOut);

  let lastH = null; // pre-head feature map — the GAD discriminator head reads it

  return {
    cfg, layers, hidden, levels, chs,
    getLastH: () => lastH,
    fwd(x, ts) {
      const B = x.B;
      const tFeat = { data: sinusoidalFeat(ts, m.timeEmbDim, B), B, C: m.timeEmbDim, H: 1, W: 1 };
      const th1 = t1.fwd(tFeat);
      const ths = tSilu.fwd(th1);
      const temb = t2.fwd(ths);
      let h = convIn.fwd(x);
      const skips = [];
      for (let i = 0; i < levels; i++) {
        for (const blk of downBlocks[i]) {
          h = blk.rb.fwd(h, temb);
          if (blk.attn) h = blk.attn.fwd(h);
          skips.push(h);
        }
        if (i < levels - 1) h = downSamples[i].fwd(h);
      }
      h = mid1.fwd(h, temb);
      if (midAttn) h = midAttn.fwd(h);
      h = mid2.fwd(h, temb);
      let ui = 0;
      for (let i = levels - 1; i >= 0; i--) {
        for (let j = 0; j < m.numResBlocks; j++) {
          const skip = skips.pop();
          const merged = upBlocks[ui][j].cat.fwd(h, skip);
          h = upBlocks[ui][j].rb.fwd(merged, temb);
          if (upBlocks[ui][j].attn) h = upBlocks[ui][j].attn.fwd(h);
        }
        if (i > 0) {
          const us = upSamples[ui];
          const up = us.up.fwd(h);
          h = us.conv.fwd(up);
        }
        ui++;
      }
      lastH = h; // GAD's discriminator branch reads this feature map
      const hg = gnF.fwd(h);
      const ha = siluF.fwd(hg);
      return convOut.fwd(ha);
    },
  };
}

function netBackward(unet, seedT, seedG, collectT) {
  const grads = new Map();
  function accum(t, g) {
    const cur = grads.get(t);
    if (cur) {
      for (let i = 0; i < cur.length; i++) cur[i] += g[i];
    } else grads.set(t, g);
  }
  accum(seedT, seedG);
  const all = unet.layers;
  for (let i = all.length - 1; i >= 0; i--) {
    const L = all[i];
    // primary output + optional secondary output (SplitSeq-style layers)
    const outs = L.outT2 ? [[L.outT, L.backward], [L.outT2, L.backward2]] : [[L.outT, L.backward]];
    for (let k = 0; k < outs.length; k++) {
      const g = grads.get(outs[k][0]);
      if (!g) continue;
      grads.delete(outs[k][0]);
      const ins = outs[k][1].call(L, g, accum);
      if (ins && L.inT) {
        for (let j = 0; j < L.inT.length; j++) {
          if (ins[j]) accum(L.inT[j], ins[j]);
        }
      }
    }
  }
  // gradient of an arbitrary tensor (model input) for multi-pass losses
  return collectT ? grads.get(collectT) || null : null;
}

/* ============================================================
 * TRANSFORMER STACK — shared by the hybrid architectures.
 * Sequence tensors: {data, B, N, D} row-major [B, N, D].
 * Composite blocks (ARBlock / DiTBlock / DiTXBlock) keep their
 * child layers OUT of the global walk and drive them manually,
 * routing time-embedding gradients back through the accum map.
 * ============================================================ */

function ST(data, B, N, D) {
  return { data, B, N, D };
}
/* rows of a possibly-sequence tensor: ST carries (batch, tokens), plain
 * tensors carry rows in .B — used by Linear / LayerNorm1d / SiLU so the
 * autodiff graph keeps a SINGLE tensor object per node (no re-wrapping,
 * which would orphan gradients). */
function rowsOf(x) {
  return x.N !== undefined ? x.B * x.N : x.B;
}
/* Linear over a token tensor — passes the ORIGINAL tensor so the graph
 * stays connected (Linear is sequence-aware via rowsOf). */
function seqLinear(lin, x) {
  return lin.fwd(x);
}

/* LayerNorm over the feature dim of [rows, D] */
class LayerNorm1d {
  constructor(D, name = "ln") {
    this.D = D;
    this.eps = 1e-5;
    this.gamma = new Float32Array(D).fill(1);
    this.beta = new Float32Array(D);
    this.ggamma = new Float32Array(D);
    this.gbeta = new Float32Array(D);
    regParam(this.gamma, this.ggamma, name + ".gamma");
    regParam(this.beta, this.gbeta, name + ".beta");
    this.buf = bufCache();
  }
  fwd(x) {
    const B = rowsOf(x), D = this.D, n = D;
    const mu = this.buf("mu" + B, B);
    const rs = this.buf("rs" + B, B);
    const out = this.buf("out" + B, B * D);
    for (let m = 0; m < B; m++) {
      const o = m * D;
      let s = 0;
      for (let d = 0; d < D; d++) s += x.data[o + d];
      const mean = s / n;
      let v = 0;
      for (let d = 0; d < D; d++) {
        const dd = x.data[o + d] - mean;
        v += dd * dd;
      }
      v /= n;
      const rstd = 1 / Math.sqrt(v + this.eps);
      mu[m] = mean;
      rs[m] = rstd;
      for (let d = 0; d < D; d++) out[o + d] = (x.data[o + d] - mean) * rstd * this.gamma[d] + this.beta[d];
    }
    const t = x.N !== undefined ? ST(out, x.B, x.N, D) : ST(out, B, 1, D);
    this.outT = t;
    this.inT = [x];
    this._mu = mu;
    this._rs = rs;
    return t;
  }
  backward(g) {
    const x = this.inT[0];
    const M = rowsOf(x), D = this.D, n = D;
    const dx = new Float32Array(M * D);
    for (let m = 0; m < M; m++) {
      const o = m * D;
      const rstd = this._rs[m], mean = this._mu[m];
      let s1 = 0, s2 = 0;
      for (let d = 0; d < D; d++) {
        const xh = (x.data[o + d] - mean) * rstd;
        const dyG = g[o + d] * this.gamma[d];
        s1 += dyG;
        s2 += dyG * xh;
        this.ggamma[d] += g[o + d] * xh;
        this.gbeta[d] += g[o + d];
      }
      const c1 = s1 / n, c2 = s2 / n;
      for (let d = 0; d < D; d++) {
        const xh = (x.data[o + d] - mean) * rstd;
        dx[o + d] = rstd * (g[o + d] * this.gamma[d] - c1 - xh * c2);
      }
    }
    return [dx];
  }
}

/* Multi-head attention over token sequences.
 * self mode: one qkv Linear(D→3D); cross mode: q Linear(D→D) + kv Linear(Dctx→2D).
 * Optional causal mask (AR) and optional detached context (no grads to ctx). */
class SeqAttention {
  constructor(D, heads, opts = {}) {
    const { ctxDim = D, causal = false, cross = false, detachCtx = false, name = "attn" } = opts;
    if (D % heads !== 0) heads = 1;
    this.D = D; this.heads = heads; this.hd = D / heads;
    this.causal = causal; this.cross = cross; this.detachCtx = detachCtx;
    this.ctxDim = ctxDim;
    if (cross) {
      this.q = new Linear(D, D, { name: name + ".q" });
      this.kv = new Linear(ctxDim, 2 * D, { name: name + ".kv" });
    } else {
      this.qkv = new Linear(D, 3 * D, { name: name + ".qkv" });
    }
    // NOT zero-init: with adaLN-zero gates, a zero proj would make the
    // branch output (and therefore the gate gradient) identically zero —
    // the attention path could never wake up. He-init lets the gate learn
    // to open first, then the projection trains.
    this.proj = new Linear(D, D, { name: name + ".proj" });
    this.buf = bufCache();
  }
  /* x: ST [B,Nq,D]; ctx: ST [B,Nk,Dctx] (cross only). returns ST [B,Nq,D] */
  fwd(x, ctx) {
    const B = x.B, N = x.N, D = this.D, heads = this.heads, hd = this.hd;
    const Nk = this.cross ? ctx.N : N;
    const scale = 1 / Math.sqrt(hd);
    if (this.cross) {
      this._qt = seqLinear(this.q, x).data; // [B,N,D]
      this._kvt = seqLinear(this.kv, ctx).data; // [B,Nk,2D]
    } else {
      this._qt = null;
      this._kvt = null;
    }
    const qkv = this.cross ? null : this._qkvSelf(B, N, x);
    const qd = this.cross ? this._qt : qkv;
    const vd = this.cross ? this._kvt : qkv;
    const vOff = this.cross ? D : 2 * D;
    const stride = this.cross ? 2 * D : 3 * D;
    const P = this.buf("P" + B + "_" + N + "_" + Nk, B * heads * N * Nk);
    const O = this.buf("O" + B + "_" + N + "_" + Nk, B * N * D);
    const S = this.buf("S" + N + "_" + Nk, N * Nk);
    const row = this.buf("row" + N + "_" + Nk, Nk);
    for (let b = 0; b < B; b++) {
      for (let h = 0; h < heads; h++) {
        const pBase = (b * heads + h) * N * Nk;
        const qStride = this.cross ? D : 3 * D; // qt rows are D wide, packed qkv rows are 3D
        for (let i = 0; i < N; i++) {
          const jEnd = this.causal ? i + 1 : Nk;
          let mx = -Infinity;
          for (let j = 0; j < jEnd; j++) {
            let s = 0;
            const qo = (b * N + i) * qStride + h * hd;
            const ko = (b * Nk + j) * stride + (this.cross ? 0 : D) + h * hd;
            for (let d = 0; d < hd; d++) s += qd[qo + d] * vd[ko + d];
            S[i * Nk + j] = s * scale;
            if (S[i * Nk + j] > mx) mx = S[i * Nk + j];
          }
          if (mx === -Infinity) mx = 0;
          let sum = 0;
          for (let j = 0; j < jEnd; j++) {
            const e = Math.exp(S[i * Nk + j] - mx);
            row[j] = e;
            sum += e;
          }
          const inv = 1 / sum;
          for (let j = 0; j < Nk; j++) P[pBase + i * Nk + j] = j < jEnd ? row[j] * inv : 0;
        }
        for (let i = 0; i < N; i++) {
          for (let d = 0; d < hd; d++) {
            let s = 0;
            for (let j = 0; j < Nk; j++) s += P[pBase + i * Nk + j] * vd[(b * Nk + j) * stride + vOff + h * hd + d];
            O[(b * N + i) * D + h * hd + d] = s;
          }
        }
      }
    }
    this._P = P;
    this._N = N;
    this._Nk = Nk;
    this._B = B;
    this.outT = ST(O, B, N, D);
    const po = seqLinear(this.proj, this.outT);
    return ST(po.data, B, N, D);
  }
  _qkvSelf(B, N, x) {
    this._qkvArr = seqLinear(this.qkv, x).data;
    return this._qkvArr;
  }
  backward(g) {
    const B = this._B;
    const N = this._N, Nk = this._Nk, D = this.D, heads = this.heads, hd = this.hd;
    const scale = 1 / Math.sqrt(hd);
    const P = this._P;
    // grad wrt attention output O (before the projection)
    const dO = this.proj.backward(g)[0];
    const qd = this.cross ? this._qt : this._qkvArr;
    const vd = this.cross ? this._kvt : this._qkvArr;
    const vOff = this.cross ? D : 2 * D;
    const stride = this.cross ? 2 * D : 3 * D;
    const dQ = this.cross ? new Float32Array(B * N * D) : null;
    const dKV = this.cross ? new Float32Array(B * Nk * 2 * D) : null;
    const dQKV = this.cross ? null : this.buf("dqkv" + B + "_" + N, B * N * 3 * D);
    if (dQKV) dQKV.fill(0);
    if (dQ) dQ.fill(0);
    if (dKV) dKV.fill(0);
    const dP = this.buf("dP" + N + "_" + Nk, N * Nk);
    const dS = this.buf("dS" + N + "_" + Nk, N * Nk);
    const dRowSum = this.buf("drs" + N + "_" + Nk, N); // one per QUERY row
    for (let b = 0; b < B; b++) {
      for (let h = 0; h < heads; h++) {
        const pBase = (b * heads + h) * N * Nk;
        // dV[j, vOff+d] = Σ_i P[i,j]·dO[i,d]
        for (let j = 0; j < Nk; j++)
          for (let d = 0; d < hd; d++) {
            let s = 0;
            for (let i = 0; i < N; i++) s += P[pBase + i * Nk + j] * dO[(b * N + i) * D + h * hd + d];
            if (this.cross) dKV[(b * Nk + j) * 2 * D + D + h * hd + d] = s;
            else dQKV[(b * Nk + j) * 3 * D + 2 * D + h * hd + d] = s;
          }
        // dP[i,j] = Σ_d dO[i,d]·V[j,d]
        for (let i = 0; i < N; i++)
          for (let j = 0; j < Nk; j++) {
            let s = 0;
            for (let d = 0; d < hd; d++) s += dO[(b * N + i) * D + h * hd + d] * vd[(b * Nk + j) * stride + vOff + h * hd + d];
            dP[i * Nk + j] = s;
          }
        // softmax backward (P=0 on the masked side → dS=0 there automatically)
        for (let i = 0; i < N; i++) {
          let s = 0;
          for (let j = 0; j < Nk; j++) s += dP[i * Nk + j] * P[pBase + i * Nk + j];
          dRowSum[i] = s;
        }
        for (let i = 0; i < N; i++)
          for (let j = 0; j < Nk; j++) dS[i * Nk + j] = P[pBase + i * Nk + j] * (dP[i * Nk + j] - dRowSum[i]);
        // dQ[i,d] = scale·Σ_j dS[i,j]·K[j,d]
        for (let i = 0; i < N; i++)
          for (let d = 0; d < hd; d++) {
            let s = 0;
            for (let j = 0; j < Nk; j++) s += dS[i * Nk + j] * vd[(b * Nk + j) * stride + (this.cross ? 0 : D) + h * hd + d];
            if (this.cross) dQ[(b * N + i) * D + h * hd + d] = s * scale;
            else dQKV[(b * N + i) * 3 * D + h * hd + d] = s * scale;
          }
        // dK[j,d] = scale·Σ_i dS[i,j]·Q[i,d]
        const qStride = this.cross ? D : 3 * D;
        for (let j = 0; j < Nk; j++)
          for (let d = 0; d < hd; d++) {
            let s = 0;
            for (let i = 0; i < N; i++) s += dS[i * Nk + j] * qd[(b * N + i) * qStride + h * hd + d];
            if (this.cross) dKV[(b * Nk + j) * 2 * D + h * hd + d] = s * scale;
            else dQKV[(b * Nk + j) * 3 * D + D + h * hd + d] = s * scale;
          }
      }
    }
    this._B = B;
    if (this.cross) {
      const dq = this.q.backward(dQ)[0];
      const dctx = this.kv.backward(dKV)[0];
      return this.detachCtx ? [dq, null] : [dq, dctx];
    }
    const dqkv = this.qkv.backward(dQKV)[0];
    return [dqkv];
  }
}

/* token embedding: ids [B*N] → rows of a [V, D] table */
class TokenEmbedding {
  constructor(V, D, name = "embed") {
    this.V = V;
    this.D = D;
    this.w = new Float32Array(V * D);
    for (let i = 0; i < this.w.length; i++) this.w[i] = gauss(RNG_INIT) * 0.02;
    this.gw = new Float32Array(V * D);
    regParam(this.w, this.gw, name + ".w");
  }
  fwd(ids, B, N) {
    const D = this.D;
    const out = new Float32Array(B * N * D);
    for (let i = 0; i < B * N; i++) {
      const src = ids[i] * D;
      out.set(this.w.subarray(src, src + D), i * D);
    }
    this._ids = ids;
    this._BN = B * N;
    const t = ST(out, B, N, D);
    this.outT = t;
    this.inT = [{ data: null, B, N, D }]; // ids are integers — no grad
    return t;
  }
  backward(g) {
    for (let i = 0; i < this._BN; i++) {
      const src = this._ids[i] * this.D;
      for (let d = 0; d < this.D; d++) this.gw[src + d] += g[i * this.D + d];
    }
    return [null];
  }
}

/* learned positional embedding: tokens [B,N,D] + pos[0:N] */
class PosEmbAdd {
  constructor(Lmax, D, name = "pos") {
    this.Lmax = Lmax;
    this.D = D;
    this.w = new Float32Array(Lmax * D);
    for (let i = 0; i < this.w.length; i++) this.w[i] = gauss(RNG_INIT) * 0.02;
    this.gw = new Float32Array(Lmax * D);
    regParam(this.w, this.gw, name + ".w");
    this.buf = bufCache();
  }
  fwd(x) {
    const { B, N, D } = x;
    const out = this.buf("out" + B + "_" + N, B * N * D);
    for (let b = 0; b < B; b++)
      for (let n = 0; n < N; n++) {
        const o = (b * N + n) * D;
        const p = n * D;
        for (let d = 0; d < D; d++) out[o + d] = x.data[o + d] + this.w[p + d];
      }
    const t = ST(out, B, N, D);
    this.outT = t;
    this.inT = [x];
    return t;
  }
  backward(g) {
    const x = this.inT[0];
    const { B, N, D } = x;
    for (let b = 0; b < B; b++)
      for (let n = 0; n < N; n++) {
        const o = (b * N + n) * D;
        for (let d = 0; d < D; d++) this.gw[n * D + d] += g[o + d];
      }
    return [g];
  }
}

/* patchify: NCHW image → [B, Np, C·p·p] tokens (feature order c·p²+dy·p+dx) */
class Patchify {
  constructor(p) {
    this.p = p;
    this.buf = bufCache();
  }
  fwd(x) {
    const { B, C, H, W } = x;
    const p = this.p;
    const gh = H / p, gw = W / p, Np = gh * gw, D = C * p * p;
    const out = this.buf("out" + B + "_" + H, B * Np * D);
    for (let b = 0; b < B; b++)
      for (let c = 0; c < C; c++)
        for (let py = 0; py < gh; py++)
          for (let px = 0; px < gw; px++)
            for (let dy = 0; dy < p; dy++)
              for (let dx = 0; dx < p; dx++) {
                const t = (b * Np + py * gw + px) * D + c * p * p + dy * p + dx;
                out[t] = x.data[((b * C + c) * H + py * p + dy) * W + px * p + dx];
              }
    const t = ST(out, B, Np, D);
    this.outT = t;
    this.inT = [x];
    this._shape = { B, C, H, W, gh, gw, Np, D };
    return t;
  }
  backward(g) {
    const { B, C, H, W, gh, gw, Np, D } = this._shape;
    const p = this.p;
    const dOut = new Float32Array(B * C * H * W);
    for (let b = 0; b < B; b++)
      for (let c = 0; c < C; c++)
        for (let py = 0; py < gh; py++)
          for (let px = 0; px < gw; px++)
            for (let dy = 0; dy < p; dy++)
              for (let dxi = 0; dxi < p; dxi++) {
                const t = (b * Np + py * gw + px) * D + c * p * p + dy * p + dxi;
                dOut[((b * C + c) * H + py * p + dy) * W + px * p + dxi] = g[t];
              }
    return [dOut];
  }
}

/* unpatchify: [B, Np, C·p·p] tokens → NCHW image */
class Unpatchify {
  constructor(p) {
    this.p = p;
    this.buf = bufCache();
  }
  fwd(x) {
    const { B, N, D } = x;
    const p = this.p;
    const C = D / (p * p);
    const H = Math.sqrt(N) * p, W = H;
    const out = this.buf("out" + B + "_" + N, B * C * H * W);
    for (let b = 0; b < B; b++)
      for (let n = 0; n < N; n++) {
        const py = Math.floor(n / (W / p)), px = n % (W / p);
        for (let c = 0; c < C; c++)
          for (let dy = 0; dy < p; dy++)
            for (let dx = 0; dx < p; dx++) {
              out[((b * C + c) * H + py * p + dy) * W + px * p + dx] = x.data[(b * N + n) * D + c * p * p + dy * p + dx];
            }
      }
    const t = T(out, B, C, H, W);
    this.outT = t;
    this.inT = [x];
    this._shape = { B, N, D, C, H, W };
    return t;
  }
  backward(g) {
    const { B, N, D, C, H, W } = this._shape;
    const p = this.p;
    const dOut = new Float32Array(B * N * D);
    for (let b = 0; b < B; b++)
      for (let n = 0; n < N; n++) {
        const py = Math.floor(n / (W / p)), px = n % (W / p);
        for (let c = 0; c < C; c++)
          for (let dy = 0; dy < p; dy++)
            for (let dxi = 0; dxi < p; dxi++) {
              dOut[(b * N + n) * D + c * p * p + dy * p + dxi] = g[((b * C + c) * H + py * p + dy) * W + px * p + dxi];
            }
      }
    return [dOut];
  }
}

/* concat two token streams along the sequence axis */
class ConcatSeq {
  constructor() {
    this.buf = bufCache();
  }
  fwd(a, b) {
    const B = a.B, N1 = a.N, N2 = b.N, D = a.D;
    const out = this.buf("out" + B + "_" + N1 + "_" + N2, B * (N1 + N2) * D);
    for (let bi = 0; bi < B; bi++) {
      out.set(a.data.subarray(bi * N1 * D, (bi + 1) * N1 * D), bi * (N1 + N2) * D);
      out.set(b.data.subarray(bi * N2 * D, (bi + 1) * N2 * D), bi * (N1 + N2) * D + N1 * D);
    }
    const t = ST(out, B, N1 + N2, D);
    this.outT = t;
    this.inT = [a, b];
    this._n1 = N1;
    return t;
  }
  backward(g) {
    const a = this.inT[0], b = this.inT[1];
    const { B, D } = a;
    const N1 = this._n1, N2 = b.N;
    const da = new Float32Array(B * N1 * D);
    const db = new Float32Array(B * N2 * D);
    for (let bi = 0; bi < B; bi++) {
      da.set(g.subarray(bi * (N1 + N2) * D, bi * (N1 + N2) * D + N1 * D), bi * N1 * D);
      db.set(g.subarray(bi * (N1 + N2) * D + N1 * D, (bi + 1) * (N1 + N2) * D), bi * N2 * D);
    }
    return [da, db];
  }
}

/* split a token stream into two (dual heads). outT = first, outT2 = second */
class SplitSeq {
  constructor(n1) {
    this.n1 = n1;
    this.buf = bufCache();
  }
  fwd(x) {
    const { B, N, D } = x;
    const N1 = this.n1, N2 = N - N1;
    const a = this.buf("a" + B + "_" + N, B * N1 * D);
    const b = this.buf("b" + B + "_" + N, B * N2 * D);
    for (let bi = 0; bi < B; bi++) {
      a.set(x.data.subarray(bi * N * D, bi * N * D + N1 * D), bi * N1 * D);
      b.set(x.data.subarray(bi * N * D + N1 * D, (bi + 1) * N * D), bi * N2 * D);
    }
    this.outT = ST(a, B, N1, D);
    this.outT2 = ST(b, B, N2, D);
    this.inT = [x];
    this._n2 = N2;
    return this.outT;
  }
  backward(g) {
    const x = this.inT[0];
    const { B, D } = x;
    const N1 = this.n1, N2 = this._n2;
    const dx = new Float32Array(x.data.length);
    for (let bi = 0; bi < B; bi++) {
      dx.set(g.subarray(bi * N1 * D, (bi + 1) * N1 * D), bi * (N1 + N2) * D);
    }
    return [dx];
  }
  backward2(g) {
    const x = this.inT[0];
    const { B, D } = x;
    const N1 = this.n1, N2 = this._n2;
    const dx = new Float32Array(x.data.length);
    for (let bi = 0; bi < B; bi++) {
      dx.set(g.subarray(bi * N2 * D, (bi + 1) * N2 * D), bi * (N1 + N2) * D + N1 * D);
    }
    return [dx];
  }
}

/* global average pool over HW: [B,C,H,W] → [B,C] */
class MeanPool {
  constructor() {
    this.buf = bufCache();
  }
  fwd(x) {
    const { B, C, H, W } = x;
    const out = this.buf("out" + B + "_" + C, B * C);
    const n = H * W;
    for (let b = 0; b < B; b++)
      for (let c = 0; c < C; c++) {
        let s = 0;
        const base = (b * C + c) * n;
        for (let i = 0; i < n; i++) s += x.data[base + i];
        out[b * C + c] = s / n;
      }
    const t = { data: out, B, C: C, H: 1, W: 1 };
    this.outT = t;
    this.inT = [x];
    this._n = n;
    return t;
  }
  backward(g) {
    const x = this.inT[0];
    const { B, C } = x;
    const n = this._n;
    const dx = new Float32Array(x.data.length);
    for (let b = 0; b < B; b++)
      for (let c = 0; c < C; c++) {
        const v = g[b * C + c] / n;
        const base = (b * C + c) * n;
        for (let i = 0; i < n; i++) dx[base + i] = v;
      }
    return [dx];
  }
}

/* MLP: fc1 (D→4D) → SiLU → fc2 (4D→D) */
class SeqMLP {
  constructor(D, name = "mlp") {
    this.fc1 = new Linear(D, 4 * D, { name: name + ".fc1" });
    this.silu = new SiLU();
    this.fc2 = new Linear(4 * D, D, { name: name + ".fc2" });
  }
  fwd(x) {
    const h = seqLinear(this.fc1, x);
    const a = this.silu.fwd(h);
    const o = seqLinear(this.fc2, a);
    return ST(o.data, x.B, x.N, x.D);
  }
  backward(g) {
    const dh = this.fc2.backward(g)[0];
    const da = this.silu.backward(dh)[0];
    return this.fc1.backward(da)[0];
  }
}

/* pre-LN causal transformer block (AR stage) */
class ARBlock {
  constructor(D, heads, name = "blk") {
    this.D = D;
    this.ln1 = new LayerNorm1d(D, name + ".ln1");
    this.attn = new SeqAttention(D, heads, { causal: true, name: name + ".attn" });
    this.ln2 = new LayerNorm1d(D, name + ".ln2");
    this.mlp = new SeqMLP(D, name + ".mlp");
    this.buf = bufCache();
  }
  fwd(x) {
    const h1 = this.ln1.fwd(x);
    const a = this.attn.fwd(h1);
    const out1 = this.buf("o1" + x.B + "_" + x.N, x.data.length);
    for (let i = 0; i < x.data.length; i++) out1[i] = x.data[i] + a.data[i];
    this._x = x;
    this._a = a;
    this._out1 = ST(out1, x.B, x.N, x.D);
    const h2 = this.ln2.fwd(this._out1);
    const m = this.mlp.fwd(h2);
    const out = this.buf("o2" + x.B + "_" + x.N, x.data.length);
    for (let i = 0; i < x.data.length; i++) out[i] = out1[i] + m.data[i];
    this._m = m;
    const t = ST(out, x.B, x.N, x.D);
    this.outT = t;
    this.inT = [x];
    return t;
  }
  backward(g) {
    // y = out1 + mlp(ln2(out1)), out1 = x + attn(ln1(x))
    const dOut1a = this.buf("do1" + this._x.B + "_" + this._x.N, g.length);
    dOut1a.set(g);
    const dh2raw = this.mlp.backward(g);
    const dOut1b = this.ln2.backward(dh2raw)[0];
    const dOut1 = dOut1a;
    for (let i = 0; i < dOut1.length; i++) dOut1[i] += dOut1b[i];
    const dx = new Float32Array(g.length);
    dx.set(dOut1); // residual x
    const da = this.attn.backward(dOut1)[0];
    const dh1 = this.ln1.backward(da)[0];
    for (let i = 0; i < dx.length; i++) dx[i] += dh1[i];
    return [dx];
  }
}

/* DiT block with adaLN-Zero timestep conditioning (6 modulation vectors):
 * x + g1·SelfAttn(mod1(LN1(x))); x + g2·MLP(mod2(LN2(x))). ada starts at
 * zero so every block begins as identity — the adaLN-Zero trick. */
class DiTBlock {
  constructor(D, heads, tH, name = "blk") {
    this.D = D;
    this.ada = new Linear(tH, 6 * D, { zeroInit: true, name: name + ".ada" });
    this.ln1 = new LayerNorm1d(D, name + ".ln1");
    this.attn = new SeqAttention(D, heads, { name: name + ".attn" });
    this.ln2 = new LayerNorm1d(D, name + ".ln2");
    this.mlp = new SeqMLP(D, name + ".mlp");
    this.buf = bufCache();
  }
  /* x: ST, temb: {data:[B,tH],B} */
  fwd(x, temb) {
    const B = x.B, N = x.N, D = this.D;
    const mod = this.ada.fwd(temb); // [B, 6D]
    const md = mod.data;
    const h1 = this.ln1.fwd({ data: x.data, B: B * N, N: 1, D });
    const a1 = this.buf("a1" + B + "_" + N, B * N * D);
    for (let b = 0; b < B; b++)
      for (let i = 0; i < N; i++) {
        const o = (b * N + i) * D;
        for (let d = 0; d < D; d++) a1[o + d] = h1.data[o + d] * (1 + md[b * 6 * D + d]) + md[b * 6 * D + D + d];
      }
    const a1T = ST(a1, B, N, D);
    const att = this.attn.fwd(a1T);
    const out1 = this.buf("o1" + B + "_" + N, B * N * D);
    for (let b = 0; b < B; b++)
      for (let i = 0; i < N; i++) {
        const o = (b * N + i) * D;
        for (let d = 0; d < D; d++) out1[o + d] = x.data[o + d] + md[b * 6 * D + 2 * D + d] * att.data[o + d];
      }
    const out1T = ST(out1, B, N, D);
    const h2 = this.ln2.fwd({ data: out1, B: B * N, N: 1, D });
    const a2 = this.buf("a2" + B + "_" + N, B * N * D);
    for (let b = 0; b < B; b++)
      for (let i = 0; i < N; i++) {
        const o = (b * N + i) * D;
        for (let d = 0; d < D; d++) a2[o + d] = h2.data[o + d] * (1 + md[b * 6 * D + 3 * D + d]) + md[b * 6 * D + 4 * D + d];
      }
    const a2T = ST(a2, B, N, D);
    const mm = this.mlp.fwd(a2T);
    const out = this.buf("o2" + B + "_" + N, B * N * D);
    for (let b = 0; b < B; b++)
      for (let i = 0; i < N; i++) {
        const o = (b * N + i) * D;
        for (let d = 0; d < D; d++) out[o + d] = out1[o + d] + md[b * 6 * D + 5 * D + d] * mm.data[o + d];
      }
    this._x = x;
    this._h1 = h1;
    this._h2 = h2;
    this._att = att;
    this._mm = mm;
    this._mod = mod;
    this._out1 = out1T;
    this._a1T = a1T;
    this._a2T = a2T;
    const t = ST(out, B, N, D);
    this.outT = t;
    this.inT = [x];
    return t;
  }
  backward(g, accum) {
    const B = this._x.B, N = this._x.N, D = this.D;
    const md = this._mod.data;
    const dMod = new Float32Array(B * 6 * D);
    // ---- MLP branch: y = out1 + g2·mlp(mod2(ln2(out1))) ----
    for (let b = 0; b < B; b++)
      for (let d = 0; d < D; d++) {
        let sg = 0;
        for (let i = 0; i < N; i++) {
          const o = (b * N + i) * D;
          sg += g[o + d] * this._mm.data[o + d];
        }
        dMod[b * 6 * D + 5 * D + d] = sg; // gate2
      }
    const dmm = this.buf("dmm" + B + "_" + N, B * N * D);
    for (let b = 0; b < B; b++)
      for (let i = 0; i < N; i++) {
        const o = (b * N + i) * D;
        for (let d = 0; d < D; d++) dmm[o + d] = g[o + d] * md[b * 6 * D + 5 * D + d];
      }
    const da2 = this.mlp.backward(dmm); // dL/da2 (a2 = mod2(ln2 out))
    const dh2out = this.buf("dh2" + B + "_" + N, B * N * D); // dL/dh2
    for (let b = 0; b < B; b++)
      for (let i = 0; i < N; i++) {
        const o = (b * N + i) * D;
        for (let d = 0; d < D; d++) {
          const a2v = da2[o + d];
          const h2v = this._h2.data[o + d];
          dh2out[o + d] = a2v * (1 + md[b * 6 * D + 3 * D + d]);
          dMod[b * 6 * D + 4 * D + d] += a2v; // shift2
          dMod[b * 6 * D + 3 * D + d] += a2v * h2v; // scale2
        }
      }
    const dOut1m = this.ln2.backward(dh2out)[0]; // dL/dout1 (mlp path)
    const dOut1 = new Float32Array(B * N * D);
    for (let i = 0; i < dOut1.length; i++) dOut1[i] = g[i] + dOut1m[i];
    // ---- attention branch: out1 = x + g1·attn(mod1(ln1(x))) ----
    for (let b = 0; b < B; b++)
      for (let d = 0; d < D; d++) {
        let sg = 0;
        for (let i = 0; i < N; i++) {
          const o = (b * N + i) * D;
          sg += dOut1[o + d] * this._att.data[o + d];
        }
        dMod[b * 6 * D + 2 * D + d] = sg; // gate1
      }
    const datt = this.buf("datt" + B + "_" + N, B * N * D);
    for (let b = 0; b < B; b++)
      for (let i = 0; i < N; i++) {
        const o = (b * N + i) * D;
        for (let d = 0; d < D; d++) datt[o + d] = dOut1[o + d] * md[b * 6 * D + 2 * D + d];
      }
    const da1 = this.attn.backward(datt)[0]; // dL/da1
    const dh1out = this.buf("dh1" + B + "_" + N, B * N * D);
    for (let b = 0; b < B; b++)
      for (let i = 0; i < N; i++) {
        const o = (b * N + i) * D;
        for (let d = 0; d < D; d++) {
          const a1v = da1[o + d];
          dh1out[o + d] = a1v * (1 + md[b * 6 * D + d]);
          dMod[b * 6 * D + D + d] += a1v; // shift1
          dMod[b * 6 * D + d] += a1v * this._h1.data[o + d]; // scale1
        }
      }
    const dxm = this.ln1.backward(dh1out)[0]; // dL/dx (attn path)
    const dx = new Float32Array(B * N * D);
    for (let i = 0; i < dx.length; i++) dx[i] = dOut1[i] + dxm[i];
    const dTemb = this.ada.backward(dMod)[0];
    accum(this.ada.inT[0], dTemb);
    return [dx];
  }
}

/* DiT block with an extra cross-attention sub-layer (9 modulation
 * vectors): self-attn → cross-attn(to ctx) → MLP. Used by TransDiff
 * (ctx = AR semantic features) and LaTtE-Flow group heads (ctx =
 * shared input tokens). ctx gradients are dropped when detachCtx. */
class DiTXBlock {
  constructor(D, heads, tH, ctxDim, name = "blk", detachCtx = false) {
    this.D = D;
    this.ada = new Linear(tH, 9 * D, { zeroInit: true, name: name + ".ada" });
    this.ln1 = new LayerNorm1d(D, name + ".ln1");
    this.attn = new SeqAttention(D, heads, { name: name + ".attn" });
    this.ln2 = new LayerNorm1d(D, name + ".ln2");
    this.ca = new SeqAttention(D, heads, { cross: true, ctxDim, detachCtx, name: name + ".ca" });
    this.ln3 = new LayerNorm1d(D, name + ".ln3");
    this.mlp = new SeqMLP(D, name + ".mlp");
    this.buf = bufCache();
  }
  fwd(x, temb, ctx) {
    const B = x.B, N = x.N, D = this.D;
    const mod = this.ada.fwd(temb);
    const md = mod.data;
    const h1 = this.ln1.fwd({ data: x.data, B: B * N, N: 1, D });
    const a1 = this.buf("a1" + B + "_" + N, B * N * D);
    for (let b = 0; b < B; b++)
      for (let i = 0; i < N; i++) {
        const o = (b * N + i) * D;
        for (let d = 0; d < D; d++) a1[o + d] = h1.data[o + d] * (1 + md[b * 9 * D + d]) + md[b * 9 * D + D + d];
      }
    const att = this.attn.fwd(ST(a1, B, N, D));
    const out1 = this.buf("o1" + B + "_" + N, B * N * D);
    for (let b = 0; b < B; b++)
      for (let i = 0; i < N; i++) {
        const o = (b * N + i) * D;
        for (let d = 0; d < D; d++) out1[o + d] = x.data[o + d] + md[b * 9 * D + 2 * D + d] * att.data[o + d];
      }
    const h2 = this.ln2.fwd({ data: out1, B: B * N, N: 1, D });
    const a2 = this.buf("a2" + B + "_" + N, B * N * D);
    for (let b = 0; b < B; b++)
      for (let i = 0; i < N; i++) {
        const o = (b * N + i) * D;
        for (let d = 0; d < D; d++) a2[o + d] = h2.data[o + d] * (1 + md[b * 9 * D + 3 * D + d]) + md[b * 9 * D + 4 * D + d];
      }
    const ca = this.ca.fwd(ST(a2, B, N, D), ctx);
    const out2 = this.buf("o2" + B + "_" + N, B * N * D);
    for (let b = 0; b < B; b++)
      for (let i = 0; i < N; i++) {
        const o = (b * N + i) * D;
        for (let d = 0; d < D; d++) out2[o + d] = out1[o + d] + md[b * 9 * D + 5 * D + d] * ca.data[o + d];
      }
    const h3 = this.ln3.fwd({ data: out2, B: B * N, N: 1, D });
    const a3 = this.buf("a3" + B + "_" + N, B * N * D);
    for (let b = 0; b < B; b++)
      for (let i = 0; i < N; i++) {
        const o = (b * N + i) * D;
        for (let d = 0; d < D; d++) a3[o + d] = h3.data[o + d] * (1 + md[b * 9 * D + 6 * D + d]) + md[b * 9 * D + 7 * D + d];
      }
    const mm = this.mlp.fwd(ST(a3, B, N, D));
    const out = this.buf("o3" + B + "_" + N, B * N * D);
    for (let b = 0; b < B; b++)
      for (let i = 0; i < N; i++) {
        const o = (b * N + i) * D;
        for (let d = 0; d < D; d++) out[o + d] = out2[o + d] + md[b * 9 * D + 8 * D + d] * mm.data[o + d];
      }
    this._x = x;
    this._ctx = ctx;
    this._h1 = h1; this._h2 = h2; this._h3 = h3;
    this._att = att; this._ca = ca; this._mm = mm;
    this._mod = mod;
    const t = ST(out, B, N, D);
    this.outT = t;
    this.inT = [x];
    return t;
  }
  backward(g, accum) {
    const B = this._x.B, N = this._x.N, D = this.D;
    const md = this._mod.data;
    const dMod = new Float32Array(B * 9 * D);
    const P = 9 * D;
    // ---- MLP branch: y = out2 + g3·mlp(mod3(ln3(out2))) ----
    for (let b = 0; b < B; b++)
      for (let d = 0; d < D; d++) {
        let sg = 0;
        for (let i = 0; i < N; i++) {
          const o = (b * N + i) * D;
          sg += g[o + d] * this._mm.data[o + d];
        }
        dMod[b * P + 8 * D + d] = sg; // gate3
      }
    const dmm = this.buf("dmm" + B + "_" + N, B * N * D);
    for (let b = 0; b < B; b++)
      for (let i = 0; i < N; i++) {
        const o = (b * N + i) * D;
        for (let d = 0; d < D; d++) dmm[o + d] = g[o + d] * md[b * P + 8 * D + d];
      }
    const da3 = this.mlp.backward(dmm); // dL/da3
    const dh3out = this.buf("dh3" + B + "_" + N, B * N * D);
    for (let b = 0; b < B; b++)
      for (let i = 0; i < N; i++) {
        const o = (b * N + i) * D;
        for (let d = 0; d < D; d++) {
          const a3v = da3[o + d];
          dh3out[o + d] = a3v * (1 + md[b * P + 6 * D + d]);
          dMod[b * P + 7 * D + d] += a3v; // shift3
          dMod[b * P + 6 * D + d] += a3v * this._h3.data[o + d]; // scale3
        }
      }
    const dOut2m = this.ln3.backward(dh3out)[0];
    const dOut2 = new Float32Array(B * N * D);
    for (let i = 0; i < dOut2.length; i++) dOut2[i] = g[i] + dOut2m[i];
    // ---- cross-attention branch: out2 = out1 + g2·ca(mod2(ln2(out1)), ctx) ----
    for (let b = 0; b < B; b++)
      for (let d = 0; d < D; d++) {
        let sg = 0;
        for (let i = 0; i < N; i++) {
          const o = (b * N + i) * D;
          sg += dOut2[o + d] * this._ca.data[o + d];
        }
        dMod[b * P + 5 * D + d] = sg; // gate2
      }
    const dca = this.buf("dca" + B + "_" + N, B * N * D);
    for (let b = 0; b < B; b++)
      for (let i = 0; i < N; i++) {
        const o = (b * N + i) * D;
        for (let d = 0; d < D; d++) dca[o + d] = dOut2[o + d] * md[b * P + 5 * D + d];
      }
    const caBack = this.ca.backward(dca);
    if (caBack[1]) accum(this._ctx, caBack[1]);
    const da2 = caBack[0]; // dL/da2
    const dh2out = this.buf("dh2" + B + "_" + N, B * N * D);
    for (let b = 0; b < B; b++)
      for (let i = 0; i < N; i++) {
        const o = (b * N + i) * D;
        for (let d = 0; d < D; d++) {
          const a2v = da2[o + d];
          dh2out[o + d] = a2v * (1 + md[b * P + 3 * D + d]);
          dMod[b * P + 4 * D + d] += a2v; // shift2
          dMod[b * P + 3 * D + d] += a2v * this._h2.data[o + d]; // scale2
        }
      }
    const dOut1m = this.ln2.backward(dh2out)[0];
    const dOut1 = new Float32Array(B * N * D);
    for (let i = 0; i < dOut1.length; i++) dOut1[i] = dOut2[i] + dOut1m[i];
    // ---- self-attention branch: out1 = x + g1·attn(mod1(ln1(x))) ----
    for (let b = 0; b < B; b++)
      for (let d = 0; d < D; d++) {
        let sg = 0;
        for (let i = 0; i < N; i++) {
          const o = (b * N + i) * D;
          sg += dOut1[o + d] * this._att.data[o + d];
        }
        dMod[b * P + 2 * D + d] = sg; // gate1
      }
    const datt = this.buf("datt" + B + "_" + N, B * N * D);
    for (let b = 0; b < B; b++)
      for (let i = 0; i < N; i++) {
        const o = (b * N + i) * D;
        for (let d = 0; d < D; d++) datt[o + d] = dOut1[o + d] * md[b * P + 2 * D + d];
      }
    const da1 = this.attn.backward(datt)[0]; // dL/da1
    const dh1out = this.buf("dh1" + B + "_" + N, B * N * D);
    for (let b = 0; b < B; b++)
      for (let i = 0; i < N; i++) {
        const o = (b * N + i) * D;
        for (let d = 0; d < D; d++) {
          const a1v = da1[o + d];
          dh1out[o + d] = a1v * (1 + md[b * P + d]);
          dMod[b * P + D + d] += a1v; // shift1
          dMod[b * P + d] += a1v * this._h1.data[o + d]; // scale1
        }
      }
    const dxm = this.ln1.backward(dh1out)[0];
    const dx = new Float32Array(B * N * D);
    for (let i = 0; i < dx.length; i++) dx[i] = dOut1[i] + dxm[i];
    const dTemb = this.ada.backward(dMod)[0];
    accum(this.ada.inT[0], dTemb);
    return [dx];
  }
}

/* ============================================================
 * FIXED SEMANTIC TOKENIZER (TransDiff / HART)
 * Each g×g cell of the image is averaged per channel and quantized
 * to `levels` intensity bins → one discrete token per cell
 * (vocabulary levels^C, e.g. 64 for RGB × 4 bins). Deterministic,
 * parameter-free, identical in the PyTorch kit.
 * ============================================================ */

function hybridGrid(size) {
  return size <= 8 ? 2 : 4;
}
function hybridPatch(size) {
  return size <= 8 ? 2 : 4;
}
const TOK_LEVELS = 4;

function tokenizeImages(x0, B, C, H, W, g) {
  const L = g * g;
  const cell = H / g;
  const V = Math.pow(TOK_LEVELS, C);
  const ids = new Int32Array(B * L);
  const perImg = C * H * W;
  const coarse = new Float32Array(B * perImg);
  const powLv = C === 3 ? [16, 4, 1] : [1];
  for (let b = 0; b < B; b++) {
    for (let gy = 0; gy < g; gy++)
      for (let gx = 0; gx < g; gx++) {
        const t = gy * g + gx;
        let id = 0;
        const vals = [];
        for (let c = 0; c < C; c++) {
          let s = 0;
          for (let y = 0; y < cell; y++)
            for (let x = 0; x < cell; x++)
              s += x0[b * perImg + (c * H + gy * cell + y) * W + gx * cell + x];
          const mean = s / (cell * cell);
          let lv = Math.floor(((mean + 1) / 2) * TOK_LEVELS);
          if (lv < 0) lv = 0;
          if (lv >= TOK_LEVELS) lv = TOK_LEVELS - 1;
          id += lv * powLv[c];
          vals.push(((lv + 0.5) / TOK_LEVELS) * 2 - 1);
        }
        ids[b * L + t] = id;
        for (let c = 0; c < C; c++)
          for (let y = 0; y < cell; y++)
            for (let x = 0; x < cell; x++)
              coarse[b * perImg + (c * H + gy * cell + y) * W + gx * cell + x] = vals[c];
      }
  }
  return { ids, coarse, V, L };
}

/* AR forward over [BOS, tokens...] — teacher forcing or a sampled prefix */
function arForwardIds(net, ids, B, len) {
  const x = net.arEmbed.fwd(ids, B, len);
  let h = net.arPos.fwd(x);
  for (const blk of net.arBlocks) h = blk.fwd(h);
  h = net.arLnF.fwd(h);
  const logits = seqLinear(net.arHead, h);
  return { hidden: h, logits };
}

/* autoregressive token sampling with temperature */
function arSampleTokens(net, batch, rng, temp) {
  const L = net.tokL;
  const V1 = net.vocab1;
  const ids = new Int32Array(batch * (L + 1));
  for (let b = 0; b < batch; b++) ids[b * (L + 1)] = V1 - 1; // BOS
  const probs = new Float64Array(V1);
  for (let pos = 1; pos <= L; pos++) {
    FWD_PASS++;
    const { logits } = arForwardIds(net, ids, batch, pos);
    for (let b = 0; b < batch; b++) {
      const off = b * pos * V1 + (pos - 1) * V1;
      let mx = -Infinity;
      for (let v = 0; v < V1; v++) {
        const s = logits.data[off + v] / temp;
        probs[v] = s;
        if (s > mx) mx = s;
      }
      let sum = 0;
      for (let v = 0; v < V1; v++) {
        probs[v] = Math.exp(probs[v] - mx);
        sum += probs[v];
      }
      let r = rng() * sum;
      let pick = V1 - 1;
      for (let v = 0; v < V1; v++) {
        r -= probs[v];
        if (r <= 0) {
          pick = v;
          break;
        }
      }
      ids[b * (L + 1) + pos] = pick;
    }
  }
  return ids;
}

/* build an AR stage (shared by TransDiff + HART) */
function buildARStage(layers, m, W, g) {
  const C = m.channels;
  const L = g * g;
  const V = Math.pow(TOK_LEVELS, C);
  const V1 = V + 1;
  const arDepth = Math.max(1, m.hybrid.arDepth);
  let heads = m.hybrid.heads;
  if (W % heads !== 0) heads = 1;
  const arEmbed = new TokenEmbedding(V1, W, "ar.embed");
  const arPos = new PosEmbAdd(L + 1, W, "ar.pos");
  const arBlocks = [];
  for (let i = 0; i < arDepth; i++) arBlocks.push(new ARBlock(W, heads, "ar.blocks." + i));
  const arLnF = new LayerNorm1d(W, "ar.lnF");
  const arHead = new Linear(W, V1, { name: "ar.head" });
  layers.push(arEmbed, arPos, ...arBlocks, arLnF, arHead);
  return { arEmbed, arPos, arBlocks, arLnF, arHead, arDim: W, tokL: L, vocab1: V1 };
}

/* time MLP shared shape: temb.1 → SiLU → temb.2 */
function buildTimeMLP(layers, m, W, prefix) {
  const t1 = new Linear(m.timeEmbDim, W, { name: prefix + ".temb.1" });
  const silu = new SiLU();
  const t2 = new Linear(W, W, { name: prefix + ".temb.2" });
  layers.push(t1, silu, t2);
  return { t1, silu, t2 };
}
function timeMLPFwd(tm, tScaleArr, D, B) {
  const feat = { data: sinusoidalFeat(tScaleArr, D, B), B, C: D, H: 1, W: 1 };
  return tm.t2.fwd(tm.silu.fwd(tm.t1.fwd(feat)));
}

/* ============================================================
 * ARCHITECTURE 1 — TransDiff
 * AR Transformer (semantic encoder) + flow-matching DiT decoder
 * conditioned via cross-attention on the AR hidden states.
 * ============================================================ */

function buildTransDiff(cfg) {
  const m = cfg.model;
  const layers = [];
  const hy = m.hybrid;
  const W = hy.width;
  let heads = hy.heads;
  if (W % heads !== 0) heads = 1;
  const size = m.imgSize;
  const p = hybridPatch(size);
  const Ntok = (size / p) * (size / p);
  const g = hybridGrid(size);

  const ar = buildARStage(layers, m, W, g);
  const tm = buildTimeMLP(layers, m, W, "dit");
  const din = new Linear(m.channels * p * p, W, { name: "dit.in" });
  const dpos = new PosEmbAdd(Ntok, W, "dit.pos");
  const blocks = [];
  // ctx = AR hidden states, NOT detached — the AR encoder trains jointly
  // from the CE loss AND the decoder's cross-attention conditioning
  // (end-to-end differentiable, like the paper's design)
  for (let i = 0; i < hy.depth; i++) blocks.push(new DiTXBlock(W, heads, W, W, "dit.blocks." + i, false));
  const dlnF = new LayerNorm1d(W, "dit.lnF");
  const dout = new Linear(W, m.channels * p * p, { zeroInit: true, name: "dit.out" });
  const patchIn = new Patchify(p);
  const patchOut = new Unpatchify(p);
  layers.push(din, dpos, ...blocks, dlnF, dout, patchIn, patchOut);

  return {
    cfg, layers, arDim: W, ...ar, grid: g,
    patchIn, patchOut, din, dpos, blocks, dlnF, dout, tm,
    imgSize: size, channels: m.channels, patch: p, ntok: Ntok,
    arForward(ids, B, len) {
      return arForwardIds(this, ids, B, len);
    },
    /* DiT decoder forward: xt image + continuous t∈[0,1] + AR ctx */
    diffForward(xtArr, tArr, ctxHidden, B) {
      FWD_PASS++;
      const img = T(Float32Array.from(xtArr), B, this.channels, this.imgSize, this.imgSize);
      const toks = this.patchIn.fwd(img);
      let h = this.dpos.fwd(this.din.fwd(toks));
      const temb = timeMLPFwd(this.tm, tArr.map((v) => v * 1000), m.timeEmbDim, B);
      for (const blk of this.blocks) h = blk.fwd(h, temb, ctxHidden);
      h = this.dlnF.fwd(h);
      return this.patchOut.fwd(this.dout.fwd(h));
    },
  };
}

const AR_CE_WEIGHT = 0.1;

function transdiffTrainLoss(x0, B, backward) {
  const net = S.net;
  const m = S.cfg.model;
  const perImg = m.channels * m.imgSize * m.imgSize;
  if (backward) zeroGrads();
  const tok = tokenizeImages(x0, B, m.channels, m.imgSize, m.imgSize, net.grid);
  // ---- Stage A: teacher-forced AR transformer ----
  FWD_PASS++;
  const L = net.tokL;
  const seq = new Int32Array(B * (L + 1));
  for (let b = 0; b < B; b++) {
    seq[b * (L + 1)] = net.vocab1 - 1;
    for (let i = 0; i < L; i++) seq[b * (L + 1) + 1 + i] = tok.ids[b * L + i];
  }
  const { logits, hidden } = arForwardIds(net, seq, B, L + 1);
  const V1 = net.vocab1;
  let ce = 0;
  const dLog = new Float32Array(B * (L + 1) * V1);
  const ceScale = AR_CE_WEIGHT / (B * L); // CE enters the loss weighted
  for (let b = 0; b < B; b++) {
    for (let i = 0; i < L; i++) {
      const row = (b * (L + 1) + i) * V1;
      let mx = -Infinity;
      for (let v = 0; v < V1; v++) if (logits.data[row + v] > mx) mx = logits.data[row + v];
      let sum = 0;
      for (let v = 0; v < V1; v++) sum += Math.exp(logits.data[row + v] - mx);
      const target = tok.ids[b * L + i];
      ce += -Math.log(Math.max(Math.exp(logits.data[row + target] - mx) / sum, 1e-9));
      for (let v = 0; v < V1; v++) dLog[row + v] = (Math.exp(logits.data[row + v] - mx) / sum) * ceScale;
      dLog[row + target] -= ceScale;
    }
  }
  ce /= B * L;
  // ---- Stage B: flow matching conditioned on AR features ----
  const tArr = new Float32Array(B);
  const xt = new Float32Array(B * perImg);
  const vTar = new Float32Array(B * perImg);
  for (let b = 0; b < B; b++) {
    const t = S.trainRng();
    tArr[b] = t;
    for (let i = 0; i < perImg; i++) {
      const e = gauss(S.trainRng);
      xt[b * perImg + i] = (1 - t) * e + t * x0[b * perImg + i];
      vTar[b * perImg + i] = x0[b * perImg + i] - e;
    }
  }
  const vPred = net.diffForward(xt, tArr, hidden, B);
  let vmse = 0;
  const dV = new Float32Array(B * perImg);
  for (let i = 0; i < B * perImg; i++) {
    const d = vPred.data[i] - vTar[i];
    vmse += d * d;
    dV[i] = (2 * d) / (B * perImg);
  }
  vmse /= B * perImg;
  if (backward) {
    netBackward(net, vPred, dV);
    netBackward(net, logits, dLog);
  }
  return { loss: vmse + AR_CE_WEIGHT * ce, parts: { diffusion: vmse, ar: ce } };
}

function transdiffSampler(opts) {
  const { batch, steps, seed, useEMA, wantTraj, trajPoints } = opts;
  const net = S.net;
  const m = S.cfg.model;
  const perImg = m.channels * m.imgSize * m.imgSize;
  const rng = mulberry32(seed >>> 0 || 1);
  const K = Math.max(2, trajPoints || 6);
  const captureIdx = new Set();
  for (let j = 0; j < K; j++) captureIdx.add(Math.round((j * (steps - 1)) / (K - 1)));
  const traj = wantTraj ? new Float32Array(K * perImg) : null;
  const x0s = wantTraj ? new Float32Array(K * perImg) : null;
  const t0 = now();
  let captured = 0;
  const grid = new Float32Array(batch * perImg);
  withWeights(useEMA ? "ema" : "raw", () => {
    PHASE = "eval";
    // Stage A: sample semantic tokens, encode to features
    const ids = arSampleTokens(net, batch, rng, 0.9);
    FWD_PASS++;
    const { hidden } = arForwardIds(net, ids, batch, net.tokL + 1);
    // Stage B: Euler flow integration
    const x = new Float32Array(batch * perImg);
    for (let i = 0; i < x.length; i++) x[i] = gauss(rng);
    const tArr = new Float32Array(batch);
    for (let s = 0; s < steps; s++) {
      const t = (s + 0.5) / steps;
      tArr.fill(t);
      const v = net.diffForward(x, tArr, hidden, batch);
      if (wantTraj && captureIdx.has(s)) {
        for (let i = 0; i < perImg; i++) {
          x0s[captured * perImg + i] = x[i] + (1 - t) * v.data[i];
          traj[captured * perImg + i] = x[i];
        }
        captured++;
      }
      for (let i = 0; i < x.length; i++) x[i] += v.data[i] / steps;
    }
    grid.set(x);
  });
  return { grid, traj, x0s, seconds: (now() - t0) / 1000, trajPoints: wantTraj ? captured : 0 };
}

/* ============================================================
 * ARCHITECTURE 2 — HART
 * AR Transformer over discrete tokens + tiny residual diffusion
 * MLP that refines the continuous leftover detail in 8 steps.
 * ============================================================ */

function buildHART(cfg) {
  const m = cfg.model;
  const layers = [];
  const hy = m.hybrid;
  const W = hy.width;
  const size = m.imgSize;
  const g = hybridGrid(size);
  const perImg = m.channels * size * size;
  const hid = 2 * W;

  const ar = buildARStage(layers, m, W, g);
  const tm = buildTimeMLP(layers, m, W, "rd");
  const cond = new Linear(W, W, { name: "rd.cond" });
  const fcIn = new Linear(perImg + 2 * W, hid, { name: "rd.fcIn" });
  const silu1 = new SiLU();
  const fcMid = new Linear(hid, hid, { name: "rd.fcMid" });
  const silu2 = new SiLU();
  const out = new Linear(hid, perImg, { zeroInit: true, name: "rd.out" });
  layers.push(cond, fcIn, silu1, fcMid, silu2, out);

  return {
    cfg, layers, arDim: W, ...ar, perImg, hid, grid: g,
    tm, cond, fcIn, silu1, fcMid, silu2, out,
    arForward(ids, B, len) {
      return arForwardIds(this, ids, B, len);
    },
    /* residual diffusion MLP: r_t + AR cond + time → predicted ε */
    resForward(rtArr, ts, condVec, B) {
      FWD_PASS++;
      const temb = timeMLPFwd(this.tm, ts, m.timeEmbDim, B);
      const condInT = { data: condVec, B, C: this.arDim, H: 1, W: 1 };
      const c = this.cond.fwd(condInT);
      const inD = this.perImg + 2 * W;
      const inp = new Float32Array(B * inD);
      for (let b = 0; b < B; b++) {
        inp.set(rtArr.subarray(b * this.perImg, (b + 1) * this.perImg), b * inD);
        inp.set(c.data.subarray(b * W, (b + 1) * W), b * inD + this.perImg);
        inp.set(temb.data.subarray(b * W, (b + 1) * W), b * inD + this.perImg + W);
      }
      const inT = { data: inp, B, C: inD, H: 1, W: 1 };
      this.lastInT = inT;
      this.lastCondT = c;
      this.lastCondInT = condInT;
      this.lastTembT = temb;
      const h1 = this.fcIn.fwd(inT);
      const a1 = this.silu1.fwd(h1);
      const h2 = this.fcMid.fwd(a1);
      const a2 = this.silu2.fwd(h2);
      return this.out.fwd(a2);
    },
  };
}

function hartTrainLoss(x0, B, backward) {
  const net = S.net;
  const m = S.cfg.model;
  const perImg = net.perImg;
  if (backward) zeroGrads();
  const tok = tokenizeImages(x0, B, m.channels, m.imgSize, m.imgSize, net.grid);
  // residual = x0 − coarse decode of the tokens
  const res = new Float32Array(B * perImg);
  for (let i = 0; i < B * perImg; i++) res[i] = x0[i] - tok.coarse[i];
  // ---- AR stage (teacher forcing) ----
  FWD_PASS++;
  const L = net.tokL;
  const seq = new Int32Array(B * (L + 1));
  for (let b = 0; b < B; b++) {
    seq[b * (L + 1)] = net.vocab1 - 1;
    for (let i = 0; i < L; i++) seq[b * (L + 1) + 1 + i] = tok.ids[b * L + i];
  }
  const { logits, hidden } = arForwardIds(net, seq, B, L + 1);
  const V1 = net.vocab1;
  let ce = 0;
  const dLog = new Float32Array(B * (L + 1) * V1);
  const ceScale = AR_CE_WEIGHT / (B * L); // CE enters the loss weighted
  for (let b = 0; b < B; b++)
    for (let i = 0; i < L; i++) {
      const row = (b * (L + 1) + i) * V1;
      let mx = -Infinity;
      for (let v = 0; v < V1; v++) if (logits.data[row + v] > mx) mx = logits.data[row + v];
      let sum = 0;
      for (let v = 0; v < V1; v++) sum += Math.exp(logits.data[row + v] - mx);
      const target = tok.ids[b * L + i];
      ce += -Math.log(Math.max(Math.exp(logits.data[row + target] - mx) / sum, 1e-9));
      for (let v = 0; v < V1; v++) dLog[row + v] = (Math.exp(logits.data[row + v] - mx) / sum) * ceScale;
      dLog[row + target] -= ceScale;
    }
  ce /= B * L;
  // detached conditioning vector = last AR hidden state
  const condVec = new Float32Array(B * net.arDim);
  for (let b = 0; b < B; b++)
    for (let d = 0; d < net.arDim; d++) condVec[b * net.arDim + d] = hidden.data[(b * (L + 1) + L) * net.arDim + d];
  // ---- residual diffusion MLP ----
  const ts = new Float32Array(B);
  const eps = new Float32Array(B * perImg);
  const rt = new Float32Array(B * perImg);
  const Tn = S.sched.T, ab = S.sched.ab;
  for (let b = 0; b < B; b++) {
    ts[b] = 1 + Math.floor(S.trainRng() * Tn);
    const sa = Math.sqrt(ab[ts[b]]), sb = Math.sqrt(1 - ab[ts[b]]);
    for (let i = 0; i < perImg; i++) {
      const e = gauss(S.trainRng);
      eps[b * perImg + i] = e;
      rt[b * perImg + i] = sa * res[b * perImg + i] + sb * e;
    }
  }
  const pred = net.resForward(rt, ts, condVec, B);
  let rmse = 0;
  const dP = new Float32Array(B * perImg);
  for (let i = 0; i < B * perImg; i++) {
    const d = pred.data[i] - eps[i];
    rmse += d * d;
    dP[i] = (2 * d) / (B * perImg);
  }
  rmse /= B * perImg;
  if (backward) {
    // the MLP input concatenates [r_t | cond | temb] into a fresh array —
    // collect its gradient and route the cond/temb slices back into their
    // producer tensors so the walk continues through rd.cond / rd.temb.
    // The cond slice additionally seeds the AR graph at the last hidden
    // position — the residual MLP trains the AR encoder jointly.
    const dIn = netBackward(net, pred, dP, net.lastInT);
    if (dIn) {
      const dCond = new Float32Array(B * net.arDim);
      const dTemb = new Float32Array(B * net.arDim);
      for (let b = 0; b < B; b++) {
        const base = b * (net.perImg + 2 * net.arDim);
        for (let d = 0; d < net.arDim; d++) {
          dCond[b * net.arDim + d] = dIn[base + net.perImg + d];
          dTemb[b * net.arDim + d] = dIn[base + net.perImg + net.arDim + d];
        }
      }
      if (net.lastCondT) {
        // ∂rmse/∂cond-output → through rd.cond → ∂rmse/∂condVec (= ∂rmse/∂hidden[:, L])
        const dCondVec = netBackward(net, net.lastCondT, dCond, net.lastCondInT);
        if (dCondVec) {
          const dHidden = new Float32Array(B * (L + 1) * net.arDim);
          for (let b = 0; b < B; b++)
            for (let d = 0; d < net.arDim; d++)
              dHidden[(b * (L + 1) + L) * net.arDim + d] = dCondVec[b * net.arDim + d];
          netBackward(net, hidden, dHidden);
        }
      }
      if (net.lastTembT) netBackward(net, net.lastTembT, dTemb);
    }
    netBackward(net, logits, dLog);
  }
  return { loss: rmse + AR_CE_WEIGHT * ce, parts: { diffusion: rmse, ar: ce } };
}

function hartSampler(opts) {
  const { batch, steps, seed, useEMA, wantTraj, trajPoints, sampler, eta } = opts;
  const net = S.net;
  const m = S.cfg.model;
  const perImg = net.perImg;
  const rng = mulberry32(seed >>> 0 || 1);
  const Tn = S.sched.T, ab = S.sched.ab;
  const K = Math.max(2, trajPoints || 6);
  const captureIdx = new Set();
  for (let j = 0; j < K; j++) captureIdx.add(Math.round((j * (steps - 1)) / (K - 1)));
  const traj = wantTraj ? new Float32Array(K * perImg) : null;
  const x0s = wantTraj ? new Float32Array(K * perImg) : null;
  const useEta = sampler === "ddpm" ? 1 : eta;
  const t0 = now();
  let captured = 0;
  const grid = new Float32Array(batch * perImg);
  withWeights(useEMA ? "ema" : "raw", () => {
    PHASE = "eval";
    // Stage A/B: sample tokens → coarse image, encode conditioning
    const ids = arSampleTokens(net, batch, rng, 0.9);
    FWD_PASS++;
    const { hidden } = arForwardIds(net, ids, batch, net.tokL + 1);
    const tok = { ids, L: net.tokL };
    const coarse = new Float32Array(batch * perImg);
    const g = net.grid;
    const cell = m.imgSize / g;
    const C = m.channels;
    const powLv = C === 3 ? [16, 4, 1] : [1];
    for (let b = 0; b < batch; b++)
      for (let gy = 0; gy < g; gy++)
        for (let gx = 0; gx < g; gx++) {
          const id = ids[b * (tok.L + 1) + 1 + gy * g + gx];
          const vals = [];
          for (let c = 0; c < C; c++) {
            const lv = Math.floor(id / powLv[c]) % TOK_LEVELS;
            vals.push(((lv + 0.5) / TOK_LEVELS) * 2 - 1);
          }
          for (let c = 0; c < C; c++)
            for (let y = 0; y < cell; y++)
              for (let x = 0; x < cell; x++)
                coarse[b * perImg + (c * m.imgSize + gy * cell + y) * m.imgSize + gx * cell + x] = vals[c];
        }
    const condVec = new Float32Array(batch * net.arDim);
    for (let b = 0; b < batch; b++)
      for (let d = 0; d < net.arDim; d++) condVec[b * net.arDim + d] = hidden.data[(b * (tok.L + 1) + tok.L) * net.arDim + d];
    // Stage C: residual diffusion with the shared DDIM/DDPM loop
    const x = new Float32Array(batch * perImg);
    for (let i = 0; i < x.length; i++) x[i] = gauss(rng);
    const ts = new Float32Array(batch);
    for (let s = steps - 1; s >= 0; s--) {
      const tCur = Math.max(1, Math.round(((s + 1) * Tn) / steps));
      const tPrev = s > 0 ? Math.max(0, Math.round((s * Tn) / steps)) : 0;
      const abCur = ab[tCur];
      const abPrev = tPrev > 0 ? ab[tPrev] : 1;
      ts.fill(tCur);
      const pred = net.resForward(x, ts, condVec, batch);
      const wantCap = wantTraj && captureIdx.has(s);
      const sa = Math.sqrt(abCur), sb = Math.sqrt(1 - abCur);
      if (wantCap) for (let i = 0; i < perImg; i++) x0s[captured * perImg + i] = coarse[i] + (x[i] - sb * pred.data[i]) / sa;
      const sigma = useEta > 0 ? useEta * Math.sqrt((1 - abPrev) / (1 - abCur)) * Math.sqrt(Math.max(0, 1 - abCur / abPrev)) : 0;
      const saP = Math.sqrt(abPrev);
      const sbP = Math.sqrt(Math.max(0, 1 - abPrev - sigma * sigma));
      for (let i = 0; i < batch * perImg; i++) {
        const x0h = (x[i] - sb * pred.data[i]) / sa;
        const z = sigma > 0 && s > 0 ? gauss(rng) : 0;
        x[i] = saP * x0h + sbP * pred.data[i] + sigma * z;
      }
      if (wantCap) {
        for (let i = 0; i < perImg; i++) traj[captured * perImg + i] = coarse[i] + x[i];
        captured++;
      }
    }
    for (let i = 0; i < batch * perImg; i++) grid[i] = coarse[i] + x[i];
  });
  return { grid, traj, x0s, seconds: (now() - t0) / 1000, trajPoints: wantTraj ? captured : 0 };
}

/* ============================================================
 * ARCHITECTURE 3 — Hi-DiT
 * One shared DiT backbone, two input streams: a coarse latent
 * stream (always on) and a pixel stream injected only in the
 * low-noise regime (t < τ). Dual output heads; the pixel head
 * predicts a high-frequency detail residual.
 * ============================================================ */

function buildHiDiT(cfg) {
  const m = cfg.model;
  const layers = [];
  const hy = m.hybrid;
  const W = hy.width;
  let heads = hy.heads;
  if (W % heads !== 0) heads = 1;
  const size = m.imgSize;
  const pLat = size <= 8 ? 2 : size <= 16 ? 4 : 8;
  const pPix = pLat / 2;
  const Nlat = (size / pLat) * (size / pLat);
  const Npix = (size / pPix) * (size / pPix);

  const tm = buildTimeMLP(layers, m, W, "dit");
  const latIn = new Linear(m.channels * pLat * pLat, W, { name: "lat.in" });
  const latPos = new PosEmbAdd(Nlat, W, "lat.pos");
  const pixIn = new Linear(m.channels * pPix * pPix, W, { name: "pix.in" });
  const pixPos = new PosEmbAdd(Npix, W, "pix.pos");
  const blocks = [];
  for (let i = 0; i < hy.depth; i++) blocks.push(new DiTBlock(W, heads, W, "dit.blocks." + i));
  const latOut = new Linear(W, m.channels * pLat * pLat, { zeroInit: true, name: "lat.out" });
  const pixOut = new Linear(W, m.channels * pPix * pPix, { zeroInit: true, name: "pix.out" });
  const latPatchIn = new Patchify(pLat);
  const pixPatchIn = new Patchify(pPix);
  const latPatchOut = new Unpatchify(pLat);
  const pixPatchOut = new Unpatchify(pPix);
  const catSeq = new ConcatSeq();
  const splitSeq = new SplitSeq(Nlat);
  const addEps = new Add();
  layers.push(latIn, latPos, pixIn, pixPos, ...blocks, latOut, pixOut, latPatchIn, pixPatchIn, latPatchOut, pixPatchOut, catSeq, splitSeq, addEps);

  return {
    cfg, layers, W, heads, pLat, pPix, Nlat, Npix, tau: hy.tau, tm,
    latIn, latPos, pixIn, pixPos, blocks, latOut, pixOut,
    latPatchIn, pixPatchIn, latPatchOut, pixPatchOut, catSeq, splitSeq, addEps,
    channels: m.channels, imgSize: size,
    fwd(x, ts) {
      FWD_PASS++;
      const B = x.B;
      const Tn = S.sched.T;
      const gateOn = ts[0] / Tn < this.tau;
      const temb = timeMLPFwd(this.tm, ts, m.timeEmbDim, B);
      const latToks = this.latPatchIn.fwd(x);
      let h = this.latPos.fwd(this.latIn.fwd(latToks));
      if (gateOn) {
        const pixToks = this.pixPatchIn.fwd(x);
        const pt = this.pixPos.fwd(this.pixIn.fwd(pixToks));
        h = this.catSeq.fwd(h, pt);
      }
      for (const blk of this.blocks) h = blk.fwd(h, temb);
      const latFinal = gateOn ? this.splitSeq.fwd(h) : h;
      const epsMain = this.latPatchOut.fwd(this.latOut.fwd(latFinal));
      if (!gateOn) return epsMain;
      const pixFinal = this.splitSeq.outT2;
      const epsDetail = this.pixPatchOut.fwd(this.pixOut.fwd(pixFinal));
      return this.addEps.fwd(epsMain, epsDetail);
    },
  };
}

function hiditTrainLoss(x0, B, backward) {
  const net = S.net;
  const m = S.cfg.model;
  const perImg = m.channels * m.imgSize * m.imgSize;
  if (backward) zeroGrads();
  // one t per batch (the pixel stream changes the token count, so the
  // whole batch shares a noise level each step)
  const ts = new Float32Array(B);
  const tB = 1 + Math.floor(S.trainRng() * S.sched.T);
  ts.fill(tB);
  const eps = new Float32Array(B * perImg);
  const xt = new Float32Array(B * perImg);
  const ab = S.sched.ab[tB];
  const sa = Math.sqrt(ab), sb = Math.sqrt(1 - ab);
  for (let i = 0; i < B * perImg; i++) {
    const e = gauss(S.trainRng);
    eps[i] = e;
    xt[i] = sa * x0[i] + sb * e;
  }
  const pred = net.fwd(T(xt, B, m.channels, m.imgSize, m.imgSize), ts);
  let loss = 0;
  const dP = new Float32Array(B * perImg);
  for (let i = 0; i < B * perImg; i++) {
    const d = pred.data[i] - eps[i];
    loss += d * d;
    dP[i] = (2 * d) / (B * perImg);
  }
  loss /= B * perImg;
  if (backward) netBackward(net, pred, dP);
  return { loss };
}

/* ============================================================
 * ARCHITECTURE 4 — LaTtE-Flow
 * Flow matching distributed across contiguous groups of DiT
 * layers — each expert group owns a timestep interval; only the
 * active group runs per sampling step. Group heads cross-attend
 * to the shared input tokens (timestep-conditioned residual
 * attention) for cross-group coherence.
 * ============================================================ */

function buildLaTTE(cfg) {
  const m = cfg.model;
  const layers = [];
  const hy = m.hybrid;
  const W = hy.width;
  let heads = hy.heads;
  if (W % heads !== 0) heads = 1;
  const size = m.imgSize;
  const p = hybridPatch(size);
  const Ntok = (size / p) * (size / p);
  const K = Math.max(2, Math.min(4, hy.groups));
  const bpg = Math.max(1, Math.ceil(Math.max(1, hy.depth) / K));

  const tm = buildTimeMLP(layers, m, W, "lf");
  const din = new Linear(m.channels * p * p, W, { name: "lf.in" });
  const dpos = new PosEmbAdd(Ntok, W, "lf.pos");
  const groups = [];
  for (let k = 0; k < K; k++) {
    const grp = [];
    for (let j = 0; j < bpg; j++) {
      const nm = "lf.g" + k + ".b" + j;
      grp.push(j === 0 ? new DiTXBlock(W, heads, W, W, nm, false) : new DiTBlock(W, heads, W, nm));
    }
    groups.push(grp);
  }
  const dlnF = new LayerNorm1d(W, "lf.lnF");
  const dout = new Linear(W, m.channels * p * p, { zeroInit: true, name: "lf.out" });
  const patchIn = new Patchify(p);
  const patchOut = new Unpatchify(p);
  layers.push(din, dpos, ...groups.flat(), dlnF, dout, patchIn, patchOut);

  return {
    cfg, layers, W, heads, K, bpg, ntok: Ntok, patch: p,
    tm, din, dpos, groups, dlnF, dout, patchIn, patchOut,
    channels: m.channels, imgSize: size,
    groupOfT(t) {
      const k = Math.floor(t * this.K);
      return k < 0 ? 0 : k >= this.K ? this.K - 1 : k;
    },
    fwd(x, tArr) {
      FWD_PASS++;
      const B = x.B;
      const toks = this.patchIn.fwd(x);
      const h0 = this.dpos.fwd(this.din.fwd(toks));
      const temb = timeMLPFwd(this.tm, tArr.map((v) => v * 1000), m.timeEmbDim, B);
      const grp = this.groups[this.groupOfT(tArr[0])];
      let h = h0;
      for (const blk of grp) h = blk.fwd(h, temb, h0);
      h = this.dlnF.fwd(h);
      return this.patchOut.fwd(this.dout.fwd(h));
    },
  };
}

function latteTrainLoss(x0, B, backward) {
  const net = S.net;
  const m = S.cfg.model;
  const perImg = m.channels * m.imgSize * m.imgSize;
  if (backward) zeroGrads();
  // one t per batch — it selects the expert group
  const t = S.trainRng();
  const tArr = new Float32Array(B).fill(t);
  const xt = new Float32Array(B * perImg);
  const vTar = new Float32Array(B * perImg);
  for (let i = 0; i < B * perImg; i++) {
    const e = gauss(S.trainRng);
    xt[i] = (1 - t) * e + t * x0[i];
    vTar[i] = x0[i] - e;
  }
  const pred = net.fwd(T(xt, B, m.channels, m.imgSize, m.imgSize), tArr);
  let loss = 0;
  const dP = new Float32Array(B * perImg);
  for (let i = 0; i < B * perImg; i++) {
    const d = pred.data[i] - vTar[i];
    loss += d * d;
    dP[i] = (2 * d) / (B * perImg);
  }
  loss /= B * perImg;
  if (backward) netBackward(net, pred, dP);
  return { loss };
}

function latteSampler(opts) {
  const { batch, steps, seed, useEMA, wantTraj, trajPoints } = opts;
  const net = S.net;
  const m = S.cfg.model;
  const perImg = m.channels * m.imgSize * m.imgSize;
  const rng = mulberry32(seed >>> 0 || 1);
  const K = Math.max(2, trajPoints || 6);
  const captureIdx = new Set();
  for (let j = 0; j < K; j++) captureIdx.add(Math.round((j * (steps - 1)) / (K - 1)));
  const traj = wantTraj ? new Float32Array(K * perImg) : null;
  const x0s = wantTraj ? new Float32Array(K * perImg) : null;
  const t0 = now();
  let captured = 0;
  const grid = new Float32Array(batch * perImg);
  withWeights(useEMA ? "ema" : "raw", () => {
    PHASE = "eval";
    const x = new Float32Array(batch * perImg);
    for (let i = 0; i < x.length; i++) x[i] = gauss(rng);
    const tArr = new Float32Array(batch);
    for (let s = 0; s < steps; s++) {
      const t = (s + 0.5) / steps;
      tArr.fill(t);
      const v = net.fwd(T(Float32Array.from(x), batch, m.channels, m.imgSize, m.imgSize), tArr);
      if (wantTraj && captureIdx.has(s)) {
        for (let i = 0; i < perImg; i++) {
          x0s[captured * perImg + i] = x[i] + (1 - t) * v.data[i];
          traj[captured * perImg + i] = x[i];
        }
        captured++;
      }
      for (let i = 0; i < x.length; i++) x[i] += v.data[i] / steps;
    }
    grid.set(x);
  });
  return { grid, traj, x0s, seconds: (now() - t0) / 1000, trajPoints: wantTraj ? captured : 0 };
}

/* ============================================================
 * ARCHITECTURE 5 — GAD (Generative Adversarial Diffusion)
 * A single U-Net is BOTH generator and discriminator: the shared
 * backbone denoises (G branch, ε head) and a light D head reads
 * the backbone features of real images vs the model's own
 * denoised estimates. LSGAN objective; gradients from both
 * branches accumulate in the same weights before each update.
 * Cost: ~3 extra forward/backward passes per step.
 * ============================================================ */

function buildGAD(cfg) {
  const unet = buildUNet(cfg);
  const layers = unet.layers;
  const chs0 = unet.chs[0];
  const dH1 = new Conv2d(chs0, 4, 3, { stride: 2, pad: 1, name: "d.h1" });
  const dSilu = new SiLU();
  const dPool = new MeanPool();
  const dH2 = new Linear(4, 1, { name: "d.h2" });
  layers.push(dH1, dSilu, dPool, dH2);
  return {
    ...unet,
    layers,
    dH1, dSilu, dPool, dH2,
    /* discriminator branch: run the backbone, read pre-head features */
    dHeadForward(x, ts) {
      FWD_PASS++;
      this.fwd(x, ts);
      const h = this.getLastH();
      const c = this.dH1.fwd(h);
      const a = this.dSilu.fwd(c);
      const pooled = this.dPool.fwd(a);
      return this.dH2.fwd(pooled);
    },
  };
}

function gadTrainLoss(x0, B, backward, frozenFake, checkMode, onlyMode) {
  const net = S.net;
  const m = S.cfg.model;
  const perImg = m.channels * m.imgSize * m.imgSize;
  if (backward) zeroGrads();
  const Tn = S.sched.T, ab = S.sched.ab;
  const ts = new Float32Array(B);
  const eps = new Float32Array(B * perImg);
  const xt = new Float32Array(B * perImg);
  forwardDiffuse(x0, xt, eps, ts, B, perImg);
  const lam = (m.hybrid && m.hybrid.advWeight) || 0;
  // ---- G branch: diffusion loss on x_t ----
  FWD_PASS++;
  const pred = net.fwd(T(xt, B, m.channels, m.imgSize, m.imgSize), ts);
  const numel = B * perImg;
  let lDiff = 0;
  const dPred = new Float32Array(numel);
  for (let i = 0; i < numel; i++) {
    const d = pred.data[i] - eps[i];
    lDiff += d * d;
    dPred[i] = (2 * d) / numel;
  }
  lDiff /= numel;
  if (backward && onlyMode !== "c" && onlyMode !== "d") netBackward(net, pred, dPred);
  let lAdv = 0;
  let lCv = 0, lDv = 0;
  let x0h = null; // denoised estimate — hoisted so it can be returned for the check
  if (lam > 0 && B >= 2 && onlyMode !== "diff") {
    const H = B >> 1;
    // denoised estimate per sample (closed form from the predicted epsilon)
    x0h = new Float32Array(H * perImg);
    const saB = new Float32Array(H), sbB = new Float32Array(H);
    for (let b = 0; b < H; b++) {
      const sa = Math.sqrt(ab[ts[b]]), sb = Math.sqrt(1 - ab[ts[b]]);
      saB[b] = sa;
      sbB[b] = sb;
      for (let i = 0; i < perImg; i++) x0h[b * perImg + i] = (xt[b * perImg + i] - sb * pred.data[b * perImg + i]) / sa;
    }
    const tsH = new Float32Array(H);
    for (let b = 0; b < H; b++) tsH[b] = ts[b];
    // ---- generator direction: fool the D head with x0̂ (grads flow
    // through the D-branch pass AND back into ε̂ via the closed form).
    // In checkMode the fake input is frozen so the numeric gradient of
    // the same detached objective can be compared exactly. ----
    const fakeC = checkMode && frozenFake ? frozenFake : x0h;
    const fakeT = T(Float32Array.from(fakeC), H, m.channels, m.imgSize, m.imgSize);
    const logitsC = net.dHeadForward(fakeT, tsH);
    let lC = 0;
    const dLogC = new Float32Array(H);
    for (let b = 0; b < H; b++) {
      const Dv = logitsC.data[b];
      lC += (Dv - 1) * (Dv - 1);
      dLogC[b] = (2 * lam * (Dv - 1)) / H;
    }
    lC /= H;
    if (backward && onlyMode !== "d") {
      const dIn = netBackward(net, logitsC, dLogC, fakeT);
      if (dIn && !checkMode) {
        // inject dL/dε̂ = dL/dx0̂ · ∂x0̂/∂ε̂ into a recomputed G pass
        const dEps = new Float32Array(numel);
        for (let b = 0; b < H; b++) {
          const c = -sbB[b] / saB[b];
          for (let i = 0; i < perImg; i++) dEps[b * perImg + i] = dIn[b * perImg + i] * c;
        }
        FWD_PASS++;
        const pred2 = net.fwd(T(Float32Array.from(xt), B, m.channels, m.imgSize, m.imgSize), ts);
        netBackward(net, pred2, dEps);
      }
    }
    // ---- discriminator direction: separate real x0 from detached fakes.
    // The fake input is treated as a constant (standard GAN detach — the
    // D loss must not push the generator toward less realistic images).
    // `frozenFake` lets the gradient check evaluate the exact same
    // detached objective numerically. ----
    const fakeB = frozenFake || x0h;
    const mix = new Float32Array(2 * H * perImg);
    mix.set(x0.subarray(0, H * perImg), 0);
    mix.set(fakeB, H * perImg);
    const mixT = T(mix, 2 * H, m.channels, m.imgSize, m.imgSize);
    const tsM = new Float32Array(2 * H);
    for (let b = 0; b < 2 * H; b++) tsM[b] = ts[b % H];
    const logitsB = net.dHeadForward(mixT, tsM);
    let lD = 0;
    const dLogB = new Float32Array(2 * H);
    for (let b = 0; b < 2 * H; b++) {
      const Dv = logitsB.data[b];
      const tgt = b < H ? 1 : 0;
      lD += (Dv - tgt) * (Dv - tgt);
      dLogB[b] = (2 * lam * (Dv - tgt)) / (2 * H);
    }
    lD /= 2 * H;
    if (backward && onlyMode !== "c") netBackward(net, logitsB, dLogB, mixT);
    lAdv = lC + lD;
    lCv = lC;
    lDv = lD;
  }
  const loss =
    onlyMode === "diff" ? lDiff : onlyMode === "c" ? lam * lCv : onlyMode === "d" ? lam * lDv : lDiff + lam * lAdv;
  return { loss, parts: { diffusion: lDiff, adversarial: lAdv }, fake: x0h };
}

/* ============================================================
 * ARCHITECTURE REGISTRY
 * ============================================================ */

const ARCHS = {
  unet: {
    id: "unet", label: "U-Net (DDPM)", mode: "eps",
    build: (cfg) => buildUNet(cfg),
    trainLoss: unetTrainLoss,
    sampler: ddpmSampler,
  },
  transdiff: {
    id: "transdiff", label: "TransDiff (AR + flow DiT)", mode: "flow-ar",
    build: buildTransDiff, trainLoss: transdiffTrainLoss, sampler: transdiffSampler,
  },
  hart: {
    id: "hart", label: "HART (AR + residual MLP)", mode: "eps-ar",
    build: buildHART, trainLoss: hartTrainLoss, sampler: hartSampler,
  },
  hidit: {
    id: "hidit", label: "Hi-DiT (dual-stream)", mode: "eps-batcht",
    build: buildHiDiT, trainLoss: hiditTrainLoss, sampler: ddpmSampler,
  },
  latteflow: {
    id: "latteflow", label: "LaTtE-Flow (expert groups)", mode: "flow-group",
    build: buildLaTTE, trainLoss: latteTrainLoss, sampler: latteSampler,
  },
  gad: {
    id: "gad", label: "GAD (adversarial diffusion)", mode: "eps-adv",
    build: buildGAD, trainLoss: gadTrainLoss, sampler: ddpmSampler,
  },
};

function archOf(cfg) {
  const a = cfg && cfg.model && cfg.model.architecture;
  return a && ARCHS[a] ? a : "unet";
}

/* plain ε-prediction loss (U-Net family) */
function unetTrainLoss(x0, B, backward) {
  const net = S.net;
  const m = S.cfg.model;
  const perImg = m.channels * m.imgSize * m.imgSize;
  if (backward) zeroGrads();
  const ts = new Float32Array(B);
  const eps = new Float32Array(B * perImg);
  const xt = new Float32Array(B * perImg);
  forwardDiffuse(x0, xt, eps, ts, B, perImg);
  FWD_PASS++;
  const pred = net.fwd(T(xt, B, m.channels, m.imgSize, m.imgSize), ts);
  let loss = 0;
  const dP = new Float32Array(B * perImg);
  for (let i = 0; i < B * perImg; i++) {
    const d = pred.data[i] - eps[i];
    loss += d * d;
    dP[i] = (2 * d) / (B * perImg);
  }
  loss /= B * perImg;
  if (backward) netBackward(net, pred, dP);
  return { loss };
}

/* the classic DDPM/DDIM loop (U-Net, Hi-DiT, GAD) */
function ddpmSampler(opts) {
  const { batch, steps, sampler, eta, seed, useEMA, wantTraj, trajPoints } = opts;
  const m = S.cfg.model;
  const perImg = m.channels * m.imgSize * m.imgSize;
  const Tn = S.sched.T, ab = S.sched.ab;
  const rng = mulberry32(seed >>> 0 || 1);
  const x = new Float32Array(batch * perImg);
  for (let i = 0; i < x.length; i++) x[i] = gauss(rng);
  const ts = new Float32Array(batch);
  const K = Math.max(2, trajPoints || 6);
  const captureIdx = new Set();
  for (let j = 0; j < K; j++) captureIdx.add(Math.round((j * (steps - 1)) / (K - 1)));
  const traj = wantTraj ? new Float32Array(K * perImg) : null;
  const x0s = wantTraj ? new Float32Array(K * perImg) : null;
  const useEta = sampler === "ddpm" ? 1 : eta;
  const t0 = now();
  let captured = 0;
  withWeights(useEMA ? "ema" : "raw", () => {
    PHASE = "eval";
    for (let s = steps - 1; s >= 0; s--) {
      const tCur = Math.max(1, Math.round(((s + 1) * Tn) / steps));
      const tPrev = s > 0 ? Math.max(0, Math.round((s * Tn) / steps)) : 0;
      const abCur = ab[tCur];
      const abPrev = tPrev > 0 ? ab[tPrev] : 1;
      for (let b = 0; b < batch; b++) ts[b] = tCur;
      FWD_PASS++;
      const pred = S.net.fwd(T(Float32Array.from(x), batch, m.channels, m.imgSize, m.imgSize), ts);
      const wantCap = wantTraj && captureIdx.has(s);
      const sa = Math.sqrt(abCur), sb = Math.sqrt(1 - abCur);
      if (wantCap) {
        for (let i = 0; i < perImg; i++) x0s[captured * perImg + i] = (x[i] - sb * pred.data[i]) / sa;
      }
      const sigma = useEta > 0 ? useEta * Math.sqrt((1 - abPrev) / (1 - abCur)) * Math.sqrt(Math.max(0, 1 - abCur / abPrev)) : 0;
      const saP = Math.sqrt(abPrev);
      const sbP = Math.sqrt(Math.max(0, 1 - abPrev - sigma * sigma));
      for (let i = 0; i < batch * perImg; i++) {
        const x0h = (x[i] - sb * pred.data[i]) / sa;
        const z = sigma > 0 && s > 0 ? gauss(rng) : 0;
        x[i] = saP * x0h + sbP * pred.data[i] + sigma * z;
      }
      if (wantCap) {
        for (let i = 0; i < perImg; i++) traj[captured * perImg + i] = x[i];
        captured++;
      }
    }
  });
  return { grid: x, traj, x0s, seconds: (now() - t0) / 1000, trajPoints: wantTraj ? captured : 0 };
}


/* ---------------- noise schedule ---------------- */

function buildSchedule(diff) {
  const T = diff.timesteps;
  const beta = new Float64Array(T + 1);
  const ab = new Float64Array(T + 1);
  ab[0] = 1;
  if (diff.betaSchedule === "linear") {
    for (let t = 1; t <= T; t++) beta[t] = diff.betaStart + ((diff.betaEnd - diff.betaStart) * (t - 1)) / (T - 1);
  } else if (diff.betaSchedule === "quadratic") {
    const a = Math.sqrt(diff.betaStart), b = Math.sqrt(diff.betaEnd);
    for (let t = 1; t <= T; t++) {
      const v = a + ((b - a) * (t - 1)) / (T - 1);
      beta[t] = v * v;
    }
  } else {
    const f = (t) => Math.pow(Math.cos(((t / T + 0.008) / 1.008) * (Math.PI / 2)), 2);
    const f0 = f(0);
    let prev = 1;
    for (let t = 1; t <= T; t++) {
      const abT = Math.max(0.001, f(t) / f0);
      beta[t] = Math.min(0.999, 1 - abT / prev);
      prev = abT;
    }
  }
  for (let t = 1; t <= T; t++) ab[t] = ab[t - 1] * (1 - beta[t]);
  return { T, beta, ab };
}

/* ---------------- optimizers ---------------- */

function makeOptimizer(kind, cfg) {
  const m = PARAMS.map((p) => new Float32Array(p.w.length));
  const v = PARAMS.map((p) => new Float32Array(p.w.length));
  let t = 0;
  return {
    step() {
      t++;
      if (kind === "sgd") {
        const mu = 0.9;
        for (let pi = 0; pi < PARAMS.length; pi++) {
          const { w, gw } = PARAMS[pi];
          const mv = m[pi];
          for (let i = 0; i < w.length; i++) {
            mv[i] = mu * mv[i] + gw[i];
            w[i] -= cfg * 0 + LR_NOW * mv[i];
          }
        }
        return;
      }
      const b1 = 0.9, b2 = 0.999, eps = 1e-8;
      const bc1 = 1 - Math.pow(b1, t);
      const bc2 = 1 - Math.pow(b2, t);
      const lr = LR_NOW;
      const wd = WD_NOW;
      for (let pi = 0; pi < PARAMS.length; pi++) {
        const { w, gw } = PARAMS[pi];
        const mm = m[pi], vv = v[pi];
        for (let i = 0; i < w.length; i++) {
          let g = gw[i];
          if (wd > 0) {
            if (kind === "adamw") { w[i] -= lr * wd * w[i]; }
            else g += wd * w[i];
          }
          mm[i] = b1 * mm[i] + (1 - b1) * g;
          vv[i] = b2 * vv[i] + (1 - b2) * g * g;
          const mh = mm[i] / bc1;
          const vh = vv[i] / bc2;
          w[i] -= (lr * mh) / (Math.sqrt(vh) + eps);
        }
      }
    },
  };
}

let LR_NOW = 0;
let WD_NOW = 0;

function zeroGrads() {
  for (const p of PARAMS) p.gw.fill(0);
}

function globalGradNorm() {
  let s = 0;
  for (const p of PARAMS) for (let i = 0; i < p.gw.length; i++) s += p.gw[i] * p.gw[i];
  return Math.sqrt(s);
}

function clipGrads(clip, norm) {
  if (clip <= 0 || norm <= clip || !isFinite(norm)) return;
  const s = clip / norm;
  for (const p of PARAMS) for (let i = 0; i < p.gw.length; i++) p.gw[i] *= s;
}

/* ---------------- EMA ---------------- */

let EMA = null;
let EMA_TMP = null;
let EMA_INIT = null;
function makeEMA() {
  EMA_INIT = PARAMS.map((p) => new Float32Array(p.w)); // for bias correction
  return PARAMS.map((p) => new Float32Array(p.w));
}
function emaUpdate(decay) {
  for (let pi = 0; pi < PARAMS.length; pi++) {
    const w = PARAMS[pi].w, e = EMA[pi];
    for (let i = 0; i < w.length; i++) e[i] = e[i] * decay + w[i] * (1 - decay);
  }
}
function withWeights(which, fn) {
  if (which !== "ema" || !EMA) return fn();
  // bias-corrected EMA: remove the random-init contribution that dominates
  // early in training (like Adam's bias correction)
  const d = S.emaDecay || 0.999;
  const bias = Math.pow(d, S.step);
  const denom = 1 - bias;
  if (!EMA_INIT || denom < 0.05) return fn(); // too early: raw weights
  if (!EMA_TMP) EMA_TMP = PARAMS.map((p) => new Float32Array(p.w.length));
  for (let pi = 0; pi < PARAMS.length; pi++) {
    EMA_TMP[pi].set(PARAMS[pi].w);
    const e = EMA[pi], ini = EMA_INIT[pi], w = PARAMS[pi].w;
    for (let i = 0; i < w.length; i++) w[i] = (e[i] - ini[i] * bias) / denom;
  }
  try {
    return fn();
  } finally {
    for (let pi = 0; pi < PARAMS.length; pi++) PARAMS[pi].w.set(EMA_TMP[pi]);
  }
}

/* ---------------- synthetic dataset ---------------- */

function hslToRgb(h, s, l) {
  h = ((h % 360) + 360) % 360;
  const c = (1 - Math.abs(2 * l - 1)) * s;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  const m = l - c / 2;
  let r = 0, g = 0, b = 0;
  if (h < 60) { r = c; g = x; }
  else if (h < 120) { r = x; g = c; }
  else if (h < 180) { g = c; b = x; }
  else if (h < 240) { g = x; b = c; }
  else if (h < 300) { r = x; b = c; }
  else { r = c; b = x; }
  return [r + m, g + m, b + m];
}

const STAR5 = (() => {
  const pts = [];
  for (let i = 0; i < 10; i++) {
    const r = i % 2 === 0 ? 1 : 0.45;
    const a = -Math.PI / 2 + (i * Math.PI) / 5;
    pts.push([Math.cos(a) * r, Math.sin(a) * r]);
  }
  return pts;
})();

function pointInPoly(px, py, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0], yi = poly[i][1];
    const xj = poly[j][0], yj = poly[j][1];
    if (yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

function genSynthetic(count, C, H, W, seed, maxShapes) {
  const rng = mulberry32(seed >>> 0 || 1);
  const out = new Float32Array(count * C * H * W);
  const buf = new Float32Array(C * H * W);
  for (let n = 0; n < count; n++) {
    const style = Math.floor(rng() * 4);
    const hue1 = rng() * 360, hue2 = (hue1 + 40 + rng() * 160) % 360;
    const c1 = hslToRgb(hue1, 0.35 + rng() * 0.5, 0.35 + rng() * 0.35);
    const c2 = hslToRgb(hue2, 0.35 + rng() * 0.55, 0.3 + rng() * 0.4);
    const cx = 0.3 + rng() * 0.4, cy = 0.3 + rng() * 0.4;
    const nShapes = 1 + Math.floor(rng() * maxShapes);
    const shapes = [];
    for (let s = 0; s < nShapes; s++) {
      shapes.push({
        type: Math.floor(rng() * 9),
        u: 0.15 + rng() * 0.7,
        v: 0.15 + rng() * 0.7,
        r: 0.1 + rng() * 0.28,
        rot: rng() * Math.PI * 2,
        col: hslToRgb(rng() * 360, 0.5 + rng() * 0.45, 0.35 + rng() * 0.4),
        aspect: 0.5 + rng() * 0.9,
      });
    }
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        let r, g, b;
        if (style === 0) { r = c1[0]; g = c1[1]; b = c1[2]; }
        else if (style === 1) { const t = x / W; r = c1[0] + (c2[0] - c1[0]) * t; g = c1[1] + (c2[1] - c1[1]) * t; b = c1[2] + (c2[2] - c1[2]) * t; }
        else if (style === 2) { const t = y / H; r = c1[0] + (c2[0] - c1[0]) * t; g = c1[1] + (c2[1] - c1[1]) * t; b = c1[2] + (c2[2] - c1[2]) * t; }
        else {
          const dx = x / W - cx, dy = y / H - cy;
          const t = Math.min(1, Math.sqrt(dx * dx + dy * dy) / 0.7);
          r = c1[0] + (c2[0] - c1[0]) * t; g = c1[1] + (c2[1] - c1[1]) * t; b = c1[2] + (c2[2] - c1[2]) * t;
        }
        // 2×2 supersampled coverage
        let covR = 0, covG = 0, covB = 0;
        for (let sy = 0; sy < 2; sy++)
          for (let sx = 0; sx < 2; sx++) {
            const px = (x + (sx + 0.5) / 2) / W;
            const py = (y + (sy + 0.5) / 2) / H;
            let hit = null;
            for (const sh of shapes) {
              const dx = px - sh.u, dy = py - sh.v;
              const co = Math.cos(-sh.rot), si = Math.sin(-sh.rot);
              const lx = ((dx * co - dy * si) / sh.r) * 2;
              const ly = ((dx * si + dy * co) / sh.r) * 2;
              let inside = false;
              switch (sh.type) {
                case 0: inside = lx * lx + ly * ly <= 1; break;
                case 1: { const d = Math.sqrt(lx * lx + ly * ly); inside = Math.abs(d - 1) <= 0.3; break; }
                case 2: inside = Math.abs(lx) <= 1 && Math.abs(ly) <= 1; break;
                case 3: inside = Math.abs(lx) <= 1.3 && Math.abs(ly) <= 1.3 * sh.aspect; break;
                case 4: inside = pointInPoly(lx, ly, [[0, -1.1], [0.95, 0.75], [-0.95, 0.75]]); break;
                case 5: inside = pointInPoly(lx, ly, STAR5); break;
                case 6: inside = (Math.abs(lx) <= 0.35 && Math.abs(ly) <= 1) || (Math.abs(lx) <= 1 && Math.abs(ly) <= 0.35); break;
                case 7: inside = lx * lx + ly * ly <= 1 && ly >= -0.05; break;
                case 8: inside = Math.abs(lx) + Math.abs(ly) <= 1; break;
              }
              if (inside) { hit = sh.col; break; }
            }
            if (hit) { covR += hit[0]; covG += hit[1]; covB += hit[2]; }
          }
        const fr = covR * 0.25, fg = covG * 0.25, fb = covB * 0.25;
        const br = r * (1 - fr) + fr;
        const bg = g * (1 - fg) + fg;
        const bb = b * (1 - fb) + fb;
        // NCHW plane layout — matches the conv pipeline and the canvas renderer
        const o = y * W + x;
        if (C === 3) {
          buf[o] = br; buf[H * W + o] = bg; buf[2 * H * W + o] = bb;
        } else {
          buf[o] = 0.299 * br + 0.587 * bg + 0.114 * bb;
        }
      }
    }
    const base = n * C * H * W;
    for (let i = 0; i < buf.length; i++) out[base + i] = buf[i] * 2 - 1;
  }
  return out;
}

/* ---------------- engine state ---------------- */

const S = {
  cfg: null,
  unet: null,
  sched: null,
  real: null,
  uploads: null,
  pool: null,
  poolCount: 0,
  trainIdx: null,
  valIdx: null,
  poolVersion: 0,
  opt: null,
  runId: 0,
  step: 0,
  stepsTrained: 0,
  totalSteps: 0,
  training: false,
  paused: false,
  emaDecay: 0,
  trainRng: null,
  lossEma: 1,
  samplesSeen: 0,
  elapsed: 0,
  msEma: 0,
  lastVal: null,
  poolStats: null,
};

function lrAt(step, cfg) {
  const { learningRate: lr, lrScheduler, warmupSteps, steps } = cfg.train;
  if (lrScheduler === "constant") return lr;
  if (step <= warmupSteps && warmupSteps > 0) return (lr * step) / warmupSteps;
  const t = (step - warmupSteps) / Math.max(1, steps - warmupSteps);
  const tc = Math.min(1, Math.max(0, t));
  if (lrScheduler === "warmup-cosine") return lr * 0.5 * (1 + Math.cos(Math.PI * tc));
  return lr * (1 - tc);
}

function toModelChannels(data3ch, count, C, H, W) {
  if (C === 3) return data3ch;
  const out = new Float32Array(count * C * H * W);
  for (let n = 0; n < count; n++)
    for (let i = 0; i < H * W; i++) {
      const s = n * 3 * H * W + i;
      out[n * C * H * W + i] =
        0.299 * data3ch[s] + 0.587 * data3ch[s + H * W] + 0.114 * data3ch[s + 2 * H * W];
    }
  return out;
}

function assemblePool() {
  const cfg = S.cfg;
  const m = cfg.model;
  const parts = [];
  if (cfg.useSynthetic) {
    parts.push(genSynthetic(cfg.synthetic.count, m.channels, m.imgSize, m.imgSize, cfg.synthetic.seed, cfg.synthetic.maxShapes));
  }
  if (cfg.useReal && S.real && S.real.count > 0) {
    parts.push(toModelChannels(S.real.data, S.real.count, m.channels, m.imgSize, m.imgSize));
  }
  if (cfg.useUploads && S.uploads && S.uploads.count > 0) {
    parts.push(toModelChannels(S.uploads.data, S.uploads.count, m.channels, m.imgSize, m.imgSize));
  }
  if (parts.length === 0) throw new Error("no data sources enabled");
  const perImg = m.channels * m.imgSize * m.imgSize;
  let N = 0;
  for (const p of parts) N += p.length / perImg;
  const pool = new Float32Array(N * perImg);
  let off = 0;
  for (const p of parts) { pool.set(p, off); off += p.length; }
  const idx = new Int32Array(N);
  for (let i = 0; i < N; i++) idx[i] = i;
  const rng = mulberry32(cfg.train.seed ^ 0xbeef);
  for (let i = N - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
  }
  const valCount = Math.round(N * cfg.train.holdout);
  S.valIdx = valCount >= 2 ? idx.slice(0, valCount) : new Int32Array(0);
  S.trainIdx = valCount >= 2 ? idx.slice(valCount) : idx;
  S.pool = pool;
  S.poolCount = N;
  S.poolVersion++;
  S.poolStats = null;
}

function drawBatch(x0, B, rng) {
  const cfg = S.cfg;
  const m = cfg.model;
  const perImg = m.channels * m.imgSize * m.imgSize;
  const nTrain = S.trainIdx.length;
  for (let b = 0; b < B; b++) {
    const src = S.trainIdx[Math.floor(rng() * nTrain)] * perImg;
    const dst = b * perImg;
    const flipH = cfg.train.augmentHFlip && rng() < 0.5;
    const flipV = cfg.train.augmentVFlip && rng() < 0.5;
    if (!flipH && !flipV) {
      x0.set(S.pool.subarray(src, src + perImg), dst);
    } else {
      const H = m.imgSize, W = m.imgSize, C = m.channels;
      for (let c = 0; c < C; c++)
        for (let y = 0; y < H; y++) {
          const sy = flipV ? H - 1 - y : y;
          for (let x = 0; x < W; x++) {
            const sx = flipH ? W - 1 - x : x;
            x0[dst + (c * H + y) * W + x] = S.pool[src + (c * H + sy) * W + sx];
          }
        }
    }
  }
  S.samplesSeen += B;
}

function forwardDiffuse(x0, xt, eps, ts, B, perImg) {
  const Tn = S.sched.T, ab = S.sched.ab;
  for (let b = 0; b < B; b++) {
    ts[b] = 1 + Math.floor(S.trainRng() * Tn);
    const sa = Math.sqrt(ab[ts[b]]), sb = Math.sqrt(1 - ab[ts[b]]);
    for (let i = 0; i < perImg; i++) {
      const e = gauss(S.trainRng);
      eps[b * perImg + i] = e;
      xt[b * perImg + i] = sa * x0[b * perImg + i] + sb * e;
    }
  }
}

function trainStep() {
  const cfg = S.cfg;
  const m = cfg.model;
  const B = cfg.train.batchSize;
  const perImg = m.channels * m.imgSize * m.imgSize;
  const x0 = new Float32Array(B * perImg);
  drawBatch(x0, B, S.trainRng);
  PHASE = "train";
  FWD_PASS++;
  const r = S.arch.trainLoss(x0, B, true);
  const gn = globalGradNorm();
  clipGrads(cfg.train.gradClip, gn);
  LR_NOW = lrAt(S.step + 1, cfg);
  WD_NOW = cfg.train.weightDecay;
  S.opt.step();
  if (S.emaDecay > 0) emaUpdate(S.emaDecay);
  return { loss: r.loss, gradNorm: gn, parts: r.parts || null };
}

function evalVal() {
  const cfg = S.cfg;
  const m = cfg.model;
  if (!S.valIdx || S.valIdx.length === 0) return null;
  const perImg = m.channels * m.imgSize * m.imgSize;
  const B = Math.min(24, S.valIdx.length);
  const x0 = new Float32Array(B * perImg);
  for (let b = 0; b < B; b++) {
    const src = S.valIdx[b % S.valIdx.length] * perImg;
    x0.set(S.pool.subarray(src, src + perImg), b * perImg);
  }
  const savedRng = S.trainRng;
  S.trainRng = mulberry32(0xc0ffee + S.runId);
  PHASE = "eval";
  const r = S.arch.trainLoss(x0, B, false);
  S.trainRng = savedRng;
  return r.loss;
}

/* ---------------- sampler ---------------- */

function sampleBatch(opts) {
  // dispatch to the active architecture's sampler
  const res = S.arch.sampler(opts);
  // first traj/x0 frames are the noisiest — same convention for all archs
  return res;
}

/* ---------------- metrics ---------------- */

function pooledFeatures(imgs, count, C, H, W, F) {
  const D = C * F * F;
  const out = new Float32Array(count * D);
  const bs = H / F;
  for (let n = 0; n < count; n++)
    for (let c = 0; c < C; c++)
      for (let fy = 0; fy < F; fy++)
        for (let fx = 0; fx < F; fx++) {
          let s = 0;
          const y0 = Math.round(fy * bs), x0 = Math.round(fx * bs);
          const y1 = Math.round((fy + 1) * bs), x1 = Math.round((fx + 1) * bs);
          for (let y = y0; y < y1; y++)
            for (let x = x0; x < x1; x++)
              s += imgs[(n * C + c) * H * W + y * W + x];
          const cnt = Math.max(1, (y1 - y0) * (x1 - x0));
          out[(n * C + c) * F * F + fy * F + fx] = s / cnt;
        }
  return out;
}

function gaussStats(feat, count, D) {
  const mu = new Float64Array(D);
  for (let n = 0; n < count; n++) for (let d = 0; d < D; d++) mu[d] += feat[n * D + d];
  for (let d = 0; d < D; d++) mu[d] /= count;
  const cov = new Float64Array(D * D);
  for (let n = 0; n < count; n++) {
    const row = n * D;
    for (let i = 0; i < D; i++) {
      const di = feat[row + i] - mu[i];
      for (let j = i; j < D; j++) {
        const v = di * (feat[row + j] - mu[j]);
        cov[i * D + j] += v;
        if (j !== i) cov[j * D + i] += v;
      }
    }
  }
  const ic = 1 / Math.max(1, count - 1);
  for (let i = 0; i < cov.length; i++) cov[i] *= ic;
  return { mu, cov };
}

function cholLower(Ain, D, ridge) {
  const A = Float64Array.from(Ain);
  const L = new Float64Array(D * D);
  for (let i = 0; i < D; i++) A[i * D + i] += ridge;
  for (let i = 0; i < D; i++) {
    for (let j = 0; j <= i; j++) {
      let s = A[i * D + j];
      for (let k = 0; k < j; k++) s -= L[i * D + k] * L[j * D + k];
      if (i === j) {
        if (s <= 1e-12) s = 1e-12;
        L[i * D + i] = Math.sqrt(s);
      } else {
        L[i * D + j] = s / L[j * D + j];
      }
    }
  }
  return L;
}

function solveLower(L, Bm, D) {
  const X = new Float64Array(D * D);
  for (let col = 0; col < D; col++) {
    for (let i = 0; i < D; i++) {
      let s = Bm[i * D + col];
      for (let k = 0; k < i; k++) s -= L[i * D + k] * X[k * D + col];
      X[i * D + col] = s / L[i * D + i];
    }
  }
  return X;
}

function jacobiEig(Ain, D) {
  const a = Float64Array.from(Ain);
  for (let sweep = 0; sweep < 40; sweep++) {
    let off = 0;
    for (let i = 0; i < D; i++)
      for (let j = i + 1; j < D; j++) off += a[i * D + j] * a[i * D + j];
    if (off < 1e-14) break;
    for (let p = 0; p < D; p++)
      for (let q = p + 1; q < D; q++) {
        if (Math.abs(a[p * D + q]) < 1e-15) continue;
        const theta = (a[q * D + q] - a[p * D + p]) / (2 * a[p * D + q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < D; k++) {
          const akp = a[k * D + p], akq = a[k * D + q];
          a[k * D + p] = c * akp - s * akq;
          a[k * D + q] = s * akp + c * akq;
        }
        for (let k = 0; k < D; k++) {
          const apk = a[p * D + k], aqk = a[q * D + k];
          a[p * D + k] = c * apk - s * aqk;
          a[q * D + k] = s * apk + c * aqk;
        }
      }
  }
  const eig = new Float64Array(D);
  for (let i = 0; i < D; i++) eig[i] = a[i * D + i];
  return eig;
}

function frechetDistance(s1, s2, D) {
  const { mu: mu1, cov: cov1 } = s1;
  const { mu: mu2, cov: cov2 } = s2;
  let dm = 0;
  for (let d = 0; d < D; d++) {
    const dd = mu1[d] - mu2[d];
    dm += dd * dd;
  }
  let tr1 = 0, tr2 = 0;
  for (let d = 0; d < D; d++) { tr1 += cov1[d * D + d]; tr2 += cov2[d * D + d]; }
  const L = cholLower(cov1, D, 1e-5);
  const M = solveLower(L, cov2, D); // L⁻¹·cov2
  const Mt = new Float64Array(D * D);
  for (let i = 0; i < D; i++) for (let j = 0; j < D; j++) Mt[i * D + j] = M[j * D + i];
  const A = solveLower(L, Mt, D); // A = L⁻¹·(L⁻¹·cov2)ᵀ = L⁻¹ cov2 L⁻ᵀ
  for (let i = 0; i < D; i++)
    for (let j = 0; j < D; j++) A[i * D + j] = 0.5 * (A[i * D + j] + A[j * D + i]);
  const eig = jacobiEig(A, D);
  let trSqrt = 0;
  for (let d = 0; d < D; d++) trSqrt += Math.sqrt(Math.max(0, eig[d]));
  return dm + tr1 + tr2 - 2 * trSqrt;
}

function computeMetrics(genGrid, genCount) {
  const m = S.cfg.model;
  const C = m.channels, H = m.imgSize, W = m.imgSize;
  const F = Math.min(H, 8);
  const D = C * F * F;
  if (!S.poolStats) {
    const feat = pooledFeatures(S.pool, S.poolCount, C, H, W, F);
    S.poolStats = gaussStats(feat, S.poolCount, D);
  }
  const gfeat = pooledFeatures(genGrid, genCount, C, H, W, F);
  const gstats = gaussStats(gfeat, genCount, D);
  const fd = frechetDistance(S.poolStats, gstats, D);
  const perImg = C * H * W;
  let pd = 0, cnt = 0;
  const maxP = Math.min(genCount, 24);
  for (let i = 0; i < maxP; i++)
    for (let j = i + 1; j < maxP; j++) {
      let s = 0;
      for (let k = 0; k < perImg; k++) {
        const d = genGrid[i * perImg + k] - genGrid[j * perImg + k];
        s += d * d;
      }
      pd += Math.sqrt(s);
      cnt++;
    }
  const diversity = cnt > 0 ? pd / cnt / Math.sqrt(perImg) : 0;
  const nn = new Float32Array(genCount * perImg);
  for (let n = 0; n < genCount; n++) {
    let best = 0, bestD = Infinity;
    for (let p = 0; p < S.poolCount; p++) {
      let s = 0;
      for (let k = 0; k < perImg; k++) {
        const d = genGrid[n * perImg + k] - S.pool[p * perImg + k];
        s += d * d;
        if (s >= bestD) break;
      }
      if (s < bestD) { bestD = s; best = p; }
    }
    nn.set(S.pool.subarray(best * perImg, (best + 1) * perImg), n * perImg);
  }
  return {
    pixelFrechet: isFinite(fd) ? Math.max(0, fd) : -1,
    diversity,
    valLoss: S.lastVal,
    datasetCount: S.poolCount,
    generated: genCount,
    nn,
  };
}

/* ---------------- weight export / import ----------------
 * binary format:
 *   [u32 LE: headerLen][header JSON: headerLen bytes][padding to a
 *   4-byte boundary][float32 payload]
 * payload = every tensor concatenated in PARAMS order.
 * The padding is REQUIRED: Float32Array(buffer, offset) only accepts
 * byte offsets that are a multiple of 4, and the JSON header length is
 * arbitrary — so we round the data start up to the next 4-byte boundary.
 * header = { params, tensors, trainedSteps, config }
 */

function exportWeights() {
  let total = 0;
  for (const p of PARAMS) total += p.w.length;
  const header = JSON.stringify({
    params: total,
    tensors: PARAMS.length,
    trainedSteps: S.stepsTrained,
    config: S.cfg,
  });
  const hb = new TextEncoder().encode(header);
  const pad = (4 - (hb.length % 4)) % 4;
  const buf = new ArrayBuffer(4 + hb.length + pad + total * 4);
  const dv = new DataView(buf);
  dv.setUint32(0, hb.length, true);
  new Uint8Array(buf, 4, hb.length).set(hb);
  const f = new Float32Array(buf, 4 + hb.length + pad, total);
  let o = 0;
  for (const p of PARAMS) { f.set(p.w, o); o += p.w.length; }
  return { buffer: buf, params: total, trainedSteps: S.stepsTrained };
}

/* pack an arbitrary list of same-ordered tensor arrays (used for EMA export).
 * Same wire format as exportWeights: [u32 headerLen][json][pad][float32s]. */
function packFloatList(list, extra) {
  let total = 0;
  for (const a of list) total += a.length;
  const header = JSON.stringify({ params: total, tensors: list.length, ...extra });
  const hb = new TextEncoder().encode(header);
  const pad = (4 - (hb.length % 4)) % 4;
  const buf = new ArrayBuffer(4 + hb.length + pad + total * 4);
  const dv = new DataView(buf);
  dv.setUint32(0, hb.length, true);
  new Uint8Array(buf, 4, hb.length).set(hb);
  const f = new Float32Array(buf, 4 + hb.length + pad, total);
  let o = 0;
  for (const a of list) { f.set(a, o); o += a.length; }
  return buf;
}

/* full export for the Python/PyTorch kit: raw weights + (when EMA exists)
 * the raw EMA and the init snapshot needed for the bias correction the
 * sampler applies (w_eff = (ema - init*decay^step) / (1 - decay^step)). */
function exportWeightsFull() {
  const raw = exportWeights();
  const hasEma = EMA !== null && EMA_INIT !== null;
  return {
    ...raw,
    emaBuffer: hasEma ? packFloatList(EMA, { kind: "ema", trainedSteps: S.stepsTrained }) : null,
    emaInitBuffer: hasEma ? packFloatList(EMA_INIT, { kind: "emaInit", trainedSteps: S.stepsTrained }) : null,
    emaDecay: hasEma ? S.emaDecay : 0,
    emaStep: hasEma ? S.step : 0,
  };
}

function importWeights(buffer) {
  if (PARAMS.length === 0) throw new Error("importWeights: no model built — send init first");
  const dv = new DataView(buffer);
  const hbLen = dv.getUint32(0, true);
  if (hbLen <= 0 || 4 + hbLen > buffer.byteLength) throw new Error("importWeights: corrupt header");
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, hbLen)));
  const pad = (4 - (hbLen % 4)) % 4;
  let total = 0;
  for (const p of PARAMS) total += p.w.length;
  if (header.params !== total || header.tensors !== PARAMS.length)
    throw new Error(
      `importWeights: shape mismatch — file has ${header.params} params / ${header.tensors} tensors, model has ${total} / ${PARAMS.length}`
    );
  const f = new Float32Array(buffer, 4 + hbLen + pad, total);
  let o = 0;
  for (const p of PARAMS) { p.w.set(f.subarray(o, o + p.w.length)); o += p.w.length; }
  S.stepsTrained = header.trainedSteps || 0;
  EMA = null;
  EMA_TMP = null;
  EMA_INIT = null; // EMA restarts from the imported weights on the next run
  return { params: total, trainedSteps: S.stepsTrained };
}

/* ---------------- training control ---------------- */

function buildModel(cfg) {
  PARAMS.length = 0;
  RNG_INIT = mulberry32(0xa11ce5);
  DROPOUT_P = cfg.model.dropout;
  DROPOUT_RNG = mulberry32(cfg.train.seed ^ 0xd120);
  EMA = null;
  EMA_TMP = null;
  EMA_INIT = null;
  S.cfg = cfg;
  const archId = archOf(cfg);
  S.archId = archId;
  S.arch = ARCHS[archId];
  S.net = S.arch.build(cfg);
  S.unet = S.net; // legacy alias (netBackward takes .layers)
  S.sched = buildSchedule(cfg.diffusion);
  S.pool = null;
  S.poolStats = null;
  S.trainIdx = null;
  S.valIdx = null;
  S.stepsTrained = 0;
  S.training = false;
  S.paused = false;
}

function startRun() {
  const cfg = S.cfg;
  assemblePool();
  S.opt = makeOptimizer(cfg.train.optimizer, cfg);
  S.emaDecay = cfg.train.emaDecay;
  if (S.emaDecay > 0) EMA = makeEMA();
  const resuming = S.stepsTrained > 0; // weights were imported — continue training
  S.runId++;
  S.step = resuming ? S.stepsTrained : 0;
  S.totalSteps = Math.max(cfg.train.steps, S.step + 1);
  S.training = true;
  S.paused = false;
  S.trainRng = mulberry32(cfg.train.seed ^ 0x7123);
  S.lossEma = 1;
  S.samplesSeen = 0;
  S.elapsed = 0;
  S.msEma = 0;
  S.lastVal = null;
  const nParams = PARAMS.reduce((a, p) => a + p.w.length, 0);
  log(
    "info",
    resuming
      ? `resuming ${S.arch.label}: step ${S.step} → ${S.totalSteps} · ${nParams.toLocaleString()} params · optimizer state fresh, EMA rebuilt from current weights`
      : `run #${S.runId} [${S.arch.label}]: ${nParams.toLocaleString()} params · ${S.trainIdx.length} train / ${S.valIdx.length} val images · T=${cfg.diffusion.timesteps}`,
  );
  scheduleChunk();
}

function stopRun(reason, message) {
  S.training = false;
  S.paused = false;
  post({
    type: "done",
    runId: S.runId,
    steps: S.step,
    finalLoss: isFinite(S.lossEma) ? S.lossEma : -1,
    valLoss: S.lastVal,
    seconds: S.elapsed,
    params: PARAMS.reduce((a, p) => a + p.w.length, 0),
    reason,
    message,
  });
}

function weightNorm() {
  let s = 0;
  for (const p of PARAMS) for (let i = 0; i < p.w.length; i++) s += p.w[i] * p.w[i];
  return Math.sqrt(s);
}

function runPreview() {
  const cfg = S.cfg;
  const useEMA = S.emaDecay > 0 && S.step >= 30;
  const res = sampleBatch({
    batch: cfg.train.previewBatch,
    steps: cfg.train.previewSteps,
    sampler: "ddim",
    eta: 0,
    seed: (cfg.train.seed ^ 0x5eed) >>> 0,
    useEMA,
    wantTraj: true,
    trajPoints: 6,
  });
  post({
    type: "preview",
    runId: S.runId,
    step: S.step,
    grid: res.grid,
    n: cfg.train.previewBatch,
    c: cfg.model.channels,
    h: cfg.model.imgSize,
    w: cfg.model.imgSize,
    traj: res.traj,
    trajPoints: res.trajPoints,
    x0s: res.x0s,
    seconds: res.seconds,
  });
}

function scheduleChunk() {
  if (!S.training || S.paused) return;
  setTimeout(() => {
    const t0 = now();
    while (S.training && !S.paused && now() - t0 < 120) {
      const cfg = S.cfg;
      const stepStart = now();
      const { loss, gradNorm } = trainStep();
      S.step++;
      S.stepsTrained = S.step;
      const ms = now() - stepStart;
      S.msEma = S.msEma === 0 ? ms : S.msEma * 0.9 + ms * 0.1;
      S.elapsed += ms / 1000;
      if (!isFinite(loss)) {
        log("error", "loss = NaN — diverged. Lower the learning rate.");
        stopRun("diverged", "Loss diverged to NaN — the learning rate is too high for this setup.");
        return;
      }
      S.lossEma = S.step <= 20 ? loss : S.lossEma * 0.95 + loss * 0.05;
      if (cfg.train.valEvery > 0 && S.step % cfg.train.valEvery === 0) {
        S.lastVal = evalVal();
      }
      post({
        type: "progress",
        runId: S.runId,
        step: S.step,
        loss,
        emaLoss: S.lossEma,
        lr: lrAt(S.step, cfg),
        gradNorm: isFinite(gradNorm) ? gradNorm : -1,
        msPerStep: S.msEma,
        valLoss: S.lastVal,
        weightNorm: weightNorm(),
        epoch: Math.floor(S.samplesSeen / Math.max(1, S.trainIdx.length)),
      });
      if (cfg.train.previewEvery > 0 && S.step % cfg.train.previewEvery === 0) {
        runPreview();
      }
      if (S.step >= S.totalSteps) {
        S.lastVal = evalVal();
        stopRun("completed");
        return;
      }
    }
    scheduleChunk();
  }, 0);
}

function log(level, text) {
  post({ type: "log", level, text });
}
function post(msg) {
  if (typeof self !== "undefined" && self.postMessage) self.postMessage(msg);
}

/* ---------------- message pump ---------------- */

function handleMsg(m) {
  try {
    switch (m.type) {
      case "init": {
        buildModel(m.config);
        log("info", `model built · ${PARAMS.reduce((a, p) => a + p.w.length, 0).toLocaleString()} trainable parameters`);
        break;
      }
      case "dataset": {
        const data = new Float32Array(m.buffer);
        if (m.kind === "real") S.real = { data, count: m.count };
        else S.uploads = { data, count: m.count };
        S.pool = null;
        S.poolStats = null;
        break;
      }
      case "clearDataset": {
        if (m.kind === "real") S.real = null;
        else S.uploads = null;
        S.pool = null;
        S.poolStats = null;
        break;
      }
      case "benchmark": {
        const cfg = m.config;
        buildModel(cfg);
        assemblePool();
        S.opt = makeOptimizer(cfg.train.optimizer, cfg);
        S.emaDecay = 0;
        S.trainRng = mulberry32(123);
        const t0 = now();
        trainStep(); trainStep(); trainStep();
        const ms = (now() - t0) / 3;
        PHASE = "eval";
        const t1 = now();
        S.arch.sampler({ batch: 2, steps: 3, sampler: "ddim", eta: 0, seed: 5, useEMA: false, wantTraj: false, trajPoints: 0 });
        const sampleMs = now() - t1;
        S.training = false;
        post({ type: "benchmark", reqKey: "bench", msPerStep: ms, params: PARAMS.reduce((a, p) => a + p.w.length, 0), sampleMs });
        break;
      }
      case "start": {
        startRun();
        break;
      }
      case "setSteps": {
        // update the total step budget WITHOUT rebuilding the model —
        // used to extend a restored run and continue training
        if (S.cfg && m.steps >= 1) S.cfg.train.steps = Math.floor(m.steps);
        log("info", `step budget set to ${S.cfg.train.steps}`);
        break;
      }
      case "pause": {
        S.paused = true;
        break;
      }
      case "resume": {
        if (S.unet && S.step < S.totalSteps && (S.pool || S.step === 0)) {
          if (!S.opt) {
            // a restored run that was never started — build the optimizer now
            S.opt = makeOptimizer(S.cfg.train.optimizer, S.cfg);
            S.emaDecay = S.cfg.train.emaDecay;
            if (S.emaDecay > 0 && !EMA) EMA = makeEMA();
          }
          S.paused = false;
          if (!S.training) { S.training = true; scheduleChunk(); }
          else scheduleChunk();
        }
        break;
      }
      case "stop": {
        if (S.training) stopRun("stopped");
        break;
      }
      case "sample": {
        if (!S.unet || !S.pool) {
          post({ type: "samples", reqId: m.reqId, grid: new Float32Array(0), n: 0, c: 0, h: 0, w: 0, traj: null, trajPoints: 0, x0s: null, seconds: 0, metrics: null, nn: null });
          break;
        }
        const res = sampleBatch({
          batch: m.batch,
          steps: m.steps,
          sampler: m.sampler,
          eta: m.eta,
          seed: m.seed,
          useEMA: m.useEMA && S.emaDecay > 0,
          wantTraj: m.wantTraj,
          trajPoints: m.trajPoints,
        });
        let metrics = null, nn = null;
        if (m.wantMetrics) {
          const mtr = computeMetrics(res.grid, m.batch);
          nn = mtr.nn;
          metrics = {
            pixelFrechet: mtr.pixelFrechet,
            diversity: mtr.diversity,
            valLoss: mtr.valLoss,
            datasetCount: mtr.datasetCount,
            generated: mtr.generated,
          };
        }
        post({
          type: "samples",
          reqId: m.reqId,
          grid: res.grid,
          n: m.batch,
          c: S.cfg.model.channels,
          h: S.cfg.model.imgSize,
          w: S.cfg.model.imgSize,
          traj: res.traj,
          trajPoints: res.trajPoints,
          x0s: res.x0s,
          seconds: res.seconds,
          metrics,
          nn,
        });
        break;
      }
      case "prepare": {
        // assemble the training pool without training (lets a fresh model sample)
        if (!S.unet) {
          log("error", "prepare: no model built — send init first");
          break;
        }
        try {
          assemblePool();
          post({ type: "prepared", count: S.poolCount });
        } catch (err) {
          log("error", "prepare: " + String(err));
        }
        break;
      }
      case "importWeights": {
        const r = importWeights(m.buffer);
        log("info", `imported ${r.params.toLocaleString()} parameters · trained ${r.trainedSteps.toLocaleString()} steps`);
        post({ type: "weightsImported", params: r.params, trainedSteps: r.trainedSteps });
        break;
      }
      case "exportWeights": {
        const ex = exportWeights();
        post({
          type: "weights",
          reqId: m.reqId,
          buffer: ex.buffer,
          params: ex.params,
          trainedSteps: ex.trainedSteps,
          // signature of the architecture these weights belong to — lets the
          // main thread verify the weights match the current design
          modelKey: JSON.stringify(S.cfg && S.cfg.model),
        });
        break;
      }
      case "exportWeightsFull": {
        const ex = exportWeightsFull();
        post({
          type: "weightsFull",
          reqId: m.reqId,
          buffer: ex.buffer,
          params: ex.params,
          trainedSteps: ex.trainedSteps,
          modelKey: JSON.stringify(S.cfg && S.cfg.model),
          emaBuffer: ex.emaBuffer,
          emaInitBuffer: ex.emaInitBuffer,
          emaDecay: ex.emaDecay,
          emaStep: ex.emaStep,
        });
        break;
      }
    }
  } catch (err) {
    log("error", String((err && err.stack) || err));
  }
}

/* ---------------- boot ---------------- */

if (typeof process !== "undefined" && process.argv && process.argv[2] === "selftest") {
  runSelfTest();
} else if (typeof process !== "undefined" && process.argv && process.argv[2] === "layouts") {
  dumpLayouts();
} else if (typeof self !== "undefined") {
  self.onmessage = (e) => handleMsg(e.data);
  post({ type: "ready" });
} else {
  console.log("diffusion-worker: attach as a worker or run with `selftest` / `layouts`");
}

/* ============================================================
 * SELF-TEST — `bun public/workers/diffusion-worker.js selftest`
 *  1. numerical gradient check across every layer type
 *  2. training smoke test (loss must fall)
 *  3. sampler + metrics smoke test
 * ============================================================ */

/* per-arch tiny configs — used by the self-test and the layout dump */
function selfTestConfigs() {
  const base = (arch) => ({
    experimentName: "tiny",
    presetId: "tiny",
    model: {
      imgSize: 8,
      channels: 3,
      baseCh: 4,
      channelMult: [1, 2],
      numResBlocks: 1,
      attnLevels: [false, true],
      attnHeads: 2,
      midAttn: true,
      timeEmbDim: 8,
      dropout: 0,
      architecture: arch,
      hybrid: { width: 16, depth: 2, arDepth: 1, heads: 2, groups: 2, tau: 0.5, advWeight: 0.1 },
    },
    diffusion: { timesteps: 16, betaSchedule: "cosine", betaStart: 0.0001, betaEnd: 0.02 },
    train: {
      steps: 12, batchSize: 4, learningRate: 0.002, lrScheduler: "constant", warmupSteps: 0,
      optimizer: "adamw", weightDecay: 0, emaDecay: 0, gradClip: 0, holdout: 0, valEvery: 0,
      augmentHFlip: false, augmentVFlip: false, seed: 1, previewEvery: 0, previewBatch: 2, previewSteps: 4,
    },
    synthetic: { count: 8, seed: 3, maxShapes: 2 },
    useSynthetic: true, useReal: false, useUploads: false,
  });
  return {
    unet: base("unet"),
    transdiff: base("transdiff"),
    hart: base("hart"),
    hidit: base("hidit"),
    latteflow: base("latteflow"),
    gad: base("gad"),
  };
}

/* `bun public/workers/diffusion-worker.js layouts` — prints the exact
 * PARAMS registry (name, numel) for every architecture so the main
 * thread's weight-layout mirror can be verified against it. */
function dumpLayouts() {
  const out = {};
  for (const [id, cfg] of Object.entries(selfTestConfigs())) {
    buildModel(cfg);
    out[id] = PARAMS.map((p) => [p.name, p.w.length]);
  }
  console.log("LAYOUTS " + JSON.stringify(out));
  if (typeof process !== "undefined") process.exit(0);
}

/* gradient check + smoke tests for one architecture */
function testArch(archId, cfg) {
  let failures = 0;
  const m = cfg.model;
  const perImg = m.channels * m.imgSize * m.imgSize;
  console.log(`--- ${archId} ---`);
  buildModel(cfg);
  S.cfg = cfg;
  S.emaDecay = 0;
  EMA = null;
  assemblePool();
  S.opt = makeOptimizer(cfg.train.optimizer, cfg);
  S.trainRng = mulberry32(5);
  // pre-train so zero-init layers become non-zero and the gradient check
  // exercises the ENTIRE graph
  for (let i = 0; i < 6; i++) {
    S.step = i;
    trainStep();
  }
  const nParams = PARAMS.reduce((a, p) => a + p.w.length, 0);
  console.log(`  pre-train 6 steps · loss ${S.lossEma.toFixed(4)} · ${nParams.toLocaleString()} params · ${PARAMS.length} tensors`);
  if (!isFinite(S.lossEma)) {
    console.error(`  FAIL ${archId} pre-train loss NaN`);
    return 1;
  }

  // fixed batch for the gradient check
  const B = 4;
  const x0 = new Float32Array(B * perImg);
  for (let b = 0; b < B; b++) {
    const src = S.trainIdx[b % S.trainIdx.length] * perImg;
    x0.set(S.pool.subarray(src, src + perImg), b * perImg);
  }
  // GAD evaluates a detached fake for the discriminator direction — freeze
  // it once so the numeric and analytic gradients see the same objective
  let frozenFake = null;
  const isGad = archId === "gad";
  if (isGad) {
    S.trainRng = mulberry32(777);
    PHASE = "eval";
    frozenFake = S.arch.trainLoss(x0, B, false).fake;
  }
  const lossValue = () => {
    S.trainRng = mulberry32(777); // identical noise draws every call
    PHASE = "eval"; // dropout identity → deterministic multi-pass losses
    return S.arch.trainLoss(x0, B, false, frozenFake, isGad).loss;
  };
  const baseLoss = lossValue();
  if (!isFinite(baseLoss)) {
    console.error(`  FAIL ${archId} loss NaN on fixed batch`);
    return failures + 1;
  }

  // analytic gradients (same fixed seed → same noise)
  S.trainRng = mulberry32(777);
  PHASE = "eval";
  S.arch.trainLoss(x0, B, true, frozenFake, isGad);

  // one pick per distinct name kind + specific interesting tensors
  const picks = [];
  const seen = new Set();
  PARAMS.forEach((p, i) => {
    const kind = p.name.replace(/\d+\./g, "").replace(/\.\w+$/, "");
    if (!seen.has(kind)) {
      seen.add(kind);
      picks.push(i);
    }
  });
  [
    "ar.embed.w", "ar.pos.w", "ar.blocks.0.attn.qkv.w", "ar.blocks.0.mlp.fc2.w", "ar.head.w",
    "dit.temb.1.w", "dit.blocks.0.ada.w", "dit.blocks.0.attn.qkv.w", "dit.blocks.0.ca.q.w",
    "dit.blocks.0.ca.kv.w", "dit.blocks.0.mlp.fc1.w", "dit.out.w",
    "lf.in.w", "lf.g1.b0.ada.w", "lf.g1.b1.attn.qkv.w", "lf.out.w",
    "lat.in.w", "lat.out.w", "pix.in.w", "pix.out.w",
    "rd.fcIn.w", "rd.out.w",
    "d.h1.w", "d.h2.w",
    "temb.1.w", "d0.0.c1.w", "u0.0.tproj.w", "out.w", "mid.attn.qkv.w",
  ].forEach((nm) => {
    const i = PARAMS.findIndex((p) => p.name === nm);
    if (i >= 0 && !picks.includes(i)) picks.push(i);
  });

  const h = 4e-3; // larger step: float32 loss noise ~1e-7 makes 1e-3 differences unreliable
  let checked = 0;
  let subPrecision = 0;
  let maxRel = 0;
  for (const pi of picks) {
    const p = PARAMS[pi];
    const nCheck = Math.min(4, p.w.length);
    for (let c = 0; c < nCheck; c++) {
      const idx = Math.floor(((c + 1) * 123457) % p.w.length);
      const orig = p.w[idx];
      p.w[idx] = orig + h;
      const lp = lossValue();
      p.w[idx] = orig - h;
      const lm = lossValue();
      p.w[idx] = orig;
      const num = (lp - lm) / (2 * h);
      const ana = p.gw[idx];
      const rel = Math.abs(num - ana) / Math.max(1e-8, Math.abs(num) + Math.abs(ana));
      const absDiff = Math.abs(num - ana);
      if (!(rel <= maxRel)) maxRel = rel;
      // float32 finite differences cannot resolve gradients below ~1e-5
      // (loss ≈ O(1), h = 4e-3): skip picks where BOTH estimates are that small
      if (Math.abs(num) < 2e-5 && Math.abs(ana) < 2e-5) {
        subPrecision++;
        continue;
      }
      if (!(rel <= 0.1 || absDiff < 2e-6)) {
        console.error(`  FAIL grad ${archId} ${p.name}[${idx}] num=${num.toExponential(4)} ana=${ana.toExponential(4)} rel=${rel.toFixed(4)}`);
        failures++;
      }
      checked++;
    }
  }
  console.log(`  gradcheck: ${checked} tensors checked · ${subPrecision} below-float32-precision (skipped) · max rel err ${(maxRel * 100).toFixed(3)}% · ${failures === 0 ? "PASS" : "FAIL"}`);

  // training smoke: the objective must fall (for GAD the adversarial game
  // can raise the combined number, so its diffusion component is checked)
  const tA = now();
  const losses = [];
  for (let i = 0; i < 40; i++) {
    S.step = i;
    const { loss, gradNorm, parts } = trainStep();
    losses.push(archId === "gad" && parts ? parts.diffusion : loss);
    if (!isFinite(loss) || !isFinite(gradNorm)) {
      console.error(`  FAIL ${archId} training NaN at step ${i}`);
      failures++;
      break;
    }
  }
  S.step = 40;
  const msPer = (now() - tA) / 40;
  const first = losses[0];
  const last = losses[losses.length - 1];
  const what = archId === "gad" ? "diffusion loss" : "loss";
  console.log(`  train smoke: ${what} ${first.toFixed(4)} → ${last.toFixed(4)} in 40 steps (${msPer.toFixed(1)} ms/step)`);
  if (archId === "gad") {
    // adversarial training is NOT monotone — the diffusion term may wobble
    // while the D/G game plays out; only divergence counts as failure
    if (!(last < first * 1.5)) {
      console.error(`  FAIL ${archId} diffusion loss exploded`);
      failures++;
    }
  } else if (!(last < first)) {
    console.error(`  FAIL ${archId} ${what} did not decrease`);
    failures++;
  }

  // sampler + trajectory smoke
  const tS = now();
  const samp = sampleBatch({ batch: 2, steps: 5, sampler: "ddim", eta: 0.3, seed: 11, useEMA: false, wantTraj: true, trajPoints: 4 });
  let mn = Infinity, mx = -Infinity;
  for (const v of samp.grid) {
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  console.log(`  sampler: 2 imgs · 5 steps · ${(now() - tS).toFixed(0)}ms · range [${mn.toFixed(2)}, ${mx.toFixed(2)}] · traj ${samp.trajPoints} pts`);
  if (!isFinite(mn) || !isFinite(mx)) {
    console.error(`  FAIL ${archId} sampler NaN`);
    failures++;
  }
  if (samp.trajPoints !== 4) {
    console.error(`  FAIL ${archId} traj points ${samp.trajPoints}`);
    failures++;
  }

  // metrics smoke
  const mtr = computeMetrics(samp.grid, 2);
  if (!isFinite(mtr.pixelFrechet) || mtr.pixelFrechet < 0) {
    console.error(`  FAIL ${archId} frechet ${mtr.pixelFrechet}`);
    failures++;
  } else {
    console.log(`  metrics: Fréchet=${mtr.pixelFrechet.toFixed(3)} diversity=${mtr.diversity.toFixed(3)} (dataset ${mtr.datasetCount})`);
  }

  // export → import round-trip
  S.stepsTrained = 40;
  const ex = exportWeights();
  const ck = (a) => {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * ((i % 13) + 1);
    return s;
  };
  const before = PARAMS.map((p) => ck(p.w));
  buildModel(cfg); // fresh identical model (same seed → same layout + init)
  const imp = importWeights(ex.buffer);
  let bad = 0;
  for (let i = 0; i < PARAMS.length; i++) if (ck(PARAMS[i].w) !== before[i]) bad++;
  if (bad !== 0 || imp.params !== ex.params || imp.trainedSteps !== 40) {
    console.error(`  FAIL ${archId} weights round-trip: ${bad} corrupted tensors · ${imp.params}/${ex.params} params`);
    failures++;
  } else {
    console.log(`  weights round-trip: ${imp.params.toLocaleString()} params · ${imp.trainedSteps} steps · PASS`);
  }

  // resume smoke: startRun continues from the imported step count
  S.cfg = cfg;
  S.trainRng = mulberry32(9);
  startRun();
  if (S.step !== 40 || S.training !== true) {
    console.error(`  FAIL ${archId} resume: step=${S.step} training=${S.training}`);
    failures++;
  } else {
    // stop immediately — the chunk loop would keep training otherwise
    S.training = false;
    console.log(`  resume: startRun continues from step ${S.step} (total ${S.totalSteps}) · PASS`);
  }
  return failures;
}

function runSelfTest() {
  let failures = 0;
  const t0 = now();
  const configs = selfTestConfigs();

  for (const [archId, cfg] of Object.entries(configs)) {
    failures += testArch(archId, cfg);
  }

  // header-alignment round-trip (name lengths → headerLen % 4 = 1,2,3,0)
  {
    const cfg = configs.unet;
    buildModel(cfg);
    S.cfg = cfg;
    const ck = (a) => {
      let s = 0;
      for (let i = 0; i < a.length; i++) s += a[i] * ((i % 13) + 1);
      return s;
    };
    let alignFails = 0;
    for (const nm of ["x", "xy", "xyz", "wxyz"]) {
      cfg.experimentName = nm;
      S.cfg.experimentName = nm;
      S.stepsTrained = 60;
      const ex = exportWeights();
      const before = PARAMS.map((p) => ck(p.w));
      buildModel(cfg);
      const imp = importWeights(ex.buffer);
      let bad = 0;
      for (let i = 0; i < PARAMS.length; i++) if (ck(PARAMS[i].w) !== before[i]) bad++;
      if (bad !== 0 || imp.params !== ex.params || imp.trainedSteps !== 60) alignFails++;
    }
    console.log(`header-alignment round-trip (unet): ${alignFails === 0 ? "PASS" : "FAIL"}`);
    failures += alignFails;
  }

  console.log(`SELFTEST ${failures === 0 ? "PASS" : "FAIL"} · ${failures} failures · ${(now() - t0).toFixed(0)}ms total`);
  if (typeof process !== "undefined") process.exit(failures === 0 ? 0 : 1);
}
