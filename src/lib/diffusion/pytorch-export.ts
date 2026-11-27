// ============================================================
// DiffusionLab — Python / PyTorch kit export
// Packages the exact design from the Design tab into a .zip that
// trains, samples and evaluates the SAME model with PyTorch:
//   model.py / diffusion.py / rng.py / dataset.py / lab_io.py
//   train.py / sample.py / evaluate.py + config.json + layout.json
//   weights.npz (when trained weights exist) + data/*.npz
// Weights are split by scripts against the worker's PARAMS order
// (weight-layout.ts) and stored name-addressed so the generated
// PyTorch state_dict loads them 1:1.
// ============================================================

import { zipSync } from "fflate"
import { computeArchStats, fmtParams, type LabConfig } from "./types"
import {
  buildTensorLayout,
  parseWeightsBuffer,
  layoutTotalParams,
  type TensorSpec,
} from "./weight-layout"
import { genSynthetic } from "./synthetic"

export interface PyKitDataset {
  images: Float32Array
  count: number
}

export interface PyKitWeights {
  params: number
  trainedSteps: number
  modelKey: string
  modelTensors: Float32Array[]
  emaTensors: Float32Array[] | null
  emaInitTensors: Float32Array[] | null
  emaDecay: number
  emaStep: number
}

export interface PyKitInput {
  config: LabConfig
  weights: PyKitWeights | null
  synthetic: PyKitDataset | null
  real: PyKitDataset | null
  uploads: PyKitDataset | null
}

/* ------------------------------------------------------------
 * .npy / .npz writers (numpy-compatible, little-endian)
 * ------------------------------------------------------------ */

function shapeRepr(shape: number[]): string {
  if (shape.length === 1) return `(${shape[0]},)`
  return `(${shape.join(", ")})`
}

function npyBytes(descr: string, itemSize: number, data: ArrayBufferLike, byteOffset: number, count: number, shape: number[]): Uint8Array {
  const dict = `{'descr': '${descr}', 'fortran_order': False, 'shape': ${shapeRepr(shape)}, }`
  const baseLen = 10 + dict.length + 1
  const pad = (64 - (baseLen % 64)) % 64
  const header = dict + " ".repeat(pad) + "\n"
  const out = new Uint8Array(10 + header.length + count * itemSize)
  out.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0], 0)
  new DataView(out.buffer).setUint16(8, header.length, true)
  for (let i = 0; i < header.length; i++) out[10 + i] = header.charCodeAt(i)
  out.set(new Uint8Array(data, byteOffset, count * itemSize), 10 + header.length)
  return out
}

/** float32 .npy — data must be little-endian float32 (JS native). */
function npyFloat32(data: Float32Array, shape: number[]): Uint8Array {
  if (data.length !== shape.reduce((a, b) => a * b, 1)) {
    throw new Error(`npy shape mismatch: ${data.length} vs ${shape.join("x")}`)
  }
  return npyBytes("<f4", 4, data.buffer, data.byteOffset, data.length, shape)
}

function npyInt64(values: number[]): Uint8Array {
  const buf = new ArrayBuffer(values.length * 8)
  const dv = new DataView(buf)
  values.forEach((v, i) => dv.setBigInt64(i * 8, BigInt(Math.round(v)), true))
  return npyBytes("<i8", 8, buf, 0, values.length, [values.length])
}

function npyFloat64(values: number[]): Uint8Array {
  const buf = new ArrayBuffer(values.length * 8)
  const dv = new DataView(buf)
  values.forEach((v, i) => dv.setFloat64(i * 8, v, true))
  return npyBytes("<f8", 8, buf, 0, values.length, [values.length])
}

/** Build a .npz (zip of .npy files) with store-level compression. */
function npzSync(entries: Record<string, Uint8Array>): Uint8Array {
  const renamed: Record<string, Uint8Array> = {}
  for (const [k, v] of Object.entries(entries)) renamed[`${k}.npy`] = v
  return zipSync(renamed, { level: 0 })
}

/* ------------------------------------------------------------
 * weight.npz assembly (name-addressed tensors, PyTorch keys)
 * ------------------------------------------------------------ */

function weightsNpz(weights: PyKitWeights, specs: TensorSpec[]): Uint8Array {
  if (weights.modelTensors.length !== specs.length) {
    throw new Error("weights/layout tensor count mismatch")
  }
  const entries: Record<string, Uint8Array> = {}
  specs.forEach((s, i) => {
    entries[`model.${s.py}`] = npyFloat32(weights.modelTensors[i], [s.numel])
  })
  if (weights.emaTensors) {
    specs.forEach((s, i) => {
      entries[`ema.${s.py}`] = npyFloat32(weights.emaTensors![i], [s.numel])
    })
  }
  if (weights.emaInitTensors) {
    specs.forEach((s, i) => {
      entries[`ema_init.${s.py}`] = npyFloat32(weights.emaInitTensors![i], [s.numel])
    })
  }
  entries["meta.trained_steps"] = npyInt64([weights.trainedSteps])
  entries["meta.ema_decay"] = npyFloat64([weights.emaDecay])
  entries["meta.ema_step"] = npyInt64([weights.emaStep])
  entries["meta.params"] = npyInt64([weights.params])
  return npzSync(entries)
}

function datasetNpz(images: Float32Array, count: number, c: number, size: number): Uint8Array {
  return npzSync({ images: npyFloat32(images, [count, c, size, size]) })
}

/* ------------------------------------------------------------
 * Python sources (config-generic — everything is read from
 * config.json at runtime, so the same files serve any design)
 * ------------------------------------------------------------ */

const PY_RNG = `"""DiffusionLab kit — RNG utilities.

Bit-exact port of the browser engine's PRNG. Every random decision in
the lab (batch order, flip coins, timesteps, gaussian noise, sampler
noise) flows through mulberry32 seeded from the config, so porting it
1:1 keeps the Python kit's randomness behaviorally identical.
"""

import math

_MASK = 0xFFFFFFFF


def _imul(a, b):
    """Math.imul — 32-bit integer multiply (bit-exact)."""
    return ((a & _MASK) * (b & _MASK)) & _MASK


class Mulberry32:
    """mulberry32 — bit-exact port of the JS implementation."""

    def __init__(self, seed):
        self.a = seed & _MASK

    def __call__(self):
        a = (self.a + 0x6D2B79F5) & _MASK
        self.a = a
        t = _imul(a ^ (a >> 15), (1 | a) & _MASK)
        t = ((t + _imul(t ^ (t >> 7), (61 | t) & _MASK)) & _MASK) ^ t
        return ((t ^ (t >> 14)) & _MASK) / 4294967296


def gauss(rng):
    """Standard normal via Box-Muller — mirrors the engine's gauss()."""
    u1 = rng()
    while u1 < 1e-12:
        u1 = rng()
    u2 = rng()
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def js_round(x):
    """JS Math.round — halves round toward +inf (Python round is banker's)."""
    return math.floor(x + 0.5)
`

const PY_DIFFUSION = `"""DiffusionLab kit — noise schedule + DDPM/DDIM samplers.

Exact port of the Web Worker engine (diffusion-worker.js): same beta
schedules (linear / quadratic / cosine), same timestep indexing
(1..T), same DDIM update with the eta-stochastic term.
"""

import math

import numpy as np

from rng import Mulberry32, gauss, js_round


def build_schedule(diff_cfg):
    """Return {"T", "beta", "alphas_cumprod"} float64 arrays of length T+1."""
    T = int(diff_cfg["timesteps"])
    beta = np.zeros(T + 1, dtype=np.float64)
    ab = np.ones(T + 1, dtype=np.float64)
    kind = diff_cfg["betaSchedule"]
    b0 = float(diff_cfg["betaStart"])
    b1 = float(diff_cfg["betaEnd"])
    if kind == "linear":
        for t in range(1, T + 1):
            beta[t] = b0 + (b1 - b0) * (t - 1) / (T - 1)
    elif kind == "quadratic":
        a, b = math.sqrt(b0), math.sqrt(b1)
        for t in range(1, T + 1):
            v = a + (b - a) * (t - 1) / (T - 1)
            beta[t] = v * v
    else:  # cosine
        def f(t):
            return math.cos(((t / T + 0.008) / 1.008) * math.pi / 2) ** 2

        f0 = f(0)
        prev = 1.0
        for t in range(1, T + 1):
            ab_t = max(0.001, f(t) / f0)
            beta[t] = min(0.999, 1.0 - ab_t / prev)
            prev = ab_t
    for t in range(1, T + 1):
        ab[t] = ab[t - 1] * (1.0 - beta[t])
    return {"T": T, "beta": beta, "alphas_cumprod": ab}


def forward_diffuse(x0, sched, rng):
    """xt = sqrt(ab_t) * x0 + sqrt(1 - ab_t) * eps with t ~ U{1..T}.

    Mirrors the engine's draw order: timestep first, then per-pixel
    noise, per image.
    """
    B, C, H, W = x0.shape
    T = sched["T"]
    ab = sched["alphas_cumprod"]
    ts = np.empty(B, dtype=np.int64)
    eps = np.empty_like(x0)
    xt = np.empty_like(x0)
    per = C * H * W
    for b in range(B):
        ts[b] = 1 + int(rng() * T)
        sa = math.sqrt(ab[ts[b]])
        sb = math.sqrt(1.0 - ab[ts[b]])
        noise = np.array([gauss(rng) for _ in range(per)], dtype=np.float32)
        eps[b] = noise.reshape(C, H, W)
        xt[b] = sa * x0[b] + sb * eps[b]
    return xt, eps, ts


def ema_corrected_arrays(ema, ema_init, decay, step):
    """Bias-corrected EMA — the engine's withWeights('ema') math:

        w_eff = (ema - init * decay**step) / (1 - decay**step)

    Returns None when the correction is not yet meaningful (denominator
    < 0.05, like the engine) — callers fall back to the raw weights.
    """
    if not ema or not ema_init:
        return None
    bias = float(decay) ** int(step)
    denom = 1.0 - bias
    if denom < 0.05:
        return None
    return {k: (ema[k] - ema_init[k] * bias) / denom for k in ema}


def sample_batch(model, sched, cfg, opts, device):
    """DDPM/DDIM sampler — exact port of the engine's sampleBatch.

    opts: {batch, steps, sampler: "ddim"|"ddpm", eta, seed,
           wantTraj, trajPoints}
    Returns (x [B,C,H,W] numpy in [-1,1]ish, traj list, x0_est list).
    """
    m = cfg["model"]
    C, size = int(m["channels"]), int(m["imgSize"])
    B = max(1, int(opts["batch"]))
    steps = max(2, int(opts["steps"]))
    T = sched["T"]
    ab = sched["alphas_cumprod"]
    sampler = opts.get("sampler", "ddim")
    eta = float(opts.get("eta", 0.0))
    use_eta = 1.0 if sampler == "ddpm" else eta

    rng = Mulberry32(int(opts.get("seed", 1)) or 1)
    x = np.array(
        [gauss(rng) for _ in range(B * C * size * size)], dtype=np.float32
    ).reshape(B, C, size, size)

    want_traj = bool(opts.get("wantTraj", False))
    K = max(2, int(opts.get("trajPoints", 6)))
    capture = {js_round(j * (steps - 1) / (K - 1)) for j in range(K)}

    traj, x0_est = [], []
    import torch

    model.eval()
    with torch.no_grad():
        for s in range(steps - 1, -1, -1):
            t_cur = max(1, js_round((s + 1) * T / steps))
            t_prev = js_round(s * T / steps) if s > 0 else 0
            ab_cur = ab[t_cur]
            ab_prev = ab[t_prev] if t_prev > 0 else 1.0
            ts = torch.full((B,), t_cur, dtype=torch.long, device=device)
            pred = model(torch.from_numpy(x).to(device), ts).cpu().numpy()

            sa = math.sqrt(ab_cur)
            sb = math.sqrt(1.0 - ab_cur)
            x0h = (x - sb * pred) / sa
            if want_traj and s in capture:
                x0_est.append(x0h[0:1].copy())

            if use_eta > 0:
                sigma = (
                    use_eta
                    * math.sqrt((1.0 - ab_prev) / (1.0 - ab_cur))
                    * math.sqrt(max(0.0, 1.0 - ab_cur / ab_prev))
                )
            else:
                sigma = 0.0
            sa_p = math.sqrt(ab_prev)
            sb_p = math.sqrt(max(0.0, 1.0 - ab_prev - sigma * sigma))

            if sigma > 0 and s > 0:
                z = np.array(
                    [gauss(rng) for _ in range(B * C * size * size)], dtype=np.float32
                ).reshape(B, C, size, size)
            else:
                z = np.float32(0.0)
            x = sa_p * x0h + sb_p * pred + sigma * z

            if want_traj and s in capture:
                traj.append(x[0:1].copy())
    return x, traj, x0_est
`

const PY_HYBRIDS = `"""DiffusionLab kit — the five hybrid architectures, ported to PyTorch.

TransDiff (AR encoder + flow DiT), HART (AR tokens + residual MLP),
Hi-DiT (dual-stream shared DiT), LaTtE-Flow (timestep expert groups)
and GAD (one U-Net as G + D). state_dict keys match weights.npz exactly,
so the browser-trained weights load 1:1. build_model(cfg) also returns
the classic U-Net for the "unet" architecture — everything downstream
(train.py / sample.py / evaluate.py) is architecture-agnostic.
"""

import json
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import UNet

TOK_LEVELS = 4


def hybrid_heads(cfg):
    hy = cfg["model"].get("hybrid", {})
    W = int(hy.get("width", 48))
    heads = int(hy.get("heads", 4))
    return heads if W % heads == 0 else 1


def hybrid_patch(size):
    return 2 if size <= 8 else 4


def hybrid_grid(size):
    return 2 if size <= 8 else 4


def tokenize_images(x):
    """Fixed semantic tokenizer (identical to the engine): each g*g cell's
    mean color is quantized to 4 bins per channel -> one token per cell."""
    B, C, H, W = x.shape
    g = hybrid_grid(H)
    cell = H // g
    pooled = F.avg_pool2d(x, cell)
    lv = ((pooled + 1.0) * 0.5 * TOK_LEVELS).long().clamp(0, TOK_LEVELS - 1)
    ids = torch.zeros(B, g * g, dtype=torch.long, device=x.device)
    powLv = [16, 4, 1] if C == 3 else [1]
    for c in range(C):
        ids = ids + lv[:, c].reshape(B, g * g) * powLv[c]
    vals = (lv.float() + 0.5) / TOK_LEVELS * 2.0 - 1.0
    coarse = vals.repeat_interleave(cell, dim=2).repeat_interleave(cell, dim=3)
    return ids, coarse


def patchify(x, p):
    B, C, H, W = x.shape
    out = x.reshape(B, C, H // p, p, W // p, p)
    out = out.permute(0, 2, 4, 1, 3, 5)
    return out.reshape(B, (H // p) * (W // p), C * p * p)


def unpatchify(t, p, C):
    B, N, D = t.shape
    g = int(math.isqrt(N))
    out = t.reshape(B, g, g, C, p, p)
    out = out.permute(0, 3, 1, 4, 2, 5)
    return out.reshape(B, C, g * p, g * p)


def sinusoidal_feat(t, dim):
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=t.device, dtype=torch.float32)
        / max(half - 1, 1)
    )
    args = t.reshape(-1, 1).float() * freqs.reshape(1, -1)
    feats = torch.stack([torch.sin(args), torch.cos(args)], dim=-1).reshape(t.shape[0], 2 * half)
    if 2 * half != dim:
        feats = F.pad(feats, (0, dim - 2 * half))
    return feats


class PosEmb(nn.Module):
    def __init__(self, Lmax, D):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(Lmax, D) * 0.02)

    def forward(self, x):
        return x + self.weight[: x.shape[1]].unsqueeze(0)


def make_temb(dim, W):
    """[Linear(dim,W), Linear(W,W)] as a ModuleList — keys temb.0 / temb.1."""

    class _T(nn.Module):
        def __init__(self):
            super().__init__()
            self.temb = nn.ModuleList([nn.Linear(dim, W), nn.Linear(W, W)])
            self.dim = dim

        def forward(self, t):
            return self.temb[1](F.silu(self.temb[0](sinusoidal_feat(t, self.dim))))

    return _T()


class CausalSelfAttn(nn.Module):
    def __init__(self, W, heads):
        super().__init__()
        if W % heads != 0:
            heads = 1
        self.heads = heads
        self.hd = W // heads
        self.scale = 1.0 / math.sqrt(self.hd)
        self.qkv = nn.Linear(W, 3 * W)
        self.proj = nn.Linear(W, W)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        q = q.view(B, N, self.heads, self.hd).transpose(1, 2)
        k = k.view(B, N, self.heads, self.hd).transpose(1, 2)
        v = v.view(B, N, self.heads, self.hd).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * self.scale
        mask = torch.triu(torch.ones(N, N, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
        att = torch.softmax(att, dim=-1)
        o = (att @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj(o)


class SeqSelfAttn(nn.Module):
    def __init__(self, W, heads):
        super().__init__()
        if W % heads != 0:
            heads = 1
        self.heads = heads
        self.hd = W // heads
        self.scale = 1.0 / math.sqrt(self.hd)
        self.qkv = nn.Linear(W, 3 * W)
        self.proj = nn.Linear(W, W)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        q = q.view(B, N, self.heads, self.hd).transpose(1, 2)
        k = k.view(B, N, self.heads, self.hd).transpose(1, 2)
        v = v.view(B, N, self.heads, self.hd).transpose(1, 2)
        att = torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        o = (att @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj(o)


class SeqCrossAttn(nn.Module):
    def __init__(self, W, heads):
        super().__init__()
        if W % heads != 0:
            heads = 1
        self.heads = heads
        self.hd = W // heads
        self.scale = 1.0 / math.sqrt(self.hd)
        self.q = nn.Linear(W, W)
        self.kv = nn.Linear(W, 2 * W)
        self.proj = nn.Linear(W, W)

    def forward(self, x, ctx):
        B, N, D = x.shape
        M = ctx.shape[1]
        q = self.q(x).view(B, N, self.heads, self.hd).transpose(1, 2)
        k, v = self.kv(ctx).split(D, dim=-1)
        k = k.view(B, M, self.heads, self.hd).transpose(1, 2)
        v = v.view(B, M, self.heads, self.hd).transpose(1, 2)
        att = torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        o = (att @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj(o)


class ARBlock(nn.Module):
    def __init__(self, W, heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(W)
        self.attn = CausalSelfAttn(W, heads)
        self.ln2 = nn.LayerNorm(W)
        self.mlp = nn.ModuleDict(
            {"fc1": nn.Linear(W, 4 * W), "fc2": nn.Linear(4 * W, W)}
        )

    def forward(self, x):
        h = x + self.attn(self.ln1(x))
        m = self.mlp["fc2"](F.silu(self.mlp["fc1"](self.ln2(h))))
        return h + m


class DiTBlock(nn.Module):
    """adaLN-Zero DiT block: x + g1*attn(mod1(LN1(x))); x + g2*mlp(mod2(LN2(x)))."""

    def __init__(self, W, heads):
        super().__init__()
        self.ada = nn.Linear(W, 6 * W)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)
        self.ln1 = nn.LayerNorm(W)
        self.attn = SeqSelfAttn(W, heads)
        self.ln2 = nn.LayerNorm(W)
        self.mlp = nn.ModuleDict(
            {"fc1": nn.Linear(W, 4 * W), "fc2": nn.Linear(4 * W, W)}
        )

    def forward(self, x, temb, ctx=None):
        md = self.ada(temb)
        Wd = x.shape[-1]
        s1, h1, g1 = md[:, 0:Wd], md[:, Wd : 2 * Wd], md[:, 2 * Wd : 3 * Wd]
        s2, h2, g2 = md[:, 3 * Wd : 4 * Wd], md[:, 4 * Wd : 5 * Wd], md[:, 5 * Wd : 6 * Wd]
        z = self.ln1(x) * (1 + s1.unsqueeze(1)) + h1.unsqueeze(1)
        x = x + g1.unsqueeze(1) * self.attn(z)
        z = self.ln2(x) * (1 + s2.unsqueeze(1)) + h2.unsqueeze(1)
        m = self.mlp["fc2"](F.silu(self.mlp["fc1"](z)))
        return x + g2.unsqueeze(1) * m


class DiTXBlock(nn.Module):
    """adaLN DiT block with cross-attention: self -> cross(ctx) -> mlp."""

    def __init__(self, W, heads):
        super().__init__()
        self.ada = nn.Linear(W, 9 * W)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)
        self.ln1 = nn.LayerNorm(W)
        self.attn = SeqSelfAttn(W, heads)
        self.ln2 = nn.LayerNorm(W)
        self.ca = SeqCrossAttn(W, heads)
        self.ln3 = nn.LayerNorm(W)
        self.mlp = nn.ModuleDict(
            {"fc1": nn.Linear(W, 4 * W), "fc2": nn.Linear(4 * W, W)}
        )

    def forward(self, x, temb, ctx):
        md = self.ada(temb)
        Wd = x.shape[-1]
        s1, h1, g1 = md[:, 0:Wd], md[:, Wd : 2 * Wd], md[:, 2 * Wd : 3 * Wd]
        s2, h2, g2 = md[:, 3 * Wd : 4 * Wd], md[:, 4 * Wd : 5 * Wd], md[:, 5 * Wd : 6 * Wd]
        s3, h3, g3 = md[:, 6 * Wd : 7 * Wd], md[:, 7 * Wd : 8 * Wd], md[:, 8 * Wd : 9 * Wd]
        z = self.ln1(x) * (1 + s1.unsqueeze(1)) + h1.unsqueeze(1)
        x = x + g1.unsqueeze(1) * self.attn(z)
        z = self.ln2(x) * (1 + s2.unsqueeze(1)) + h2.unsqueeze(1)
        x = x + g2.unsqueeze(1) * self.ca(z, ctx)
        z = self.ln3(x) * (1 + s3.unsqueeze(1)) + h3.unsqueeze(1)
        m = self.mlp["fc2"](F.silu(self.mlp["fc1"](z)))
        return x + g3.unsqueeze(1) * m


class ARStage(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m = cfg["model"]
        hy = m.get("hybrid", {})
        self.W = int(hy.get("width", 48))
        self.ar_depth = max(1, int(hy.get("arDepth", 2)))
        self.heads = hybrid_heads(cfg)
        g = hybrid_grid(int(m["imgSize"]))
        self.tok_L = g * g
        self.vocab1 = int(TOK_LEVELS ** int(m["channels"])) + 1
        self.embed = nn.Embedding(self.vocab1, self.W)
        self.pos = PosEmb(self.tok_L + 1, self.W)
        self.blocks = nn.ModuleList([ARBlock(self.W, self.heads) for _ in range(self.ar_depth)])
        self.lnF = nn.LayerNorm(self.W)
        self.head = nn.Linear(self.W, self.vocab1)

    def forward(self, ids):
        h = self.pos(self.embed(ids))
        for blk in self.blocks:
            h = blk(h)
        h = self.lnF(h)
        return self.head(h), h


def ar_ce_loss(ar, ids, L):
    """Token cross-entropy (teacher forcing) + hidden states."""
    logits, hidden = ar(ids)
    ce = F.cross_entropy(
        logits[:, :L].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1)
    )
    return ce, hidden


class DiTDecoder(nn.Module):
    """TransDiff's stage B — everything under the \`dit.\` namespace."""

    def __init__(self, cfg, W, heads, depth):
        super().__init__()
        m = cfg["model"]
        size = int(m["imgSize"])
        self.C = int(m["channels"])
        self.p = hybrid_patch(size)
        self.ntok = (size // self.p) ** 2
        self.W = W
        self.temb = make_temb(int(m["timeEmbDim"]), W).temb
        self.temb_dim = int(m["timeEmbDim"])
        self.add_module("in", nn.Linear(self.C * self.p * self.p, W))
        self.pos = PosEmb(self.ntok, W)
        self.blocks = nn.ModuleList([DiTXBlock(W, heads) for _ in range(depth)])
        self.lnF = nn.LayerNorm(W)
        self.out = nn.Linear(W, self.C * self.p * self.p)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, xt, t, hidden):
        h = self.pos(self._modules["in"](patchify(xt, self.p)))
        temb = self.temb[1](F.silu(self.temb[0](sinusoidal_feat(t * 1000.0, self.temb_dim))))
        for blk in self.blocks:
            h = blk(h, temb, hidden)
        h = self.lnF(h)
        return unpatchify(self.out(h), self.p, self.C)


class TransDiff(nn.Module):
    """AR semantic encoder + flow-matching DiT decoder (cross-attention)."""

    def __init__(self, cfg):
        super().__init__()
        hy = cfg["model"].get("hybrid", {})
        self.W = int(hy.get("width", 48))
        self.depth = int(hy.get("depth", 3))
        heads = hybrid_heads(cfg)
        self.ar = ARStage(cfg)
        self.dit = DiTDecoder(cfg, self.W, heads, self.depth)

    def forward(self, xt, t, ctx):
        return self.dit(xt, t, ctx)

    @torch.no_grad()
    def sample(self, batch, steps, device, generator=None):
        L, V1 = self.ar.tok_L, self.ar.vocab1
        ids = torch.full((batch, L + 1), V1 - 1, dtype=torch.long, device=device)
        for pos in range(1, L + 1):
            logits, _ = self.ar(ids[:, : pos + 1])
            probs = torch.softmax(logits[:, -1] / 0.9, dim=-1)
            if generator is not None:
                next_ids = torch.multinomial(probs.cpu(), 1, generator=generator).to(device)
            else:
                next_ids = torch.multinomial(probs, 1)
            ids[:, pos] = next_ids.squeeze(-1)
        _, hidden = self.ar(ids)
        size = self.dit.p * int(math.isqrt(self.dit.ntok))
        x = torch.randn(batch, self.dit.C, size, size, device=device)
        for s in range(steps):
            t = torch.full((batch,), (s + 0.5) / steps, device=device)
            v = self.dit(x, t, hidden)
            x = x + v / steps
        return x


class ResidualMLP(nn.Module):
    """HART's stage C — everything under the \`rd.\` namespace."""

    def __init__(self, cfg, W):
        super().__init__()
        m = cfg["model"]
        size = int(m["imgSize"])
        self.C = int(m["channels"])
        self.per_img = self.C * size * size
        self.W = W
        self.hid = 2 * W
        self.temb = make_temb(int(m["timeEmbDim"]), W).temb
        self.temb_dim = int(m["timeEmbDim"])
        self.cond = nn.Linear(W, W)
        self.fc_in = nn.Linear(self.per_img + 2 * W, self.hid)
        self.fc_mid = nn.Linear(self.hid, self.hid)
        self.out = nn.Linear(self.hid, self.per_img)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, rt, ts, cond_vec):
        temb = self.temb[1](F.silu(self.temb[0](sinusoidal_feat(ts, self.temb_dim))))
        c = self.cond(cond_vec)
        inp = torch.cat([rt.reshape(rt.shape[0], -1), c, temb], dim=-1)
        h = self.fc_mid(F.silu(self.fc_in(inp)))
        return self.out(F.silu(h)).reshape(rt.shape)


class HART(nn.Module):
    """AR discrete tokens + tiny residual diffusion MLP."""

    def __init__(self, cfg):
        super().__init__()
        hy = cfg["model"].get("hybrid", {})
        self.W = int(hy.get("width", 48))
        size = int(cfg["model"]["imgSize"])
        self.C = int(cfg["model"]["channels"])
        self.grid = hybrid_grid(size)
        self.ar = ARStage(cfg)
        self.rd = ResidualMLP(cfg, self.W)

    def forward(self, rt, ts, cond_vec):
        return self.rd(rt, ts, cond_vec)

    @torch.no_grad()
    def sample(self, batch, steps, device, generator=None, sched=None):
        L, V1 = self.ar.tok_L, self.ar.vocab1
        ids = torch.full((batch, L + 1), V1 - 1, dtype=torch.long, device=device)
        for pos in range(1, L + 1):
            logits, _ = self.ar(ids[:, : pos + 1])
            probs = torch.softmax(logits[:, -1] / 0.9, dim=-1)
            if generator is not None:
                next_ids = torch.multinomial(probs.cpu(), 1, generator=generator).to(device)
            else:
                next_ids = torch.multinomial(probs, 1)
            ids[:, pos] = next_ids.squeeze(-1)
        _, hidden = self.ar(ids)
        cond_vec = hidden[:, -1]
        # decode tokens -> coarse image
        g = self.grid
        size = int(math.isqrt(self.rd.per_img // self.C))
        cell = size // g
        lv = ids[:, 1:]
        chans = []
        for c in range(self.C):
            d = 4 ** (self.C - 1 - c)
            ch = (lv // d) % TOK_LEVELS
            chans.append((ch.float() + 0.5) / TOK_LEVELS * 2.0 - 1.0)
        coarse = torch.stack(chans, dim=1).reshape(batch, self.C, g, g)
        coarse = coarse.repeat_interleave(cell, dim=2).repeat_interleave(cell, dim=3)
        # residual diffusion (DDIM, eta 0)
        ab = sched["ab"]
        Tn = len(ab) - 1
        x = torch.randn(batch, self.C, size, size, device=device)
        ts = torch.zeros(batch, device=device)
        for s in range(steps - 1, -1, -1):
            t_cur = max(1, round((s + 1) * Tn / steps))
            t_prev = max(0, round(s * Tn / steps)) if s > 0 else 0
            ab_cur = ab[t_cur]
            ab_prev = ab[t_prev] if t_prev > 0 else 1.0
            ts.fill_(float(t_cur))
            pred = self.rd(x, ts, cond_vec)
            sa, sb = math.sqrt(ab_cur), math.sqrt(1 - ab_cur)
            x0h = (x - sb * pred) / sa
            sa_p, sb_p = math.sqrt(ab_prev), math.sqrt(max(0.0, 1 - ab_prev))
            x = sa_p * x0h + sb_p * pred
        return coarse + x


class HiDiT(nn.Module):
    """Dual-stream DiT: coarse tokens always, pixel tokens gated on t < tau."""

    def __init__(self, cfg):
        super().__init__()
        m = cfg["model"]
        hy = m.get("hybrid", {})
        self.W = int(hy.get("width", 48))
        self.depth = int(hy.get("depth", 4))
        heads = hybrid_heads(cfg)
        self.tau = float(hy.get("tau", 0.5))
        size = int(m["imgSize"])
        self.C = int(m["channels"])
        self.p_lat = 2 if size <= 8 else 4 if size <= 16 else 8
        self.p_pix = self.p_lat // 2
        self.n_lat = (size // self.p_lat) ** 2
        self.n_pix = (size // self.p_pix) ** 2
        self.dit = nn.ModuleDict(
            {
                "temb": make_temb(int(m["timeEmbDim"]), self.W).temb,
                "blocks": nn.ModuleList([DiTBlock(self.W, heads) for _ in range(self.depth)]),
            }
        )
        self.temb_dim = int(m["timeEmbDim"])
        self.lat_in = nn.Linear(self.C * self.p_lat ** 2, self.W)
        self.lat_pos = PosEmb(self.n_lat, self.W)
        self.pix_in = nn.Linear(self.C * self.p_pix ** 2, self.W)
        self.pix_pos = PosEmb(self.n_pix, self.W)
        self.lat_out = nn.Linear(self.W, self.C * self.p_lat ** 2)
        self.pix_out = nn.Linear(self.W, self.C * self.p_pix ** 2)
        for lin in (self.lat_out, self.pix_out):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, x, ts, Tn=1000):
        gate_on = (float(ts[0]) / Tn) < self.tau
        t0 = self.dit["temb"][0]
        t1 = self.dit["temb"][1]
        temb = t1(F.silu(t0(sinusoidal_feat(ts, self.temb_dim))))
        h = self.lat_pos(self.lat_in(patchify(x, self.p_lat)))
        if gate_on:
            pt = self.pix_pos(self.pix_in(patchify(x, self.p_pix)))
            h = torch.cat([h, pt], dim=1)
        for blk in self.dit["blocks"]:
            h = blk(h, temb)
        lat = h[:, : self.n_lat] if gate_on else h
        eps_main = unpatchify(self.lat_out(lat), self.p_lat, self.C)
        if not gate_on:
            return eps_main
        pix = h[:, self.n_lat :]
        eps_detail = unpatchify(self.pix_out(pix), self.p_pix, self.C)
        return eps_main + eps_detail


class LaTTEInner(nn.Module):
    """LaTtE-Flow internals — everything under the \`lf.\` namespace."""

    def __init__(self, cfg):
        super().__init__()
        m = cfg["model"]
        hy = m.get("hybrid", {})
        W = int(hy.get("width", 48))
        depth = max(1, int(hy.get("depth", 6)))
        self.K = max(2, min(4, int(hy.get("groups", 3))))
        self.bpg = max(1, math.ceil(depth / self.K))
        heads = hybrid_heads(cfg)
        size = int(m["imgSize"])
        self.C = int(m["channels"])
        self.p = hybrid_patch(size)
        self.ntok = (size // self.p) ** 2
        self.temb = make_temb(int(m["timeEmbDim"]), W).temb
        self.temb_dim = int(m["timeEmbDim"])
        self.add_module("in", nn.Linear(self.C * self.p * self.p, W))
        self.pos = PosEmb(self.ntok, W)
        self.g = nn.ModuleDict(
            {
                f"g{k}": nn.ModuleDict(
                    {
                        f"b{j}": (
                            DiTXBlock(W, heads) if j == 0 else DiTBlock(W, heads)
                        )
                        for j in range(self.bpg)
                    }
                )
                for k in range(self.K)
            }
        )
        self.lnF = nn.LayerNorm(W)
        self.out = nn.Linear(W, self.C * self.p * self.p)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def group_of_t(self, t):
        k = int(t * self.K)
        return min(max(k, 0), self.K - 1)

    def forward(self, x, t_arr):
        h0 = self.pos(self._modules["in"](patchify(x, self.p)))
        t0 = self.temb[0]
        t1 = self.temb[1]
        temb = t1(F.silu(t0(sinusoidal_feat(t_arr * 1000.0, self.temb_dim))))
        grp = self.group_of_t(float(t_arr[0]))
        h = h0
        for j in range(self.bpg):
            blk = self.g[f"g{grp}"][f"b{j}"]
            h = blk(h, temb, h0)
        h = self.lnF(h)
        return unpatchify(self.out(h), self.p, self.C)


class LaTTEFlow(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.lf = LaTTEInner(cfg)
        self.C = self.lf.C
        self.p = self.lf.p
        self.ntok = self.lf.ntok

    def forward(self, x, t_arr):
        return self.lf(x, t_arr)

    @torch.no_grad()
    def sample(self, batch, steps, device, generator=None):
        size = self.p * int(math.isqrt(self.ntok))
        x = torch.randn(batch, self.C, size, size, device=device)
        for s in range(steps):
            t = torch.full((batch,), (s + 0.5) / steps, device=device)
            v = self.lf(x, t)
            x = x + v / steps
        return x


class GADHead(nn.Module):
    def __init__(self, ch0):
        super().__init__()
        self.h1 = nn.Conv2d(ch0, 4, 3, stride=2, padding=1)
        self.h2 = nn.Linear(4, 1)

    def forward(self, feat):
        return self.h2(F.silu(self.h1(feat)).mean(dim=(2, 3)))


class GAD(UNet):
    """Generative Adversarial Diffusion — the U-Net plus a D head.

    Subclasses UNet so every backbone parameter keeps its unprefixed
    state_dict key; the discriminator head lands under \`d.*\`."""

    def __init__(self, cfg):
        super().__init__(cfg)
        chs = [int(mm) * int(cfg["model"]["baseCh"]) for mm in cfg["model"]["channelMult"]]
        self.d = GADHead(chs[0])
        self.lam = float(cfg["model"].get("hybrid", {}).get("advWeight", 0.05))
        self._feat = None

    def feat_forward(self, x, t):
        """Backbone forward that keeps the pre-head features (like the engine)."""
        temb = self.time_embed(t)
        h = self.conv_in(x)
        skips = []
        for i, level in enumerate(self.down):
            for blk in level:
                h = blk(h, temb)
                skips.append(h)
            if i < len(self.ds):
                h = self.ds[i](h)
        h = self.mid["0"](h, temb)
        if "attn" in self.mid:
            h = self.mid["attn"](h)
        h = self.mid["1"](h, temb)
        for i in range(len(self.up) - 1, -1, -1):
            for blk in self.up[i]:
                h = torch.cat([h, skips.pop()], dim=1)
                h = blk(h, temb)
            if i > 0:
                h = self.us[i - 1](F.interpolate(h, scale_factor=2.0, mode="nearest"))
        self._feat = h
        return self.d(h)


def build_model(cfg):
    """Factory: returns (model, arch_id) for any architecture in the kit."""
    arch = cfg["model"].get("architecture") or "unet"
    if arch == "unet":
        return UNet(cfg), "unet"
    if arch == "transdiff":
        return TransDiff(cfg), "transdiff"
    if arch == "hart":
        return HART(cfg), "hart"
    if arch == "hidit":
        return HiDiT(cfg), "hidit"
    if arch == "latteflow":
        return LaTTEFlow(cfg), "latteflow"
    if arch == "gad":
        return GAD(cfg), "gad"
    raise SystemExit(f"unknown architecture: {arch}")


# ------------------------------------------------------------
# per-architecture training loss (mirrors the engine's trainLoss)
# ------------------------------------------------------------

AR_CE_WEIGHT = 0.1


def make_trainer(cfg, device):
    """Returns fn(model, x0_np, rng) -> (loss_tensor, parts) for the arch."""
    m = cfg["model"]
    arch = m.get("architecture") or "unet"
    C, size = int(m["channels"]), int(m["imgSize"])
    Tn = cfg["diffusion"]["timesteps"]
    ab = None

    # schedule array resolved lazily (train.py passes it per call)
    sched_ab = [1.0]

    def eps_loss(model, x0):
        B = x0.shape[0]
        ts = torch.randint(1, Tn + 1, (B,), device=x0.device)
        ab_t = torch.tensor(sched_ab, dtype=torch.float32, device=x0.device)[ts]
        e = torch.randn_like(x0)
        xt = ab_t.sqrt().view(-1, 1, 1, 1) * x0 + (1 - ab_t).sqrt().view(-1, 1, 1, 1) * e
        pred = model(xt, ts.float())
        loss = F.mse_loss(pred, e)
        return loss, {"diffusion": float(loss)}

    def trainer(model, x0, rng, sched_ab_arr):
        nonlocal sched_ab
        sched_ab = sched_ab_arr
        if arch == "unet":
            return eps_loss(model, x0)
        if arch == "hidit":
            tB = 1 + int(rng() * Tn)
            B = x0.shape[0]
            ts = torch.full((B,), tB, dtype=torch.long, device=x0.device)
            ab_t = sched_ab[tB]
            e = torch.randn_like(x0)
            xt = math.sqrt(ab_t) * x0 + math.sqrt(1 - ab_t) * e
            pred = model(xt, ts.float(), Tn=Tn)
            loss = F.mse_loss(pred, e)
            return loss, {"diffusion": float(loss)}
        if arch == "gad":
            B = x0.shape[0]
            ts = torch.randint(1, Tn + 1, (B,), device=x0.device)
            ab_t = torch.tensor(sched_ab, dtype=torch.float32, device=x0.device)[ts]
            e = torch.randn_like(x0)
            xt = ab_t.sqrt().view(-1, 1, 1, 1) * x0 + (1 - ab_t).sqrt().view(-1, 1, 1, 1) * e
            pred = model(xt, ts.float())
            l_diff = F.mse_loss(pred, e)
            lam = model.lam
            if lam > 0 and B >= 2:
                H = B // 2
                sa = ab_t[:H].sqrt().view(-1, 1, 1, 1)
                sb = (1 - ab_t[:H]).sqrt().view(-1, 1, 1, 1)
                with torch.no_grad():
                    x0h = (xt[:H] - sb * pred[:H]) / sa
                logit_fake = model.feat_forward(x0h, ts[:H].float())
                logit_real = model.feat_forward(x0[:H], ts[:H].float())
                l_c = ((logit_fake.squeeze(-1) - 1) ** 2).mean()
                l_d = ((logit_real.squeeze(-1) - 1) ** 2).mean() + (
                    logit_fake.squeeze(-1) ** 2
                ).mean()
                return l_diff + lam * (l_c + l_d), {
                    "diffusion": float(l_diff),
                    "adversarial": float(l_c + l_d),
                }
            return l_diff, {"diffusion": float(l_diff)}
        if arch == "transdiff":
            B = x0.shape[0]
            ids, _ = tokenize_images(x0)
            L = model.ar.tok_L
            seq = torch.cat(
                [torch.full((B, 1), model.ar.vocab1 - 1, dtype=torch.long, device=x0.device), ids],
                dim=1,
            )
            ce, hidden = ar_ce_loss(model.ar, seq, L)
            t = torch.rand(B, device=x0.device)
            e = torch.randn_like(x0)
            xt = (1 - t.view(-1, 1, 1, 1)) * e + t.view(-1, 1, 1, 1) * x0
            v_target = x0 - e
            v_pred = model.dit(xt, t, hidden)
            vmse = F.mse_loss(v_pred, v_target)
            return vmse + AR_CE_WEIGHT * ce, {"diffusion": float(vmse), "ar": float(ce)}
        if arch == "latteflow":
            B = x0.shape[0]
            t = torch.rand(1, device=x0.device).expand(B)
            e = torch.randn_like(x0)
            xt = (1 - t.view(-1, 1, 1, 1)) * e + t.view(-1, 1, 1, 1) * x0
            v_target = x0 - e
            v_pred = model(xt, t)
            loss = F.mse_loss(v_pred, v_target)
            return loss, {"diffusion": float(loss)}
        if arch == "hart":
            B = x0.shape[0]
            ids, coarse = tokenize_images(x0)
            L = model.ar.tok_L
            seq = torch.cat(
                [torch.full((B, 1), model.ar.vocab1 - 1, dtype=torch.long, device=x0.device), ids],
                dim=1,
            )
            ce, hidden = ar_ce_loss(model.ar, seq, L)
            cond_vec = hidden[:, -1]
            res = x0 - coarse
            tB = 1 + int(rng() * Tn)
            ab_t = sched_ab[tB]
            e = torch.randn_like(res)
            rt = math.sqrt(ab_t) * res + math.sqrt(1 - ab_t) * e
            ts = torch.full((B,), float(tB), device=x0.device)
            pred = model(rt, ts, cond_vec)
            rmse = F.mse_loss(pred, e)
            return rmse + AR_CE_WEIGHT * ce, {"diffusion": float(rmse), "ar": float(ce)}
        raise SystemExit(f"no trainer for {arch}")

    return trainer


# ------------------------------------------------------------
# per-architecture sampling (mirrors the engine's samplers)
# ------------------------------------------------------------

@torch.no_grad()
def sample_images(model, arch, cfg, sched, opts, device):
    """Returns a numpy NCHW grid in [-1, 1]."""
    from diffusion import sample_batch as unet_sample

    batch = opts["batch"]
    steps = opts["steps"]
    seed = opts.get("seed", 1234)
    generator = torch.Generator().manual_seed(seed)

    if arch == "unet":
        x, _, _ = unet_sample(model, sched, cfg, opts, device)
        return x
    if arch == "gad":
        x, _, _ = unet_sample(model, sched, cfg, opts, device)
        return x
    if arch == "hidit":
        m = cfg["model"]
        C, size = int(m["channels"]), int(m["imgSize"])
        Tn = sched["T"]
        x = torch.randn(batch, C, size, size, device=device, generator=generator).to(device)
        for s in range(steps - 1, -1, -1):
            t_cur = max(1, round((s + 1) * Tn / steps))
            t_prev = max(0, round(s * Tn / steps)) if s > 0 else 0
            ab_cur = sched["ab"][t_cur]
            ab_prev = sched["ab"][t_prev] if t_prev > 0 else 1.0
            ts = torch.full((batch,), float(t_cur), device=device)
            pred = model(x, ts, Tn=Tn)
            sa, sb = math.sqrt(ab_cur), math.sqrt(1 - ab_cur)
            x0h = (x - sb * pred) / sa
            sa_p, sb_p = math.sqrt(ab_prev), math.sqrt(max(0.0, 1 - ab_prev))
            x = sa_p * x0h + sb_p * pred
        return x.cpu().numpy()
    if arch in ("transdiff", "latteflow"):
        return model.sample(batch, steps, device, generator=generator).cpu().numpy()
    if arch == "hart":
        return model.sample(batch, steps, device, generator=generator, sched=sched).cpu().numpy()
    raise SystemExit(f"no sampler for architecture {arch}")
`

const PY_MODEL = `"""DiffusionLab kit — the U-Net, ported to PyTorch.

Layer-for-layer port of the browser engine's hand-written U-Net, with
state_dict keys that match the bundled weights.npz exactly. GroupNorm
group counts, attention head layout (Q|K|V stacked along channels,
multi-head split), sinusoidal time embedding (interleaved sin/cos),
skip connections and the nearest-neighbor upsampling all mirror the
JS engine so loaded weights reproduce the same network.
"""

import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def gn_groups(channels):
    """Group count for every GroupNorm — mirrors the JS engine."""
    if channels % 8 == 0:
        return 8
    if channels % 4 == 0:
        return 4
    return 1


def effective_heads(cfg):
    """The engine falls back to 1 head when a width is not divisible."""
    m = cfg["model"]
    heads = int(m["attnHeads"])
    for mult in m["channelMult"]:
        if (int(m["baseCh"]) * int(mult)) % heads != 0:
            heads = 1
    return heads


class ResBlock(nn.Module):
    """GN -> SiLU -> Conv3x3 -> (+time proj) -> GN -> SiLU -> Drop -> Conv3x3 (+skip),
    with an optional self-attention block applied after the residual (the engine
    attaches AttnBlock to every res-block on attention-enabled levels)."""

    def __init__(self, in_ch, out_ch, hidden, dropout):
        super().__init__()
        self.gn1 = nn.GroupNorm(gn_groups(in_ch), in_ch, eps=1e-5)
        self.c1 = nn.Conv2d(in_ch, out_ch, 3, 1, 1)
        self.tproj = nn.Linear(hidden, out_ch)
        self.gn2 = nn.GroupNorm(gn_groups(out_ch), out_ch, eps=1e-5)
        self.c2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1)
        self.drop = nn.Dropout(float(dropout))
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else None
        self.attn = None  # attached by UNet when the level has attention

    def forward(self, x, temb):
        h = self.c1(F.silu(self.gn1(x)))
        h = h + self.tproj(temb)[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.gn2(h))))
        if self.skip is not None:
            x = self.skip(x)
        out = x + h
        if self.attn is not None:
            out = self.attn(out)
        return out


class AttnBlock(nn.Module):
    """GN -> 1x1 QKV -> multi-head softmax attention -> 1x1 proj (+residual)."""

    def __init__(self, ch, heads):
        super().__init__()
        if ch % heads != 0:
            heads = 1
        self.heads = heads
        self.gn = nn.GroupNorm(gn_groups(ch), ch, eps=1e-5)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        n = h * w
        hd = c // self.heads
        q, k, v = self.qkv(self.gn(x)).chunk(3, dim=1)
        q = q.reshape(b, self.heads, hd, n)
        k = k.reshape(b, self.heads, hd, n)
        v = v.reshape(b, self.heads, hd, n)
        att = torch.softmax(q.transpose(-2, -1) @ k * (1.0 / math.sqrt(hd)), dim=-1)
        o = (att @ v.transpose(-2, -1)).transpose(-2, -1).reshape(b, c, h, w)
        return x + self.proj(o)


class UNet(nn.Module):
    """Pixel-space epsilon-prediction U-Net (state_dict == weights.npz keys)."""

    def __init__(self, cfg):
        super().__init__()
        m = cfg["model"]
        self.cfg = cfg
        chs = [int(m["baseCh"]) * int(mult) for mult in m["channelMult"]]
        hidden = 4 * int(m["baseCh"])
        heads = effective_heads(cfg)
        levels = len(chs)

        self.temb = nn.ModuleList(
            [
                nn.Linear(int(m["timeEmbDim"]), hidden),
                nn.Linear(hidden, hidden),
            ]
        )
        self.conv_in = nn.Conv2d(int(m["channels"]), chs[0], 3, 1, 1)

        down, ds = [], []
        cur = chs[0]
        for i in range(levels):
            blocks = []
            for j in range(int(m["numResBlocks"])):
                blk = ResBlock(cur, chs[i], hidden, m["dropout"])
                blk.attn = AttnBlock(chs[i], heads) if m["attnLevels"][i] else None
                blocks.append(blk)
                cur = chs[i]
            down.append(nn.ModuleList(blocks))
            if i < levels - 1:
                ds.append(nn.Conv2d(chs[i], chs[i], 3, stride=2, padding=1))
        self.down = nn.ModuleList(down)
        self.ds = nn.ModuleList(ds)

        mid = {"0": ResBlock(cur, cur, hidden, m["dropout"])}
        if m["midAttn"]:
            mid["attn"] = AttnBlock(cur, heads)
        mid["1"] = ResBlock(cur, cur, hidden, m["dropout"])
        self.mid = nn.ModuleDict(mid)

        up_rev, us = [], {}
        cur = chs[levels - 1]
        for i in range(levels - 1, -1, -1):
            blocks = []
            for j in range(int(m["numResBlocks"])):
                blk = ResBlock(cur + chs[i], chs[i], hidden, m["dropout"])
                blk.attn = AttnBlock(chs[i], heads) if m["attnLevels"][i] else None
                blocks.append(blk)
                cur = chs[i]
            up_rev.append(nn.ModuleList(blocks))
            if i > 0:
                us[i - 1] = nn.Conv2d(chs[i], chs[i - 1], 3, 1, 1)
                cur = chs[i - 1]
        self.up = nn.ModuleList(list(reversed(up_rev)))  # index == level i
        self.us = nn.ModuleList([us[i] for i in sorted(us)])  # index == i-1

        self.out_gn = nn.GroupNorm(gn_groups(chs[0]), chs[0], eps=1e-5)
        self.conv_out = nn.Conv2d(chs[0], int(m["channels"]), 3, 1, 1)

    def time_embed(self, t):
        """Sinusoidal features (interleaved sin/cos) -> MLP, like the engine."""
        dim = int(self.cfg["model"]["timeEmbDim"])
        half = dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = t.reshape(-1, 1).float() * freqs.reshape(1, -1)
        feats = torch.stack([torch.sin(args), torch.cos(args)], dim=-1)
        feats = feats.reshape(t.shape[0], 2 * half)
        if 2 * half != dim:
            feats = F.pad(feats, (0, dim - 2 * half))
        h = self.temb[0](feats)
        h = F.silu(h)
        return self.temb[1](h)

    def forward(self, x, t):
        temb = self.time_embed(t)
        h = self.conv_in(x)
        skips = []
        for i, level in enumerate(self.down):
            for blk in level:
                h = blk(h, temb)
                skips.append(h)
            if i < len(self.ds):
                h = self.ds[i](h)
        h = self.mid["0"](h, temb)
        if "attn" in self.mid:
            h = self.mid["attn"](h)
        h = self.mid["1"](h, temb)
        for i in range(len(self.up) - 1, -1, -1):
            for blk in self.up[i]:
                h = torch.cat([h, skips.pop()], dim=1)
                h = blk(h, temb)
            if i > 0:
                h = self.us[i - 1](F.interpolate(h, scale_factor=2.0, mode="nearest"))
        return self.conv_out(F.silu(self.out_gn(h)))


def init_unet_weights(model):
    """Match the engine's initialization: He-normal convs/linears, zero-init
    for the attention proj and the output conv, GN gamma=1 / beta=0."""
    for name, mod in model.named_modules():
        last = name.split(".")[-1]
        if isinstance(mod, nn.Conv2d):
            fan_in = mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1]
            if last in ("proj", "conv_out"):
                nn.init.zeros_(mod.weight)
            else:
                nn.init.normal_(mod.weight, 0.0, math.sqrt(2.0 / fan_in))
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        elif isinstance(mod, nn.Linear):
            nn.init.normal_(mod.weight, 0.0, math.sqrt(2.0 / mod.in_features))
            nn.init.zeros_(mod.bias)
        elif isinstance(mod, nn.GroupNorm):
            nn.init.ones_(mod.weight)
            nn.init.zeros_(mod.bias)


def load_config(path="config.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
`

const PY_DATASET = `"""DiffusionLab kit — dataset assembly, mirroring the browser engine.

Sources (per config.json):
  * synthetic shape generator — identical algorithm to the engine; the
    kit also ships data/synthetic.npz with the EXACT tensors the
    browser trained on (used when present, generator as fallback)
  * data/real.npz — the bundled photo set (3-channel NCHW in [-1,1])
  * data/uploads.npz — your uploaded images (3-channel NCHW in [-1,1])
Grayscale models get the same 0.299/0.587/0.114 luminance conversion,
and the train/val split replays the engine's seeded Fisher-Yates.
"""

import math
import os

import numpy as np

from rng import Mulberry32

# 10-vertex unit 5-point star (same constants as the engine)
_STAR5 = [
    (math.cos(-math.pi / 2 + i * math.pi / 5) * (1.0 if i % 2 == 0 else 0.45),
     math.sin(-math.pi / 2 + i * math.pi / 5) * (1.0 if i % 2 == 0 else 0.45))
    for i in range(10)
]
_TRI = [(0.0, -1.1), (0.95, 0.75), (-0.95, 0.75)]


def _hsl_to_rgb(h, s, l):
    h = (h % 360.0 + 360.0) % 360.0
    c = (1.0 - abs(2.0 * l - 1.0)) * s
    x = c * (1.0 - abs((h / 60.0) % 2.0 - 1.0))
    m = l - c / 2.0
    if h < 60:
        r, g, b = c, x, 0.0
    elif h < 120:
        r, g, b = x, c, 0.0
    elif h < 180:
        r, g, b = 0.0, c, x
    elif h < 240:
        r, g, b = 0.0, x, c
    elif h < 300:
        r, g, b = x, 0.0, c
    else:
        r, g, b = c, 0.0, x
    return (r + m, g + m, b + m)


def _point_in_poly(px, py, poly):
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > py) != (yj > py) and px < (xj - xi) * (py - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def _shape_hit(sh, px, py):
    dx, dy = px - sh["u"], py - sh["v"]
    co, si = math.cos(-sh["rot"]), math.sin(-sh["rot"])
    lx = ((dx * co - dy * si) / sh["r"]) * 2.0
    ly = ((dx * si + dy * co) / sh["r"]) * 2.0
    t = sh["type"]
    if t == 0:
        return lx * lx + ly * ly <= 1.0
    if t == 1:
        d = math.sqrt(lx * lx + ly * ly)
        return abs(d - 1.0) <= 0.3
    if t == 2:
        return abs(lx) <= 1.0 and abs(ly) <= 1.0
    if t == 3:
        return abs(lx) <= 1.3 and abs(ly) <= 1.3 * sh["aspect"]
    if t == 4:
        return _point_in_poly(lx, ly, _TRI)
    if t == 5:
        return _point_in_poly(lx, ly, _STAR5)
    if t == 6:
        return (abs(lx) <= 0.35 and abs(ly) <= 1.0) or (abs(lx) <= 1.0 and abs(ly) <= 0.35)
    if t == 7:
        return lx * lx + ly * ly <= 1.0 and ly >= -0.05
    return abs(lx) + abs(ly) <= 1.0


def gen_synthetic(count, C, H, W, seed, max_shapes):
    """The engine's procedural shapes dataset (NCHW float32 in [-1,1])."""
    rng = Mulberry32(int(seed) & 0xFFFFFFFF or 1)
    out = np.zeros((count, C, H, W), dtype=np.float32)
    for n in range(count):
        style = int(rng() * 4)
        hue1 = rng() * 360.0
        hue2 = (hue1 + 40.0 + rng() * 160.0) % 360.0
        c1 = _hsl_to_rgb(hue1, 0.35 + rng() * 0.5, 0.35 + rng() * 0.35)
        c2 = _hsl_to_rgb(hue2, 0.35 + rng() * 0.55, 0.3 + rng() * 0.4)
        cx, cy = 0.3 + rng() * 0.4, 0.3 + rng() * 0.4
        n_shapes = 1 + int(rng() * max_shapes)
        shapes = []
        for _ in range(n_shapes):
            shapes.append({
                "type": int(rng() * 9),
                "u": 0.15 + rng() * 0.7,
                "v": 0.15 + rng() * 0.7,
                "r": 0.1 + rng() * 0.28,
                "rot": rng() * math.pi * 2.0,
                "col": _hsl_to_rgb(rng() * 360.0, 0.5 + rng() * 0.45, 0.35 + rng() * 0.4),
                "aspect": 0.5 + rng() * 0.9,
            })
        for y in range(H):
            for x in range(W):
                if style == 0:
                    r, g, b = c1
                elif style == 1:
                    t = x / W
                    r = c1[0] + (c2[0] - c1[0]) * t
                    g = c1[1] + (c2[1] - c1[1]) * t
                    b = c1[2] + (c2[2] - c1[2]) * t
                elif style == 2:
                    t = y / H
                    r = c1[0] + (c2[0] - c1[0]) * t
                    g = c1[1] + (c2[1] - c1[1]) * t
                    b = c1[2] + (c2[2] - c1[2]) * t
                else:
                    dx, dy = x / W - cx, y / H - cy
                    t = min(1.0, math.sqrt(dx * dx + dy * dy) / 0.7)
                    r = c1[0] + (c2[0] - c1[0]) * t
                    g = c1[1] + (c2[1] - c1[1]) * t
                    b = c1[2] + (c2[2] - c1[2]) * t
                cov = [0.0, 0.0, 0.0]
                for sy in (0, 1):
                    for sx in (0, 1):
                        px = (x + (sx + 0.5) / 2.0) / W
                        py = (y + (sy + 0.5) / 2.0) / H
                        for sh in shapes:
                            if _shape_hit(sh, px, py):
                                cov[0] += sh["col"][0]
                                cov[1] += sh["col"][1]
                                cov[2] += sh["col"][2]
                                break
                fr, fg, fb = cov[0] * 0.25, cov[1] * 0.25, cov[2] * 0.25
                br = r * (1.0 - fr) + fr
                bg = g * (1.0 - fg) + fg
                bb = b * (1.0 - fb) + fb
                if C == 3:
                    out[n, :, y, x] = (br, bg, bb)
                else:
                    out[n, 0, y, x] = 0.299 * br + 0.587 * bg + 0.114 * bb
    return out * 2.0 - 1.0


def to_model_channels(data3ch, C):
    """The engine's luminance conversion for grayscale models."""
    if C == 3:
        return data3ch
    r = data3ch[:, 0]
    g = data3ch[:, 1]
    b = data3ch[:, 2]
    gray = (0.299 * r + 0.587 * g + 0.114 * b).astype(np.float32)
    return gray.reshape(gray.shape[0], 1, gray.shape[1], gray.shape[2])


def _load_npz_images(path):
    with np.load(path) as z:
        return np.ascontiguousarray(z["images"], dtype=np.float32)


def assemble_dataset(cfg, data_dir="data"):
    """Returns (pool [N,C,H,W] float32 in [-1,1], train_idx, val_idx)."""
    m = cfg["model"]
    C, size = int(m["channels"]), int(m["imgSize"])
    parts = []
    if cfg.get("useSynthetic"):
        path = os.path.join(data_dir, "synthetic.npz")
        if os.path.exists(path):
            parts.append(_load_npz_images(path).reshape(-1, C, size, size))
        else:
            s = cfg["synthetic"]
            parts.append(
                gen_synthetic(int(s["count"]), C, size, size, int(s["seed"]), int(s["maxShapes"]))
            )
    if cfg.get("useReal") and os.path.exists(os.path.join(data_dir, "real.npz")):
        real = _load_npz_images(os.path.join(data_dir, "real.npz"))
        parts.append(to_model_channels(real.reshape(-1, 3, size, size), C))
    if cfg.get("useUploads") and os.path.exists(os.path.join(data_dir, "uploads.npz")):
        ups = _load_npz_images(os.path.join(data_dir, "uploads.npz"))
        parts.append(to_model_channels(ups.reshape(-1, 3, size, size), C))
    if not parts:
        raise SystemExit(
            "no dataset sources — enable one in the lab's Design tab and re-export, "
            "or place data/*.npz files next to this script"
        )
    pool = np.concatenate(parts, axis=0)
    n = pool.shape[0]
    idx = list(range(n))
    rng = Mulberry32(int(cfg["train"]["seed"]) ^ 0xBEEF)
    for i in range(n - 1, 0, -1):
        j = int(rng() * (i + 1))
        idx[i], idx[j] = idx[j], idx[i]
    val_count = round(n * float(cfg["train"]["holdout"]))
    if val_count >= 2:
        return pool, idx[val_count:], idx[:val_count]
    return pool, idx, []
`

const PY_LAB_IO = `"""DiffusionLab kit — weight I/O.

* weights.npz (name-addressed tensors) -> PyTorch state_dict
* torch checkpoints (.pt)
* DiffusionLab packed .bin (import a Python-trained model back into
  the browser lab: Design/Train tab -> the weights .bin)
"""

import json
import os
import struct

import numpy as np
import torch


def load_kit_weights(path):
    """Load weights.npz -> {"model", "ema", "ema_init", "meta"} dicts."""
    out = {"model": {}, "ema": {}, "ema_init": {}, "meta": {}}
    with np.load(path) as z:
        for k in z.files:
            if k.startswith("model."):
                out["model"][k[len("model."):]] = np.asarray(z[k], dtype=np.float32)
            elif k.startswith("ema_init."):
                out["ema_init"][k[len("ema_init."):]] = np.asarray(z[k], dtype=np.float32)
            elif k.startswith("ema."):
                out["ema"][k[len("ema."):]] = np.asarray(z[k], dtype=np.float32)
            elif k == "meta.trained_steps":
                out["meta"]["trained_steps"] = int(z[k][0])
            elif k == "meta.ema_step":
                out["meta"]["ema_step"] = int(z[k][0])
            elif k == "meta.ema_decay":
                out["meta"]["ema_decay"] = float(z[k][0])
            elif k == "meta.params":
                out["meta"]["params"] = int(z[k][0])
    return out


def apply_arrays(model, arrays):
    """Copy name-addressed float32 arrays into a model (validates keys)."""
    sd = model.state_dict()
    missing = [k for k in sd if k not in arrays]
    extra = [k for k in arrays if k not in sd]
    if missing or extra:
        raise RuntimeError(
            "weight keys do not match this architecture "
            f"(missing {len(missing)}, unexpected {len(extra)}); "
            "was the kit exported for a different design?"
        )
    with torch.no_grad():
        for k, t in sd.items():
            a = torch.from_numpy(np.ascontiguousarray(arrays[k], dtype=np.float32))
            t.copy_(a.reshape(t.shape))


def load_model_weights(model, checkpoint=None, weights_npz=None, want_ema=False):
    """Fill model weights from a .pt checkpoint or the kit's weights.npz.

    Returns (used_ema: bool, trained_steps: int, meta: dict).
    EMA usage mirrors the lab: bias-corrected EMA when available, else raw.
    """
    if checkpoint:
        blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = blob.get("config")
        steps = int(blob.get("trained_steps", 0))
        meta = {"trained_steps": steps, "ema_decay": blob.get("ema_decay", 0.0),
                "ema_step": blob.get("ema_step", steps)}
        if want_ema and blob.get("ema"):
            from diffusion import ema_corrected_arrays

            ema = {k: v.numpy() for k, v in blob["ema"].items()}
            init = {k: v.numpy() for k, v in blob["ema_init"].items()} if blob.get("ema_init") else None
            corrected = ema_corrected_arrays(
                ema, init, meta["ema_decay"], meta["ema_step"]
            )
            if corrected is not None:
                apply_arrays(model, corrected)
                return True, steps, meta
        apply_arrays(model, {k: v.numpy() for k, v in blob["model"].items()})
        return False, steps, meta

    if weights_npz:
        kit = load_kit_weights(weights_npz)
        steps = kit["meta"].get("trained_steps", 0)
        if want_ema and kit["ema"]:
            from diffusion import ema_corrected_arrays

            corrected = ema_corrected_arrays(
                kit["ema"], kit["ema_init"], kit["meta"].get("ema_decay", 0.0),
                kit["meta"].get("ema_step", steps),
            )
            if corrected is not None:
                apply_arrays(model, corrected)
                return True, steps, kit["meta"]
        apply_arrays(model, kit["model"])
        return False, steps, kit["meta"]

    raise SystemExit("provide --checkpoint or --weights (or train first)")


def save_checkpoint(path, model, trained_steps, cfg, ema=None):
    blob = {
        "model": model.state_dict(),
        "trained_steps": trained_steps,
        "config": cfg,
    }
    if ema is not None:
        blob["ema"] = {k: v.clone() for k, v in ema["shadow"].items()}
        blob["ema_init"] = {k: v.clone() for k, v in ema["init"].items()}
        blob["ema_decay"] = ema["decay"]
        blob["ema_step"] = ema["step"]
    torch.save(blob, path)


def save_lab_bin(path, config, arrays, layout, trained_steps):
    """Write the browser lab's packed weight format.

    Format: [u32 LE headerLen][JSON header][pad to 4][float32 payload],
    payload tensors in the exact registration order recorded in
    layout.json. Import via the lab UI to continue training the same
    model in the browser.
    """
    total = sum(int(s["numel"]) for s in layout)
    header = json.dumps({
        "params": total,
        "tensors": len(layout),
        "trainedSteps": int(trained_steps),
        "config": config,
    }, separators=(",", ":")).encode("utf-8")
    pad = (4 - len(header) % 4) % 4
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(header)))
        f.write(header)
        f.write(b"\\x00" * pad)
        for spec in layout:
            a = np.ascontiguousarray(arrays[spec["py"]], dtype="<f4")
            if a.size != int(spec["numel"]):
                raise RuntimeError(f"layout mismatch for {spec['py']}")
            f.write(a.tobytes())


def load_layout(path="layout.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def arrays_from_state_dict(state_dict):
    return {k: v.detach().cpu().numpy() for k, v in state_dict.items()}
`

const PY_TRAIN = `"""DiffusionLab kit — train the model with PyTorch.

Mirrors the browser engine's training loop: same data pipeline, same
forward diffusion, same loss, optimizer semantics, LR schedules,
global grad-norm clipping and (bias-corrected) EMA.

Usage:
  python train.py                          # config.json, bundled data
  python train.py --steps 2000 --device cuda
  python train.py --init weights.npz       # continue from bundled weights
  python train.py --out runs/my-run
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from dataset import assemble_dataset
from diffusion import build_schedule, forward_diffuse
from hybrids import build_model, make_trainer, eval_val_loss
from lab_io import (
    arrays_from_state_dict,
    load_layout,
    save_checkpoint,
    save_lab_bin,
)
from model import init_unet_weights, load_config
from rng import Mulberry32


def lr_at(step, cfg):
    tr = cfg["train"]
    lr = float(tr["learningRate"])
    sched = tr["lrScheduler"]
    warm = int(tr["warmupSteps"])
    total = int(tr["steps"])
    if sched == "constant":
        return lr
    if warm > 0 and step <= warm:
        return lr * step / warm
    t = (step - warm) / max(1, total - warm)
    t = min(1.0, max(0.0, t))
    if sched == "warmup-cosine":
        return lr * 0.5 * (1.0 + math.cos(math.pi * t))
    return lr * (1.0 - t)


def make_optimizer(cfg, params):
    tr = cfg["train"]
    kind = tr["optimizer"]
    lr = float(tr["learningRate"])
    wd = float(tr["weightDecay"])
    if kind == "sgd":
        # the engine's SGD has momentum 0.9 and no weight decay
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    if kind == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd)


def draw_batch(pool, train_idx, batch, rng, flip_h, flip_v):
    """The engine's drawBatch: random image, then optional flip coins
    (coins are only drawn when the augmentation is enabled — same order)."""
    imgs = []
    for _ in range(batch):
        img = pool[train_idx[int(rng() * len(train_idx))]]
        fh = flip_h and rng() < 0.5
        fv = flip_v and rng() < 0.5
        if fh:
            img = img[:, :, ::-1]
        if fv:
            img = img[:, ::-1, :]
        imgs.append(np.ascontiguousarray(img))
    return np.stack(imgs)


# eval_val comes from hybrids — it knows every architecture's objective


class EmaTracker:
    """Parameter EMA — raw shadow kept, bias correction applied at use time
    (identical to the engine)."""

    def __init__(self, model):
        names = [k for k, _ in model.named_parameters()]
        vals = [v.detach().clone() for _, v in model.named_parameters()]
        self.shadow = dict(zip(names, vals))
        self.init = {k: v.clone() for k, v in self.shadow.items()}
        self.decay = 0.0
        self.step = 0

    def update(self, model, decay):
        self.decay = float(decay)
        self.step += 1
        d = self.decay
        with torch.no_grad():
            for k, p in model.named_parameters():
                self.shadow[k].mul_(d).add_(p.detach(), alpha=1.0 - d)

    def corrected(self):
        bias = self.decay ** self.step
        denom = 1.0 - bias
        if denom < 0.05:
            return None
        return {k: ((s - self.init[k] * bias) / denom) for k, s in self.shadow.items()}


def main():
    ap = argparse.ArgumentParser(description="Train a DiffusionLab model")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="out")
    ap.add_argument("--steps", type=int, default=None, help="override train.steps")
    ap.add_argument("--batch", type=int, default=None, help="override train.batchSize")
    ap.add_argument("--lr", type=float, default=None, help="override train.learningRate")
    ap.add_argument("--device", default=None, help="cpu | cuda | mps (default: auto)")
    ap.add_argument("--init", default=None, help="weights.npz / checkpoint .pt to start from")
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--log-every", type=int, default=25)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.steps is not None:
        cfg["train"]["steps"] = args.steps
    if args.batch is not None:
        cfg["train"]["batchSize"] = args.batch
    if args.lr is not None:
        cfg["train"]["learningRate"] = args.lr

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
            else "cpu"
        )
    torch.manual_seed(int(cfg["train"]["seed"]))

    pool, train_idx, val_idx = assemble_dataset(cfg, args.data_dir)
    print(
        f"dataset: {pool.shape[0]} images "
        f"({len(train_idx)} train / {len(val_idx)} val) · {pool.shape[1]}ch {pool.shape[2]}x{pool.shape[3]}"
    )

    model, arch = build_model(cfg)
    model = model.to(device)
    if arch in ("unet", "gad"):
        init_unet_weights(model)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {arch} · {n_params} parameters on {device}")
    trainer = make_trainer(cfg, device)

    init_ema = False
    if args.init:
        from lab_io import load_model_weights

        _, steps0, _ = load_model_weights(
            model,
            checkpoint=args.init if args.init.endswith(".pt") else None,
            weights_npz=args.init if args.init.endswith(".npz") else None,
            want_ema=False,
        )
        print(f"initialized from {args.init} (trained {steps0} steps)")

    opt = make_optimizer(cfg, model.parameters())
    sched = build_schedule(cfg["diffusion"])
    total_steps = int(cfg["train"]["steps"])
    ema_decay = 0.0 if args.no_ema else float(cfg["train"].get("emaDecay", 0.0))
    ema = EmaTracker(model) if ema_decay > 0 else None
    clip = float(cfg["train"].get("gradClip", 0.0))
    flip_h = bool(cfg["train"].get("augmentHFlip"))
    flip_v = bool(cfg["train"].get("augmentVFlip"))
    batch = int(cfg["train"]["batchSize"])
    rng = Mulberry32(int(cfg["train"]["seed"]) ^ 0x7123)

    os.makedirs(args.out, exist_ok=True)
    history = []
    loss_ema = 1.0
    t0 = time.time()
    model.train()

    for step in range(1, total_steps + 1):
        step_t0 = time.time()
        x0 = draw_batch(pool, train_idx, batch, rng, flip_h, flip_v)
        loss, parts = trainer(
            model, torch.from_numpy(x0).to(device), rng, sched["ab"]
        )

        opt.zero_grad()
        loss.backward()
        if clip > 0:
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            )
        else:
            grad_norm = float(
                torch.sqrt(
                    sum((p.grad ** 2).sum() for p in model.parameters() if p.grad is not None)
                )
            )
        for group in opt.param_groups:
            group["lr"] = lr_at(step, cfg)
        opt.step()
        if ema is not None:
            ema.update(model, ema_decay)

        lv = float(loss.detach())
        loss_ema = lv if step <= 20 else loss_ema * 0.95 + lv * 0.05
        val = None
        val_every = int(cfg["train"].get("valEvery", 0))
        if val_every > 0 and step % val_every == 0:
            val = eval_val_loss(model, arch, pool, val_idx, cfg, sched, device, run_id=0)
        if not math.isfinite(lv):
            raise SystemExit(
                "loss = NaN — diverged. Lower the learning rate "
                "(--lr) or the batch is too small."
            )
        row = {
            "step": step,
            "loss": lv,
            "ema_loss": loss_ema,
            "lr": lr_at(step, cfg),
            "grad_norm": grad_norm,
            "ms": (time.time() - step_t0) * 1000.0,
            "val_loss": val,
        }
        history.append(row)
        if step % args.log_every == 0 or step == total_steps:
            vtxt = f" · val {val:.4f}" if val is not None else ""
            print(
                f"step {step:>6}/{total_steps} · loss {lv:.4f} · ema {loss_ema:.4f}"
                f" · lr {row['lr']:.2e} · |g| {grad_norm:.2f}{vtxt}"
            )
        ckpt_every = max(50, total_steps // 10)
        if step % ckpt_every == 0 and ema is not None:
            save_checkpoint(os.path.join(args.out, "checkpoint.pt"), model, step, cfg, {
                "shadow": ema.shadow,
                "init": ema.init,
                "decay": ema.decay,
                "step": ema.step,
            })

    seconds = time.time() - t0
    val = eval_val_loss(model, arch, pool, val_idx, cfg, sched, device, run_id=0)

    arrays = arrays_from_state_dict(model.state_dict())
    if ema is not None:
        corrected = ema.corrected()
        if corrected is not None:
            arrays = {k: v.detach().cpu().numpy() for k, v in corrected.items()}
    ema_payload = (
        {"shadow": ema.shadow, "init": ema.init, "decay": ema.decay, "step": ema.step}
        if ema is not None
        else None
    )
    save_checkpoint(os.path.join(args.out, "checkpoint.pt"), model, total_steps, cfg, ema_payload)

    layout_path = os.path.join(os.path.dirname(os.path.abspath(args.config)), "layout.json")
    if os.path.exists(layout_path):
        save_lab_bin(
            os.path.join(args.out, "lab-weights.bin"),
            cfg,
            arrays,
            load_layout(layout_path),
            total_steps,
        )
        print(f"lab-weights.bin written — import it in the browser lab to continue there")

    with open(os.path.join(args.out, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f)

    print(
        f"done · {total_steps} steps in {seconds:.1f}s "
        f"({seconds * 1000.0 / total_steps:.0f} ms/step) · final loss {loss_ema:.4f}"
        + (f" · val {val:.4f}" if val is not None else "")
    )
    print(f"checkpoint: {os.path.join(args.out, 'checkpoint.pt')}")
    print(f"next: python sample.py --checkpoint {os.path.join(args.out, 'checkpoint.pt')}")


if __name__ == "__main__":
    main()
`

const PY_SAMPLE = `"""DiffusionLab kit — generate images (inference).

Exact port of the browser sampler: DDPM or DDIM (eta 0 = deterministic),
optional EMA (bias-corrected like the lab), seeded and reproducible.

Usage:
  python sample.py                                    # bundled weights
  python sample.py --checkpoint out/checkpoint.pt --batch 16
  python sample.py --sampler ddpm --steps 50 --seed 7
  python sample.py --trajectory                       # denoising strip
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from diffusion import sample_batch
from hybrids import build_model, sample_images
from lab_io import load_model_weights
from model import load_config


def to_uint8(imgs):
    """[-1,1] float NCHW -> uint8 HWC."""
    x = np.clip((imgs.transpose(0, 2, 3, 1) + 1.0) * 127.5, 0, 255)
    return x.astype(np.uint8)


def save_grid(path, imgs, cols=None):
    from PIL import Image

    n, h, w = imgs.shape[0], imgs.shape[2], imgs.shape[3]
    gray = imgs.shape[1] == 1
    cols = cols or int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    if gray:
        canvas = np.zeros((rows * h, cols * w), dtype=np.uint8)
    else:
        canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    px = to_uint8(imgs)
    for i in range(n):
        r, c = divmod(i, cols)
        tile = px[i, :, :, 0] if gray else px[i]
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = tile
    Image.fromarray(canvas).save(path)


def save_strip(path, imgs):
    from PIL import Image

    n = imgs.shape[0]
    h, w = imgs.shape[2], imgs.shape[3]
    gray = imgs.shape[1] == 1
    px = to_uint8(imgs)
    if gray:
        canvas = np.zeros((h, n * w), dtype=np.uint8)
    else:
        canvas = np.zeros((h, n * w, 3), dtype=np.uint8)
    for i in range(n):
        tile = px[i, :, :, 0] if gray else px[i]
        canvas[:, i * w:(i + 1) * w] = tile
    Image.fromarray(canvas).save(path)


def main():
    ap = argparse.ArgumentParser(description="Sample from a DiffusionLab model")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--checkpoint", default=None, help="train.py output (.pt)")
    ap.add_argument("--weights", default="weights.npz", help="bundled kit weights")
    ap.add_argument("--out", default="samples")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--sampler", choices=["ddim", "ddpm"], default="ddim")
    ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--ema", dest="ema", action="store_true", default=True)
    ap.add_argument("--no-ema", dest="ema", action="store_false")
    ap.add_argument("--trajectory", action="store_true", help="save denoising strip")
    ap.add_argument("--traj-points", type=int, default=6)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        else "cpu"
    )
    model, arch = build_model(cfg)
    model = model.to(device)

    ckpt = args.checkpoint
    if ckpt is None and not os.path.exists(args.weights):
        raise SystemExit(f"no weights found at {args.weights} — train first (python train.py)")
    used_ema, steps, meta = load_model_weights(
        model,
        checkpoint=ckpt,
        weights_npz=None if ckpt else args.weights,
        want_ema=args.ema,
    )
    print(
        f"model ready · {sum(p.numel() for p in model.parameters())} params · "
        f"trained {steps} steps · {'EMA' if used_ema else 'raw'} weights · {device}"
    )

    from diffusion import build_schedule

    sched = build_schedule(cfg["diffusion"])
    t0 = time.time()
    x = sample_images(
        model, arch, cfg, sched,
        {
            "batch": args.batch,
            "steps": args.steps,
            "sampler": args.sampler,
            "eta": args.eta,
            "seed": args.seed,
            "wantTraj": args.trajectory,
            "trajPoints": args.traj_points,
        },
        device,
    )
    traj = []
    seconds = time.time() - t0

    os.makedirs(args.out, exist_ok=True)
    grid_path = os.path.join(args.out, "grid.png")
    save_grid(grid_path, x)
    np.savez_compressed(
        os.path.join(args.out, "samples.npz"),
        images=x,
        **{f"traj_{i}": t for i, t in enumerate(traj)},
    )
    meta_out = {
        "batch": args.batch,
        "steps": args.steps,
        "sampler": args.sampler,
        "eta": args.eta,
        "seed": args.seed,
        "ema": used_ema,
        "trained_steps": steps,
        "seconds": seconds,
        "ms_per_image": seconds * 1000.0 / max(1, args.batch),
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)
    if traj:
        save_strip(os.path.join(args.out, "trajectory.png"), np.concatenate(traj, axis=0))

    print(
        f"saved {args.batch} images -> {grid_path} "
        f"({seconds * 1000.0 / max(1, args.batch):.0f} ms/image)"
    )
    if traj:
        print(f"trajectory strip -> {os.path.join(args.out, 'trajectory.png')}")


if __name__ == "__main__":
    main()
`

const PY_EVALUATE = `"""DiffusionLab kit — evaluate a trained model.

Same metrics as the lab's Evaluate tab:
  * validation epsilon-loss (fixed-seed, held-out split)
  * pooled-pixel Frechet distance (generated vs dataset statistics)
  * diversity (mean pairwise pixel L2)
  * nearest dataset neighbour for every generated image

Usage:
  python evaluate.py                          # bundled weights
  python evaluate.py --checkpoint out/checkpoint.pt --n 32
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from dataset import assemble_dataset
from diffusion import build_schedule, sample_batch, forward_diffuse
from hybrids import build_model, sample_images, eval_val_loss
from lab_io import load_model_weights
from model import load_config
from rng import Mulberry32, js_round
`

const PY_EVALUATE_REST = `

def pooled_features(imgs, F_):
    """Spatially pooled pixel features (the engine's pooledFeatures)."""
    n, c, H, W = imgs.shape
    bs = H / F_
    out = np.zeros((n, c * F_ * F_), dtype=np.float64)
    for ci in range(c):
        for fy in range(F_):
            y0 = int(js_round(fy * bs))
            y1 = int(js_round((fy + 1) * bs))
            for fx in range(F_):
                x0 = int(js_round(fx * bs))
                x1 = int(js_round((fx + 1) * bs))
                out[:, ci * F_ * F_ + fy * F_ + fx] = imgs[:, ci, y0:y1, x0:x1].mean(axis=(1, 2))
    return out


def gauss_stats(feat):
    n = feat.shape[0]
    mu = feat.mean(axis=0)
    cov = np.cov(feat, rowvar=False)[:, :] if n > 1 else np.zeros((feat.shape[1], feat.shape[1]))
    if n <= 1:
        cov = cov.reshape(feat.shape[1], feat.shape[1])
    return mu, cov


def frechet_distance(s1, s2):
    """Pooled-pixel Frechet distance (the engine's frechetDistance)."""
    mu1, cov1 = s1
    mu2, cov2 = s2
    d = mu1.shape[0]
    dm = float(((mu1 - mu2) ** 2).sum())
    tr1 = float(np.trace(cov1))
    tr2 = float(np.trace(cov2))
    L = np.linalg.cholesky(cov1 + 1e-5 * np.eye(d))
    M = np.linalg.solve(L, cov2)          # L^-1 cov2
    A = np.linalg.solve(L, M.T)           # L^-1 cov2 L^-T
    eig = np.linalg.eigvalsh(0.5 * (A + A.T))
    tr_sqrt = float(np.sqrt(np.maximum(0.0, eig)).sum())
    return dm + tr1 + tr2 - 2.0 * tr_sqrt


def diversity(imgs):
    """Mean pairwise pixel L2 over up to 24 images, normalized."""
    n = min(imgs.shape[0], 24)
    flat = imgs[:n].reshape(n, -1).astype(np.float64)
    total, cnt = 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            total += float(np.sqrt(((flat[i] - flat[j]) ** 2).sum()))
            cnt += 1
    if cnt == 0:
        return 0.0
    return total / cnt / np.sqrt(flat.shape[1])


@torch.no_grad()
def eval_val(model, pool, val_idx, sched, cfg, device):
    if not val_idx:
        return None
    C, size = int(cfg["model"]["channels"]), int(cfg["model"]["imgSize"])
    B = min(24, len(val_idx))
    rng = Mulberry32(0xC0FFEE + 1)
    x0 = np.stack([pool[val_idx[b % len(val_idx)]] for b in range(B)])
    xt, eps, ts = forward_diffuse(x0, sched, rng)
    model.eval()
    pred = model(torch.from_numpy(xt).to(device), torch.from_numpy(ts).to(device))
    return float(((pred.cpu().numpy() - eps) ** 2).mean())


def save_pair_grid(path, gen, nn):
    from sample import save_grid

    both = np.concatenate([gen, nn], axis=0)
    save_grid(path, both)


def main():
    ap = argparse.ArgumentParser(description="Evaluate a DiffusionLab model")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--weights", default="weights.npz")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="eval")
    ap.add_argument("--n", type=int, default=32, help="images to generate")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--sampler", choices=["ddim", "ddpm"], default="ddim")
    ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--ema", dest="ema", action="store_true", default=True)
    ap.add_argument("--no-ema", dest="ema", action="store_false")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        else "cpu"
    )
    model, arch = build_model(cfg)
    model = model.to(device)
    ckpt = args.checkpoint
    used_ema, trained_steps, _ = load_model_weights(
        model,
        checkpoint=ckpt,
        weights_npz=None if ckpt else args.weights,
        want_ema=args.ema,
    )
    print(f"model ready · trained {trained_steps} steps · {'EMA' if used_ema else 'raw'} weights")

    pool, train_idx, val_idx = assemble_dataset(cfg, args.data_dir)
    sched = build_schedule(cfg["diffusion"])
    F_ = min(int(cfg["model"]["imgSize"]), 8)

    os.makedirs(args.out, exist_ok=True)

    val = eval_val_loss(model, arch, pool, val_idx, cfg, sched, device)
    print(f"val loss ({arch}): {val if val is not None else 'n/a (no val split)'}")

    t0 = time.time()
    gen = sample_images(
        model, arch, cfg, sched,
        {"batch": args.n, "steps": args.steps, "sampler": args.sampler,
         "eta": args.eta, "seed": args.seed, "wantTraj": False},
        device,
    )
    gen_seconds = time.time() - t0

    ds_stats = gauss_stats(pooled_features(pool, F_))
    gen_stats = gauss_stats(pooled_features(gen, F_))
    fd = frechet_distance(ds_stats, gen_stats)
    div = diversity(gen)

    # nearest dataset neighbour per generated image (the engine's metric)
    flat_gen = gen.reshape(args.n, -1).astype(np.float32)
    flat_pool = pool.reshape(pool.shape[0], -1).astype(np.float32)
    nn_idx = []
    for i in range(args.n):
        d = ((flat_pool - flat_gen[i]) ** 2).sum(axis=1)
        nn_idx.append(int(np.argmin(d)))
    nn_imgs = pool[nn_idx]

    metrics = {
        "val_loss": val,
        "pixel_frechet": float(max(0.0, fd)) if np.isfinite(fd) else None,
        "diversity": float(div),
        "dataset_count": int(pool.shape[0]),
        "generated": int(args.n),
        "ms_per_image": gen_seconds * 1000.0 / max(1, args.n),
        "ema": used_ema,
        "trained_steps": trained_steps,
        "sampler": args.sampler,
        "steps": args.steps,
        "seed": args.seed,
    }
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    from sample import save_grid

    save_grid(os.path.join(args.out, "grid.png"), gen)
    save_pair_grid(os.path.join(args.out, "nearest.png"), gen, nn_imgs)

    print(f"pixel Frechet: {metrics['pixel_frechet']}")
    print(f"diversity: {metrics['diversity']:.3f} · {gen_seconds * 1000.0 / max(1, args.n):.0f} ms/image")
    print(f"saved -> {args.out}/grid.png, {args.out}/nearest.png, {args.out}/metrics.json")


if __name__ == "__main__":
    main()
`

const PY_REQUIREMENTS = `torch>=2.0
numpy>=1.24
pillow>=9.0
`

/* ------------------------------------------------------------
 * kit assembly
 * ------------------------------------------------------------ */

function enc(text: string): Uint8Array {
  return new TextEncoder().encode(text)
}

export function suggestPyKitFilename(experimentName: string): string {
  const slug = (experimentName || "model")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9-_]+/g, "-")
    .replace(/^-+|-+$/g, "")
  return `diffusionlab-${slug || "model"}-pytorch.zip`
}

export function downloadBinaryFile(filename: string, data: Uint8Array, mime: string): void {
  const copy = new Uint8Array(data.length)
  copy.set(data)
  const blob = new Blob([copy.buffer], { type: `${mime}` })
  const url = URL.createObjectURL(blob)
  const a = document.createElement("a")
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 60_000)
}

/** Build every file of the kit; keys are zip paths, values are bytes. */
export function buildPytorchKitFiles(input: PyKitInput): Record<string, Uint8Array> {
  const { config, weights, synthetic, real, uploads } = input
  const specs = buildTensorLayout(config)
  const arch = computeArchStats(config)
  const files: Record<string, Uint8Array> = {}

  files["config.json"] = enc(JSON.stringify(config, null, 2))
  files["layout.json"] = enc(
    JSON.stringify(
      specs.map((s) => ({ js: s.js, py: s.py, numel: s.numel, shape: s.pyShape, kind: s.kind })),
      null,
      2,
    ),
  )

  const datasetBits: string[] = []
  if (config.useSynthetic) datasetBits.push(`synthetic shapes (${config.synthetic.count})`)
  if (real) datasetBits.push(`bundled photos (${real.count})`)
  if (uploads) datasetBits.push(`uploads (${uploads.count})`)

  files["meta.json"] = enc(
    JSON.stringify(
      {
        kit: "diffusionlab-pytorch",
        exportedAt: new Date().toISOString(),
        experimentName: config.experimentName,
        params: weights ? weights.params : arch.unetParams,
        layoutTensors: specs.length,
        hasWeights: !!weights,
        trainedSteps: weights?.trainedSteps ?? 0,
        ema: weights && weights.emaTensors ? { decay: weights.emaDecay, step: weights.emaStep } : null,
        dataset: {
          sources: datasetBits,
          syntheticShipped: !!synthetic,
          realShipped: !!real,
          uploadsShipped: !!uploads,
        },
        note:
          (weights
            ? `Ships with trained weights (${weights.trainedSteps} steps) — sample immediately, or keep training with train.py.`
            : "No trained weights bundled — run python train.py first.") +
          (datasetBits.length ? ` Trains on: ${datasetBits.join(", ")}.` : ""),
      },
      null,
      2,
    ),
  )

  files["rng.py"] = enc(PY_RNG)
  files["diffusion.py"] = enc(PY_DIFFUSION)
  files["model.py"] = enc(PY_MODEL)
  files["hybrids.py"] = enc(PY_HYBRIDS)
  files["dataset.py"] = enc(PY_DATASET)
  files["lab_io.py"] = enc(PY_LAB_IO)
  files["train.py"] = enc(PY_TRAIN)
  files["sample.py"] = enc(PY_SAMPLE)
  files["evaluate.py"] = enc(PY_EVALUATE + PY_EVALUATE_REST)
  files["requirements.txt"] = enc(PY_REQUIREMENTS)

  if (weights) files["weights.npz"] = weightsNpz(weights, specs)
  if (synthetic) {
    files["data/synthetic.npz"] = datasetNpz(
      synthetic.images,
      synthetic.count,
      config.model.channels,
      config.model.imgSize,
    )
  }
  if (real) files["data/real.npz"] = datasetNpz(real.images, real.count, 3, config.model.imgSize)
  if (uploads) {
    files["data/uploads.npz"] = datasetNpz(uploads.images, uploads.count, 3, config.model.imgSize)
  }

  files["README.md"] = enc(buildReadme(config, weights, real, uploads, synthetic, arch))
  return files
}

function buildReadme(
  config: LabConfig,
  weights: PyKitWeights | null,
  real: PyKitDataset | null,
  uploads: PyKitDataset | null,
  synthetic: PyKitDataset | null,
  arch: ReturnType<typeof computeArchStats>,
): string {
  const m = config.model
  const lines: string[] = []
  lines.push(`# ${config.experimentName} — DiffusionLab PyTorch kit`)
  lines.push("")
  const ARCH_NAMES: Record<string, string> = {
    unet: "U-Net (pixel-space DDPM)",
    transdiff: "TransDiff (AR semantic encoder + flow-matching DiT decoder)",
    hart: "HART (AR discrete tokens + residual diffusion MLP)",
    hidit: "Hi-DiT (dual-stream shared DiT with time-gated pixel branch)",
    latteflow: "LaTtE-Flow (flow matching with timestep expert groups)",
    gad: "GAD (single U-Net as generator + discriminator)",
  }
  lines.push(`**Architecture:** ${ARCH_NAMES[config.model.architecture || "unet"]}`)
  lines.push("")
  lines.push(
    `A real toy diffusion model (${m.imgSize}×${m.imgSize} ${m.channels === 3 ? "RGB" : "grayscale"}, ` +
      `${fmtParams(weights ? weights.params : arch.unetParams)} parameters, T=${config.diffusion.timesteps}) ` +
      `exported from [DiffusionLab](https://github.com/). This kit trains, samples and evaluates ` +
      `**the same architecture** with PyTorch that the browser lab trained with hand-written Float32 kernels.`,
  )
  lines.push("")
  lines.push("## Quickstart")
  lines.push("")
  lines.push("```bash")
  lines.push("python -m venv .venv && source .venv/bin/activate   # optional")
  lines.push("pip install -r requirements.txt")
  lines.push("")
  if (weights) {
    lines.push("# the kit ships trained weights — generate images right away:")
    lines.push("python sample.py --batch 8 --steps 30")
    lines.push("")
    lines.push("# keep training from those weights:")
    lines.push("python train.py --init weights.npz --steps 500 --out out")
  } else {
    lines.push("# no weights bundled — train from scratch:")
    lines.push("python train.py --out out")
    lines.push("")
    lines.push("# then generate:")
    lines.push("python sample.py --checkpoint out/checkpoint.pt --batch 8")
  }
  lines.push("")
  lines.push("# metrics: val loss, pooled-pixel Frechet, diversity, nearest neighbours")
  if (weights) {
    lines.push("python evaluate.py")
  } else {
    lines.push("python evaluate.py --checkpoint out/checkpoint.pt")
  }
  lines.push("```")
  lines.push("")
  lines.push("## Files")
  lines.push("")
  lines.push("| file | purpose |")
  lines.push("| --- | --- |")
  lines.push("| `config.json` | full model/diffusion/training configuration |")
  lines.push("| `layout.json` | tensor registry (browser order) used by `lab_io.save_lab_bin` |")
  lines.push("| `model.py` | the U-Net in PyTorch — state_dict keys match `weights.npz` |")
  lines.push("| `diffusion.py` | noise schedule (linear/quadratic/cosine) + DDPM/DDIM samplers |")
  lines.push("| `dataset.py` | synthetic shape generator + `data/*.npz` assembly + split |")
  lines.push("| `rng.py` | bit-exact port of the browser PRNG |")
  lines.push("| `lab_io.py` | weights I/O + `lab-weights.bin` writer |")
  lines.push("| `train.py` | training loop (AdamW/Adam/SGD, warmup-cosine, EMA, clip) |")
  lines.push("| `sample.py` | image generation CLI |")
  lines.push("| `evaluate.py` | evaluation metrics CLI |")
  if (weights) {
    lines.push(
      "| `weights.npz` | trained weights (model" +
        (weights.emaTensors ? " + EMA + EMA-init" : "") +
        `), ${weights.trainedSteps} steps |`,
    )
  }
  if (synthetic) lines.push("| `data/synthetic.npz` | the exact synthetic tensors the browser trained on |")
  if (real) lines.push("| `data/real.npz` | the bundled photo set at model resolution |")
  if (uploads) lines.push("| `data/uploads.npz` | your uploaded images at model resolution |")
  lines.push("")
  lines.push("## Training in Python, continuing in the browser")
  lines.push("")
  lines.push(
    "`train.py` writes `out/lab-weights.bin` in the browser lab's packed weight format. " +
      "Open DiffusionLab with the same design, use the weights-import control, and pick that file — " +
      "the lab rebuilds the exact architecture, loads the tensors and you can keep training/sampling there.",
  )
  lines.push("")
  lines.push("## Fidelity notes")
  lines.push("")
  lines.push(
    "* `weights.npz` tensors are split in the browser engine's exact parameter-registration order " +
      "and addressed by the same names the generated `model.py` uses, so loading is 1:1.",
  )
  lines.push(
    "* The engine's EMA is bias-corrected at sampling time (`(ema - init·d^t)/(1 - d^t)`); " +
      "`sample.py`/`evaluate.py` reproduce that math when EMA tensors are present.",
  )
  lines.push(
    "* The synthetic generator and RNG are bit-exact ports. When `data/synthetic.npz` is present it is " +
      "preferred, so Python training sees the identical images the browser saw.",
  )
  lines.push(
    "* Training is stochastic across implementations (PyTorch conv order differs from the engine's " +
      "im2col GEMM), so losses match in distribution, not bitwise.",
  )
  lines.push("")
  lines.push("## Configuration summary")
  lines.push("")
  lines.push(`* levels: ${m.channelMult.map((mm) => m.baseCh * mm).join(" → ")} channels`)
  lines.push(`* ${m.numResBlocks} res-block(s)/level · attention on levels ${m.attnLevels.map((b, i) => (b ? i : null)).filter((v) => v !== null).join(", ") || "—"}${m.midAttn ? " + bottleneck" : ""}`)
  lines.push(`* schedule: ${config.diffusion.betaSchedule} β · ${config.diffusion.timesteps} timesteps`)
  lines.push(
    `* optimizer: ${config.train.optimizer} · lr ${config.train.learningRate} · ` +
      `${config.train.lrScheduler} · batch ${config.train.batchSize} · ${config.train.steps} steps`,
  )
  lines.push(
    `* dataset: ${[
      config.useSynthetic ? `${config.synthetic.count} synthetic` : null,
      real ? `${real.count} photos` : null,
      uploads ? `${uploads.count} uploads` : null,
    ]
      .filter(Boolean)
      .join(" + ") || "none shipped"}`,
  )
  lines.push("")
  return lines.join("\n")
}

/** Build the complete kit zip. */
export function buildPytorchKitZip(input: PyKitInput): Uint8Array {
  const files = buildPytorchKitFiles(input)
  const zippable: Record<string, Uint8Array | [Uint8Array, { level: number }]> = {}
  for (const [path, bytes] of Object.entries(files)) {
    // text files compress well; npy/npz payloads are stored uncompressed already
    const isBinary = path.endsWith(".npz") || path.endsWith(".bin")
    zippable[path] = isBinary ? bytes : [bytes, { level: 6 }]
  }
  return zipSync(zippable as Parameters<typeof zipSync>[0])
}
