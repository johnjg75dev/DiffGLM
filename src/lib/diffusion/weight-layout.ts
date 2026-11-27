// ============================================================
// DiffusionLab — weight tensor layout
// Mirrors the Web Worker's buildUNet() parameter registration
// order EXACTLY (same names, same counts, same sequence) so the
// packed export buffer can be split into named tensors, and so
// those tensors can be renamed into PyTorch state_dict keys for
// the generated model.py. Verified against the worker at build
// time by scripts/verify-kit.ts.
// ============================================================

import type { LabConfig } from "./types"
import { DEFAULT_HYBRID, type ArchitectureId } from "./types"

export type TensorKind = "conv3" | "conv1" | "linear" | "gn" | "ln" | "embed" | "pos"

export interface TensorSpec {
  /** name inside the worker's PARAMS registry (packed-buffer order) */
  js: string
  /** key in the PyTorch state_dict of the generated model.py */
  py: string
  kind: TensorKind
  /** output channels */
  outCh: number
  /** input channels (conv) / input dim (linear) */
  inCh: number
  /** conv kernel size (conv kinds) */
  k: number
  /** flattened element count (order in the packed payload) */
  numel: number
  /** PyTorch weight shape (excludes the bias tensor) */
  pyShape: number[]
}

interface Ctx {
  specs: TensorSpec[]
  hidden: number
}

function emitConv(
  ctx: Ctx,
  jsBase: string,
  pyBase: string,
  kind: "conv3" | "conv1",
  inCh: number,
  outCh: number,
): void {
  const k = kind === "conv3" ? 3 : 1
  ctx.specs.push({
    js: `${jsBase}.w`,
    py: `${pyBase}.weight`,
    kind,
    outCh,
    inCh,
    k,
    numel: outCh * inCh * k * k,
    pyShape: [outCh, inCh, k, k],
  })
  ctx.specs.push({
    js: `${jsBase}.b`,
    py: `${pyBase}.bias`,
    kind,
    outCh,
    inCh,
    k,
    numel: outCh,
    pyShape: [outCh],
  })
}

function emitLinear(ctx: Ctx, jsBase: string, pyBase: string, inCh: number, outCh: number): void {
  ctx.specs.push({
    js: `${jsBase}.w`,
    py: `${pyBase}.weight`,
    kind: "linear",
    outCh,
    inCh,
    k: 0,
    numel: outCh * inCh,
    pyShape: [outCh, inCh],
  })
  ctx.specs.push({
    js: `${jsBase}.b`,
    py: `${pyBase}.bias`,
    kind: "linear",
    outCh,
    inCh,
    k: 0,
    numel: outCh,
    pyShape: [outCh],
  })
}

function emitGn(ctx: Ctx, jsBase: string, pyBase: string, C: number): void {
  ctx.specs.push({
    js: `${jsBase}.gamma`,
    py: `${pyBase}.weight`,
    kind: "gn",
    outCh: C,
    inCh: C,
    k: 0,
    numel: C,
    pyShape: [C],
  })
  ctx.specs.push({
    js: `${jsBase}.beta`,
    py: `${pyBase}.bias`,
    kind: "gn",
    outCh: C,
    inCh: C,
    k: 0,
    numel: C,
    pyShape: [C],
  })
}

function emitResBlock(
  ctx: Ctx,
  jsBase: string,
  pyBase: string,
  inCh: number,
  outCh: number,
): void {
  // makeResBlock construction order: gn1, conv1, tproj, gn2, conv2, skipConv
  emitGn(ctx, `${jsBase}.gn1`, `${pyBase}.gn1`, inCh)
  emitConv(ctx, `${jsBase}.c1`, `${pyBase}.c1`, "conv3", inCh, outCh)
  emitLinear(ctx, `${jsBase}.tproj`, `${pyBase}.tproj`, ctx.hidden, outCh)
  emitGn(ctx, `${jsBase}.gn2`, `${pyBase}.gn2`, outCh)
  emitConv(ctx, `${jsBase}.c2`, `${pyBase}.c2`, "conv3", outCh, outCh)
  if (inCh !== outCh) emitConv(ctx, `${jsBase}.skip`, `${pyBase}.skip`, "conv1", inCh, outCh)
}

function emitAttn(ctx: Ctx, jsBase: string, pyBase: string, C: number): void {
  // AttentionBlock construction order: gn, qkv, proj
  emitGn(ctx, `${jsBase}.gn`, `${pyBase}.gn`, C)
  emitConv(ctx, `${jsBase}.qkv`, `${pyBase}.qkv`, "conv1", C, 3 * C)
  emitConv(ctx, `${jsBase}.proj`, `${pyBase}.proj`, "conv1", C, C)
}

function emitLn(ctx: Ctx, jsBase: string, pyBase: string, D: number): void {
  ctx.specs.push({ js: `${jsBase}.gamma`, py: `${pyBase}.weight`, kind: "ln", outCh: D, inCh: D, k: 0, numel: D, pyShape: [D] })
  ctx.specs.push({ js: `${jsBase}.beta`, py: `${pyBase}.bias`, kind: "ln", outCh: D, inCh: D, k: 0, numel: D, pyShape: [D] })
}

function emitEmbed(ctx: Ctx, jsBase: string, pyBase: string, V: number, D: number): void {
  ctx.specs.push({ js: `${jsBase}.w`, py: `${pyBase}.weight`, kind: "embed", outCh: V, inCh: D, k: 0, numel: V * D, pyShape: [V, D] })
}

function emitPos(ctx: Ctx, jsBase: string, pyBase: string, Lmax: number, D: number): void {
  ctx.specs.push({ js: `${jsBase}.w`, py: `${pyBase}.weight`, kind: "pos", outCh: Lmax, inCh: D, k: 0, numel: Lmax * D, pyShape: [Lmax, D] })
}

/* ARBlock construction order: ln1, attn(qkv, proj), ln2, mlp(fc1, fc2) */
function emitARBlock(ctx: Ctx, jsBase: string, pyBase: string, W: number): void {
  emitLn(ctx, `${jsBase}.ln1`, `${pyBase}.ln1`, W)
  emitLinear(ctx, `${jsBase}.attn.qkv`, `${pyBase}.attn.qkv`, W, 3 * W)
  emitLinear(ctx, `${jsBase}.attn.proj`, `${pyBase}.attn.proj`, W, W)
  emitLn(ctx, `${jsBase}.ln2`, `${pyBase}.ln2`, W)
  emitLinear(ctx, `${jsBase}.mlp.fc1`, `${pyBase}.mlp.fc1`, W, 4 * W)
  emitLinear(ctx, `${jsBase}.mlp.fc2`, `${pyBase}.mlp.fc2`, 4 * W, W)
}

/* DiTBlock construction order: ada, ln1, attn, ln2, mlp */
function emitDiTBlock(ctx: Ctx, jsBase: string, pyBase: string, W: number): void {
  emitLinear(ctx, `${jsBase}.ada`, `${pyBase}.ada`, W, 6 * W)
  emitLn(ctx, `${jsBase}.ln1`, `${pyBase}.ln1`, W)
  emitLinear(ctx, `${jsBase}.attn.qkv`, `${pyBase}.attn.qkv`, W, 3 * W)
  emitLinear(ctx, `${jsBase}.attn.proj`, `${pyBase}.attn.proj`, W, W)
  emitLn(ctx, `${jsBase}.ln2`, `${pyBase}.ln2`, W)
  emitLinear(ctx, `${jsBase}.mlp.fc1`, `${pyBase}.mlp.fc1`, W, 4 * W)
  emitLinear(ctx, `${jsBase}.mlp.fc2`, `${pyBase}.mlp.fc2`, 4 * W, W)
}

/* DiTXBlock construction order: ada, ln1, attn, ln2, ca(q, kv, proj), ln3, mlp */
function emitDiTXBlock(ctx: Ctx, jsBase: string, pyBase: string, W: number): void {
  emitLinear(ctx, `${jsBase}.ada`, `${pyBase}.ada`, W, 9 * W)
  emitLn(ctx, `${jsBase}.ln1`, `${pyBase}.ln1`, W)
  emitLinear(ctx, `${jsBase}.attn.qkv`, `${pyBase}.attn.qkv`, W, 3 * W)
  emitLinear(ctx, `${jsBase}.attn.proj`, `${pyBase}.attn.proj`, W, W)
  emitLn(ctx, `${jsBase}.ln2`, `${pyBase}.ln2`, W)
  emitLinear(ctx, `${jsBase}.ca.q`, `${pyBase}.ca.q`, W, W)
  emitLinear(ctx, `${jsBase}.ca.kv`, `${pyBase}.ca.kv`, W, 2 * W)
  emitLinear(ctx, `${jsBase}.ca.proj`, `${pyBase}.ca.proj`, W, W)
  emitLn(ctx, `${jsBase}.ln3`, `${pyBase}.ln3`, W)
  emitLinear(ctx, `${jsBase}.mlp.fc1`, `${pyBase}.mlp.fc1`, W, 4 * W)
  emitLinear(ctx, `${jsBase}.mlp.fc2`, `${pyBase}.mlp.fc2`, 4 * W, W)
}

/* AR stage (buildARStage): embed, pos, blocks, lnF, head */
function emitARStage(ctx: Ctx, m: { channels: number; imgSize: number; hybrid: { arDepth: number } }, W: number, g: number): { L: number; V1: number } {
  const C = m.channels
  const L = g * g
  const V1 = Math.pow(4, C) + 1
  const arDepth = Math.max(1, m.hybrid.arDepth)
  emitEmbed(ctx, "ar.embed", "ar.embed", V1, W)
  emitPos(ctx, "ar.pos", "ar.pos", L + 1, W)
  for (let i = 0; i < arDepth; i++) emitARBlock(ctx, `ar.blocks.${i}`, `ar.blocks.${i}`, W)
  emitLn(ctx, "ar.lnF", "ar.lnF", W)
  emitLinear(ctx, "ar.head", "ar.head", W, V1)
  return { L, V1 }
}

function hybridGridOf(size: number): number {
  return size <= 8 ? 2 : 4
}
function hybridPatchOf(size: number): number {
  return size <= 8 ? 2 : 4
}

export function effectiveAttnHeads(cfg: LabConfig): number {
  let heads = cfg.model.attnHeads
  for (const mult of cfg.model.channelMult) {
    if ((cfg.model.baseCh * mult) % heads !== 0) heads = 1
  }
  return heads
}

/** Full tensor layout for a config, in the worker's PARAMS registration order. */
export function buildTensorLayout(cfg: LabConfig): TensorSpec[] {
  const m = cfg.model
  const arch: ArchitectureId = (m.architecture || "unet") as ArchitectureId
  const hy = m.hybrid || DEFAULT_HYBRID
  const W = hy.width
  const size = m.imgSize

  if (arch !== "unet" && arch !== "gad") {
    const ctxH: Ctx = { specs: [], hidden: W }
    if (arch === "transdiff") {
      const g = hybridGridOf(size)
      const p = hybridPatchOf(size)
      const Ntok = (size / p) * (size / p)
      emitARStage(ctxH, m, W, g)
      emitLinear(ctxH, "dit.temb.1", "dit.temb.0", m.timeEmbDim, W)
      emitLinear(ctxH, "dit.temb.2", "dit.temb.1", W, W)
      emitLinear(ctxH, "dit.in", "dit.in", m.channels * p * p, W)
      emitPos(ctxH, "dit.pos", "dit.pos", Ntok, W)
      for (let i = 0; i < hy.depth; i++) emitDiTXBlock(ctxH, `dit.blocks.${i}`, `dit.blocks.${i}`, W)
      emitLn(ctxH, "dit.lnF", "dit.lnF", W)
      emitLinear(ctxH, "dit.out", "dit.out", W, m.channels * p * p)
      return ctxH.specs
    }
    if (arch === "hart") {
      const g = hybridGridOf(size)
      const perImg = m.channels * size * size
      const hid = 2 * W
      emitARStage(ctxH, m, W, g)
      emitLinear(ctxH, "rd.temb.1", "rd.temb.0", m.timeEmbDim, W)
      emitLinear(ctxH, "rd.temb.2", "rd.temb.1", W, W)
      emitLinear(ctxH, "rd.cond", "rd.cond", W, W)
      emitLinear(ctxH, "rd.fcIn", "rd.fc_in", perImg + 2 * W, hid)
      emitLinear(ctxH, "rd.fcMid", "rd.fc_mid", hid, hid)
      emitLinear(ctxH, "rd.out", "rd.out", hid, perImg)
      return ctxH.specs
    }
    if (arch === "hidit") {
      const pLat = size <= 8 ? 2 : size <= 16 ? 4 : 8
      const pPix = pLat / 2
      const Nlat = (size / pLat) * (size / pLat)
      const Npix = (size / pPix) * (size / pPix)
      emitLinear(ctxH, "dit.temb.1", "dit.temb.0", m.timeEmbDim, W)
      emitLinear(ctxH, "dit.temb.2", "dit.temb.1", W, W)
      emitLinear(ctxH, "lat.in", "lat_in", m.channels * pLat * pLat, W)
      emitPos(ctxH, "lat.pos", "lat_pos", Nlat, W)
      emitLinear(ctxH, "pix.in", "pix_in", m.channels * pPix * pPix, W)
      emitPos(ctxH, "pix.pos", "pix_pos", Npix, W)
      for (let i = 0; i < hy.depth; i++) emitDiTBlock(ctxH, `dit.blocks.${i}`, `dit.blocks.${i}`, W)
      emitLinear(ctxH, "lat.out", "lat_out", W, m.channels * pLat * pLat)
      emitLinear(ctxH, "pix.out", "pix_out", W, m.channels * pPix * pPix)
      return ctxH.specs
    }
    // latteflow
    const p = hybridPatchOf(size)
    const Ntok = (size / p) * (size / p)
    const K = Math.max(2, Math.min(4, hy.groups))
    const bpg = Math.max(1, Math.ceil(Math.max(1, hy.depth) / K))
    emitLinear(ctxH, "lf.temb.1", "lf.temb.0", m.timeEmbDim, W)
    emitLinear(ctxH, "lf.temb.2", "lf.temb.1", W, W)
    emitLinear(ctxH, "lf.in", "lf.in", m.channels * p * p, W)
    emitPos(ctxH, "lf.pos", "lf.pos", Ntok, W)
    for (let k = 0; k < K; k++)
      for (let j = 0; j < bpg; j++) {
        const nm = `lf.g${k}.b${j}`
        if (j === 0) emitDiTXBlock(ctxH, nm, nm, W)
        else emitDiTBlock(ctxH, nm, nm, W)
      }
    emitLn(ctxH, "lf.lnF", "lf.lnF", W)
    emitLinear(ctxH, "lf.out", "lf.out", W, m.channels * p * p)
    return ctxH.specs
  }

  const ctx: Ctx = { specs: [], hidden: 4 * m.baseCh }
  const levels = m.channelMult.length
  const chs = m.channelMult.map((mult) => m.baseCh * mult)

  // time MLP: Linear(timeEmbDim→hidden) then Linear(hidden→hidden), named temb.1 / temb.2
  emitLinear(ctx, "temb.1", "temb.0", m.timeEmbDim, ctx.hidden)
  emitLinear(ctx, "temb.2", "temb.1", ctx.hidden, ctx.hidden)

  // stem conv
  emitConv(ctx, "in", "conv_in", "conv3", m.channels, chs[0])

  let curCh = chs[0]
  // down path
  for (let i = 0; i < levels; i++) {
    for (let j = 0; j < m.numResBlocks; j++) {
      emitResBlock(ctx, `d${i}.${j}`, `down.${i}.${j}`, curCh, chs[i])
      curCh = chs[i]
      if (m.attnLevels[i]) emitAttn(ctx, `d${i}.${j}.attn`, `down.${i}.${j}.attn`, chs[i])
    }
    if (i < levels - 1) emitConv(ctx, `down${i}`, `ds.${i}`, "conv3", chs[i], chs[i])
  }

  // mid
  emitResBlock(ctx, "mid.0", "mid.0", curCh, curCh)
  if (m.midAttn) emitAttn(ctx, "mid.attn", "mid.attn", curCh)
  emitResBlock(ctx, "mid.1", "mid.1", curCh, curCh)

  // up path (levels from deepest to shallowest)
  for (let i = levels - 1; i >= 0; i--) {
    for (let j = 0; j < m.numResBlocks; j++) {
      emitResBlock(ctx, `u${i}.${j}`, `up.${i}.${j}`, curCh + chs[i], chs[i])
      curCh = chs[i]
      if (m.attnLevels[i]) emitAttn(ctx, `u${i}.${j}.attn`, `up.${i}.${j}.attn`, chs[i])
    }
    if (i > 0) {
      emitConv(ctx, `up${i}`, `us.${i - 1}`, "conv3", chs[i], chs[i - 1])
      curCh = chs[i - 1] // channels after this upsample conv (mirrors the worker)
    }
  }

  // head
  emitGn(ctx, "out.gn", "out_gn", chs[0])
  emitConv(ctx, "out", "conv_out", "conv3", chs[0], m.channels)

  if (arch === "gad") {
    // discriminator head: Conv2d(chs0, 4, 3, stride 2) + Linear(4, 1)
    emitConv(ctx, "d.h1", "d.h1", "conv3", chs[0], 4)
    emitLinear(ctx, "d.h2", "d.h2", 4, 1)
  }

  return ctx.specs
}

export function layoutTotalParams(specs: TensorSpec[]): number {
  // weight + bias are separate entries; params = sum of all numels
  return specs.reduce((a, s) => a + s.numel, 0)
}

/* ---------------- packed-buffer parsing ---------------- */

export interface ParsedWeights {
  trainedSteps: number
  config: unknown
  /** tensors in the same order as buildTensorLayout */
  tensors: Float32Array[]
}

/**
 * Split a packed export buffer:
 *   [u32 LE headerLen][JSON header][pad→4][float32 payload]
 */
export function parseWeightsBuffer(buffer: ArrayBuffer, specs: TensorSpec[]): ParsedWeights {
  const dv = new DataView(buffer)
  const hbLen = dv.getUint32(0, true)
  if (hbLen <= 0 || 4 + hbLen > buffer.byteLength) {
    throw new Error("weights buffer: corrupt header length")
  }
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, hbLen)))
  const dataStart = 4 + hbLen + ((4 - (hbLen % 4)) % 4)
  const expected = layoutTotalParams(specs)
  if (header.params !== expected) {
    throw new Error(
      `weights buffer: ${header.params} params but the design needs ${expected} — architecture mismatch`,
    )
  }
  const flat = new Float32Array(buffer, dataStart, header.params)
  const tensors: Float32Array[] = []
  let o = 0
  for (const s of specs) {
    tensors.push(flat.slice(o, o + s.numel))
    o += s.numel
  }
  if (specs.length !== header.tensors) {
    throw new Error(
      `weights buffer: ${header.tensors} tensors recorded but layout has ${specs.length}`,
    )
  }
  return { trainedSteps: header.trainedSteps ?? 0, config: header.config, tensors }
}

/** base64 → ArrayBuffer (main thread; used for kit building). */
export function base64ToArrayBuffer(b64: string): ArrayBuffer {
  const bin = atob(b64)
  const bytes = new Uint8Array(bin.length)
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i)
  return bytes.buffer
}
