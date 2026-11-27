// ============================================================
// DiffusionLab — configuration types, presets, arch estimates
// A REAL toy diffusion model trained with real weights / real
// backprop inside a Web Worker. Six architectures: the classic
// pixel-space U-Net plus five hybrid designs (TransDiff, HART,
// Hi-DiT, LaTtE-Flow, GAD) — all real, all trainable in-browser.
// ============================================================

export type ArchitectureId = "unet" | "transdiff" | "hart" | "hidit" | "latteflow" | "gad"

export interface HybridConfig {
  width: number // transformer width (32..128)
  depth: number // DiT / decoder blocks (1..8)
  arDepth: number // AR transformer blocks (1..4, TransDiff/HART)
  heads: number // attention heads (1..4)
  groups: number // timestep expert groups (2..4, LaTtE-Flow)
  tau: number // pixel-stream gate threshold (0.15..0.85, Hi-DiT)
  advWeight: number // adversarial loss weight λ (0..0.3, GAD)
}

export const DEFAULT_HYBRID: HybridConfig = {
  width: 48,
  depth: 3,
  arDepth: 2,
  heads: 4,
  groups: 3,
  tau: 0.5,
  advWeight: 0.05,
}

export interface ModelConfig {
  imgSize: 8 | 16 | 32
  channels: 1 | 3
  baseCh: number // 8..64 (U-Net family)
  channelMult: number[] // per-level multiplier (len 2..3, U-Net family)
  numResBlocks: number // 1..2 (U-Net family)
  attnLevels: boolean[] // self-attention per level (U-Net family)
  attnHeads: number // 1..8
  midAttn: boolean
  timeEmbDim: number // 32..128
  dropout: number // 0..0.3
  architecture: ArchitectureId
  hybrid: HybridConfig
}

export interface DiffusionConfig {
  timesteps: number // training T: 100..1000
  betaSchedule: "linear" | "cosine" | "quadratic"
  betaStart: number // for linear/quadratic
  betaEnd: number
}

export type OptimizerId = "adamw" | "adam" | "sgd"
export type LrSchedulerId = "constant" | "warmup-cosine" | "warmup-linear"

export interface TrainConfig {
  steps: number
  batchSize: number
  learningRate: number
  lrScheduler: LrSchedulerId
  warmupSteps: number
  optimizer: OptimizerId
  weightDecay: number
  emaDecay: number // 0 = off
  gradClip: number // 0 = off
  holdout: number // validation fraction 0..0.3
  valEvery: number
  augmentHFlip: boolean
  augmentVFlip: boolean
  seed: number
  previewEvery: number
  previewBatch: number
  previewSteps: number
}

export interface SyntheticConfig {
  count: number // 64..4096
  seed: number
  maxShapes: number // 1..6
}

export interface LabConfig {
  experimentName: string
  presetId: string
  model: ModelConfig
  diffusion: DiffusionConfig
  train: TrainConfig
  synthetic: SyntheticConfig
  useSynthetic: boolean
  useReal: boolean
  useUploads: boolean
}

export const MAX_LEVELS = 3

export function imgSizeAllowedLevels(size: number): number {
  // 8 -> 2 levels (8,4), 16 -> 3 (16,8,4), 32 -> 3 (32,16,8)
  if (size <= 8) return 2
  return 3
}

// ------------------------------------------------------------
// Presets
// ------------------------------------------------------------

export interface PresetSpec {
  id: string
  name: string
  tagline: string
  config: Omit<LabConfig, "experimentName">
}

export const PRESETS: PresetSpec[] = [
  {
    id: "nano-shapes",
    name: "Nano",
    tagline: "8×8 · tiny U-Net · trains in ~2 min",
    config: {
      presetId: "nano-shapes",
      model: {
        imgSize: 8,
        channels: 3,
        baseCh: 16,
        channelMult: [1, 2],
        numResBlocks: 1,
        attnLevels: [false, true],
        attnHeads: 4,
        midAttn: true,
        timeEmbDim: 48,
        dropout: 0,
        architecture: "unet",
        hybrid: { ...DEFAULT_HYBRID },
      },
      diffusion: { timesteps: 300, betaSchedule: "cosine", betaStart: 0.0001, betaEnd: 0.02 },
      train: {
        steps: 500,
        batchSize: 12,
        learningRate: 0.0012,
        lrScheduler: "warmup-cosine",
        warmupSteps: 40,
        optimizer: "adamw",
        weightDecay: 0,
        emaDecay: 0.995,
        gradClip: 1,
        holdout: 0.15,
        valEvery: 50,
        augmentHFlip: true,
        augmentVFlip: false,
        seed: 42,
        previewEvery: 25,
        previewBatch: 8,
        previewSteps: 20,
      },
      synthetic: { count: 512, seed: 7, maxShapes: 3 },
      useSynthetic: true,
      useReal: false,
      useUploads: false,
    },
  },
  {
    id: "classic-16",
    name: "Classic",
    tagline: "16×16 RGB · balanced speed/quality (~5 min)",
    config: {
      presetId: "classic-16",
      model: {
        imgSize: 16,
        channels: 3,
        baseCh: 20,
        channelMult: [1, 2],
        numResBlocks: 1,
        attnLevels: [false, true],
        attnHeads: 4,
        midAttn: true,
        timeEmbDim: 64,
        dropout: 0,
        architecture: "unet",
        hybrid: { ...DEFAULT_HYBRID },
      },
      diffusion: { timesteps: 400, betaSchedule: "cosine", betaStart: 0.0001, betaEnd: 0.02 },
      train: {
        steps: 600,
        batchSize: 6,
        learningRate: 0.0012,
        lrScheduler: "warmup-cosine",
        warmupSteps: 80,
        optimizer: "adamw",
        weightDecay: 0,
        emaDecay: 0.995,
        gradClip: 1,
        holdout: 0.15,
        valEvery: 50,
        augmentHFlip: true,
        augmentVFlip: false,
        seed: 42,
        previewEvery: 50,
        previewBatch: 8,
        previewSteps: 24,
      },
      synthetic: { count: 768, seed: 7, maxShapes: 3 },
      useSynthetic: true,
      useReal: true,
      useUploads: false,
    },
  },
  {
    id: "wide-16",
    name: "Wide",
    tagline: "16×16 · 3 levels · deeper attention (slow)",
    config: {
      presetId: "wide-16",
      model: {
        imgSize: 16,
        channels: 3,
        baseCh: 32,
        channelMult: [1, 2, 2],
        numResBlocks: 2,
        attnLevels: [false, false, true],
        attnHeads: 4,
        midAttn: true,
        timeEmbDim: 64,
        dropout: 0,
        architecture: "unet",
        hybrid: { ...DEFAULT_HYBRID },
      },
      diffusion: { timesteps: 500, betaSchedule: "cosine", betaStart: 0.0001, betaEnd: 0.02 },
      train: {
        steps: 1000,
        batchSize: 6,
        learningRate: 0.0006,
        lrScheduler: "warmup-cosine",
        warmupSteps: 80,
        optimizer: "adamw",
        weightDecay: 0,
        emaDecay: 0.995,
        gradClip: 1,
        holdout: 0.15,
        valEvery: 50,
        augmentHFlip: true,
        augmentVFlip: false,
        seed: 42,
        previewEvery: 50,
        previewBatch: 8,
        previewSteps: 24,
      },
      synthetic: { count: 1024, seed: 7, maxShapes: 4 },
      useSynthetic: true,
      useReal: true,
      useUploads: false,
    },
  },
  {
    id: "photo-32",
    name: "Photo",
    tagline: "32×32 · for real photos & uploads (very slow)",
    config: {
      presetId: "photo-32",
      model: {
        imgSize: 32,
        channels: 3,
        baseCh: 20,
        channelMult: [1, 2, 2],
        numResBlocks: 1,
        attnLevels: [false, false, true],
        attnHeads: 4,
        midAttn: true,
        timeEmbDim: 64,
        dropout: 0,
        architecture: "unet",
        hybrid: { ...DEFAULT_HYBRID },
      },
      diffusion: { timesteps: 500, betaSchedule: "cosine", betaStart: 0.0001, betaEnd: 0.02 },
      train: {
        steps: 1200,
        batchSize: 6,
        learningRate: 0.0006,
        lrScheduler: "warmup-cosine",
        warmupSteps: 100,
        optimizer: "adamw",
        weightDecay: 0,
        emaDecay: 0.995,
        gradClip: 1,
        holdout: 0.15,
        valEvery: 50,
        augmentHFlip: true,
        augmentVFlip: false,
        seed: 42,
        previewEvery: 75,
        previewBatch: 6,
        previewSteps: 30,
      },
      synthetic: { count: 512, seed: 7, maxShapes: 3 },
      useSynthetic: false,
      useReal: true,
      useUploads: true,
    },
  },
  {
    id: "mono-16",
    name: "Mono",
    tagline: "16×16 grayscale · fast convergence",
    config: {
      presetId: "mono-16",
      model: {
        imgSize: 16,
        channels: 1,
        baseCh: 20,
        channelMult: [1, 2],
        numResBlocks: 1,
        attnLevels: [false, true],
        attnHeads: 4,
        midAttn: true,
        timeEmbDim: 48,
        dropout: 0,
        architecture: "unet",
        hybrid: { ...DEFAULT_HYBRID },
      },
      diffusion: { timesteps: 400, betaSchedule: "cosine", betaStart: 0.0001, betaEnd: 0.02 },
      train: {
        steps: 700,
        batchSize: 10,
        learningRate: 0.001,
        lrScheduler: "warmup-cosine",
        warmupSteps: 60,
        optimizer: "adamw",
        weightDecay: 0,
        emaDecay: 0.995,
        gradClip: 1,
        holdout: 0.15,
        valEvery: 50,
        augmentHFlip: true,
        augmentVFlip: false,
        seed: 42,
        previewEvery: 50,
        previewBatch: 8,
        previewSteps: 24,
      },
      synthetic: { count: 640, seed: 7, maxShapes: 3 },
      useSynthetic: true,
      useReal: true,
      useUploads: false,
    },
  },
  // ---- hybrid architectures ----
  {
    id: "transdiff-16",
    name: "TransDiff",
    tagline: "AR semantic encoder + flow DiT decoder",
    config: {
      presetId: "transdiff-16",
      model: {
        imgSize: 16,
        channels: 3,
        baseCh: 20,
        channelMult: [1, 2],
        numResBlocks: 1,
        attnLevels: [false, true],
        attnHeads: 4,
        midAttn: true,
        timeEmbDim: 64,
        dropout: 0,
        architecture: "transdiff",
        hybrid: { ...DEFAULT_HYBRID, width: 48, depth: 3, arDepth: 2, heads: 4 },
      },
      diffusion: { timesteps: 400, betaSchedule: "cosine", betaStart: 0.0001, betaEnd: 0.02 },
      train: {
        steps: 500,
        batchSize: 6,
        learningRate: 0.001,
        lrScheduler: "warmup-cosine",
        warmupSteps: 60,
        optimizer: "adamw",
        weightDecay: 0,
        emaDecay: 0.995,
        gradClip: 1,
        holdout: 0.15,
        valEvery: 50,
        augmentHFlip: false,
        augmentVFlip: false,
        seed: 42,
        previewEvery: 50,
        previewBatch: 6,
        previewSteps: 24,
      },
      synthetic: { count: 768, seed: 7, maxShapes: 3 },
      useSynthetic: true,
      useReal: true,
      useUploads: false,
    },
  },
  {
    id: "hart-16",
    name: "HART",
    tagline: "AR tokens + tiny residual diffusion MLP",
    config: {
      presetId: "hart-16",
      model: {
        imgSize: 16,
        channels: 3,
        baseCh: 20,
        channelMult: [1, 2],
        numResBlocks: 1,
        attnLevels: [false, true],
        attnHeads: 4,
        midAttn: true,
        timeEmbDim: 64,
        dropout: 0,
        architecture: "hart",
        hybrid: { ...DEFAULT_HYBRID, width: 48, arDepth: 2, heads: 4 },
      },
      diffusion: { timesteps: 300, betaSchedule: "cosine", betaStart: 0.0001, betaEnd: 0.02 },
      train: {
        steps: 500,
        batchSize: 6,
        learningRate: 0.001,
        lrScheduler: "warmup-cosine",
        warmupSteps: 60,
        optimizer: "adamw",
        weightDecay: 0,
        emaDecay: 0.995,
        gradClip: 1,
        holdout: 0.15,
        valEvery: 50,
        augmentHFlip: false,
        augmentVFlip: false,
        seed: 42,
        previewEvery: 50,
        previewBatch: 6,
        previewSteps: 8,
      },
      synthetic: { count: 768, seed: 7, maxShapes: 3 },
      useSynthetic: true,
      useReal: true,
      useUploads: false,
    },
  },
  {
    id: "hidit-16",
    name: "Hi-DiT",
    tagline: "dual-stream DiT · gated pixel branch",
    config: {
      presetId: "hidit-16",
      model: {
        imgSize: 16,
        channels: 3,
        baseCh: 20,
        channelMult: [1, 2],
        numResBlocks: 1,
        attnLevels: [false, true],
        attnHeads: 4,
        midAttn: true,
        timeEmbDim: 64,
        dropout: 0,
        architecture: "hidit",
        hybrid: { ...DEFAULT_HYBRID, width: 48, depth: 4, heads: 4, tau: 0.5 },
      },
      diffusion: { timesteps: 400, betaSchedule: "cosine", betaStart: 0.0001, betaEnd: 0.02 },
      train: {
        steps: 600,
        batchSize: 6,
        learningRate: 0.001,
        lrScheduler: "warmup-cosine",
        warmupSteps: 60,
        optimizer: "adamw",
        weightDecay: 0,
        emaDecay: 0.995,
        gradClip: 1,
        holdout: 0.15,
        valEvery: 50,
        augmentHFlip: true,
        augmentVFlip: false,
        seed: 42,
        previewEvery: 50,
        previewBatch: 6,
        previewSteps: 24,
      },
      synthetic: { count: 768, seed: 7, maxShapes: 3 },
      useSynthetic: true,
      useReal: true,
      useUploads: false,
    },
  },
  {
    id: "latteflow-16",
    name: "LaTtE-Flow",
    tagline: "flow matching · timestep expert groups",
    config: {
      presetId: "latteflow-16",
      model: {
        imgSize: 16,
        channels: 3,
        baseCh: 20,
        channelMult: [1, 2],
        numResBlocks: 1,
        attnLevels: [false, true],
        attnHeads: 4,
        midAttn: true,
        timeEmbDim: 64,
        dropout: 0,
        architecture: "latteflow",
        hybrid: { ...DEFAULT_HYBRID, width: 48, depth: 6, heads: 4, groups: 3 },
      },
      diffusion: { timesteps: 400, betaSchedule: "cosine", betaStart: 0.0001, betaEnd: 0.02 },
      train: {
        steps: 600,
        batchSize: 6,
        learningRate: 0.001,
        lrScheduler: "warmup-cosine",
        warmupSteps: 60,
        optimizer: "adamw",
        weightDecay: 0,
        emaDecay: 0.995,
        gradClip: 1,
        holdout: 0.15,
        valEvery: 50,
        augmentHFlip: true,
        augmentVFlip: false,
        seed: 42,
        previewEvery: 50,
        previewBatch: 6,
        previewSteps: 24,
      },
      synthetic: { count: 768, seed: 7, maxShapes: 3 },
      useSynthetic: true,
      useReal: true,
      useUploads: false,
    },
  },
  {
    id: "gad-16",
    name: "GAD",
    tagline: "one U-Net as generator + discriminator",
    config: {
      presetId: "gad-16",
      model: {
        imgSize: 16,
        channels: 3,
        baseCh: 16,
        channelMult: [1, 2],
        numResBlocks: 1,
        attnLevels: [false, true],
        attnHeads: 4,
        midAttn: true,
        timeEmbDim: 48,
        dropout: 0,
        architecture: "gad",
        hybrid: { ...DEFAULT_HYBRID, advWeight: 0.05 },
      },
      diffusion: { timesteps: 400, betaSchedule: "cosine", betaStart: 0.0001, betaEnd: 0.02 },
      train: {
        steps: 300,
        batchSize: 6,
        learningRate: 0.0008,
        lrScheduler: "warmup-cosine",
        warmupSteps: 40,
        optimizer: "adamw",
        weightDecay: 0,
        emaDecay: 0.995,
        gradClip: 1,
        holdout: 0.15,
        valEvery: 50,
        augmentHFlip: true,
        augmentVFlip: false,
        seed: 42,
        previewEvery: 50,
        previewBatch: 6,
        previewSteps: 24,
      },
      synthetic: { count: 768, seed: 7, maxShapes: 3 },
      useSynthetic: true,
      useReal: true,
      useUploads: false,
    },
  },
]

export const DEFAULT_CONFIG: LabConfig = {
  experimentName: "my-first-diffusion",
  ...PRESETS[1].config,
}

export function applyPresetConfig(presetId: string, current: LabConfig): LabConfig {
  const preset = PRESETS.find((p) => p.id === presetId)
  if (!preset) return current
  return {
    ...current,
    presetId,
    model: {
      ...preset.config.model,
      channelMult: [...preset.config.model.channelMult],
      attnLevels: [...preset.config.model.attnLevels],
      hybrid: { ...preset.config.model.hybrid },
    },
    diffusion: { ...preset.config.diffusion },
    train: { ...preset.config.train },
    synthetic: { ...preset.config.synthetic },
    useSynthetic: preset.config.useSynthetic,
    useReal: preset.config.useReal,
    useUploads: preset.config.useUploads,
  }
}

export function getPreset(id: string): PresetSpec | undefined {
  return PRESETS.find((p) => p.id === id)
}

// ------------------------------------------------------------
// Architecture statistics (mirrors the worker's builders EXACTLY —
// verified against `bun public/workers/diffusion-worker.js layouts`)
// ------------------------------------------------------------

export interface ArchStats {
  unetParams: number
  layers: number
  convs: number
  attentionBlocks: number
  levels: { ch: number; res: number; attn: boolean }[]
  macsPerSampleFwd: number // multiply-accumulates, one forward pass
  imgSize: number
  channels: number
  receptiveHint: string
  architecture: ArchitectureId
}

function convParams(inCh: number, outCh: number, k: number, bias = true): number {
  return inCh * outCh * k * k + (bias ? outCh : 0)
}

function convMacs(inCh: number, outCh: number, k: number, px: number): number {
  return inCh * outCh * k * k * px
}

function linParams(din: number, dout: number): number {
  return din * dout + dout
}

export function archOfConfig(cfg: LabConfig): ArchitectureId {
  return (cfg.model.architecture || "unet") as ArchitectureId
}

/* transformer block parameter counts (mirror the worker's constructors) */
function arBlockParams(W: number): number {
  return (
    2 * W + // ln1
    (3 * W * W + 3 * W) + // attn.qkv
    (W * W + W) + // attn.proj
    2 * W + // ln2
    (4 * W * W + 4 * W) + // mlp.fc1
    (4 * W * W + W) // mlp.fc2
  )
}

function ditBlockParams(W: number): number {
  return (
    (W * 6 * W + 6 * W) + // ada
    2 * W + // ln1
    (3 * W * W + 3 * W) + // attn.qkv
    (W * W + W) + // attn.proj
    2 * W + // ln2
    (4 * W * W + 4 * W) + // mlp.fc1
    (4 * W * W + W) // mlp.fc2
  )
}

function ditXBlockParams(W: number): number {
  return (
    (W * 9 * W + 9 * W) + // ada
    6 * W + // ln1/ln2/ln3
    (3 * W * W + 3 * W) + // attn.qkv
    (W * W + W) + // attn.proj
    (W * W + W) + // ca.q
    (2 * W * W + 2 * W) + // ca.kv
    (W * W + W) + // ca.proj
    (4 * W * W + 4 * W) + // mlp.fc1
    (4 * W * W + W) // mlp.fc2
  )
}

function arStageParams(W: number, arDepth: number, C: number, g: number): number {
  const L = g * g
  const V1 = Math.pow(4, C) + 1
  return (
    V1 * W + // embed
    (L + 1) * W + // pos
    arDepth * arBlockParams(W) +
    2 * W + // lnF
    linParams(W, V1) // head
  )
}

function hybridPatch(size: number): number {
  return size <= 8 ? 2 : 4
}
function hybridGrid(size: number): number {
  return size <= 8 ? 2 : 4
}

function unetParamCount(m: ModelConfig): number {
  const levels = m.channelMult.length
  const chs = m.channelMult.map((mult) => m.baseCh * mult)
  let params = 0
  const hidden = 4 * m.baseCh
  params += convParams(m.timeEmbDim, hidden, 1) + convParams(hidden, hidden, 1)
  const resPx: number[] = []
  for (let i = 0; i < levels; i++) resPx.push(m.imgSize / 2 ** i)
  const resBlock = (inCh: number, outCh: number) => {
    params += inCh * 2 // gn1 normalizes the input
    params += convParams(inCh, outCh, 3)
    params += convParams(hidden, outCh, 1)
    params += outCh * 2
    params += convParams(outCh, outCh, 3)
    if (inCh !== outCh) params += convParams(inCh, outCh, 1)
  }
  const attnBlock = (ch: number) => {
    params += ch * 2 + convParams(ch, 3 * ch, 1) + convParams(ch, ch, 1)
  }
  let curCh: number = m.channels
  params += convParams(curCh, chs[0], 3)
  curCh = chs[0]
  for (let i = 0; i < levels; i++) {
    for (let j = 0; j < m.numResBlocks; j++) {
      resBlock(curCh, chs[i])
      curCh = chs[i]
      if (m.attnLevels[i]) attnBlock(chs[i])
    }
    if (i < levels - 1) params += convParams(chs[i], chs[i], 3)
  }
  resBlock(curCh, curCh)
  if (m.midAttn) attnBlock(curCh)
  resBlock(curCh, curCh)
  for (let i = levels - 1; i >= 0; i--) {
    for (let j = 0; j < m.numResBlocks; j++) {
      resBlock(curCh + chs[i], chs[i])
      curCh = chs[i]
      if (m.attnLevels[i]) attnBlock(chs[i])
    }
    if (i > 0) {
      params += convParams(chs[i], chs[i - 1], 3)
      curCh = chs[i - 1] // channels after this upsample conv (mirrors the worker)
    }
  }
  params += chs[0] * 2 + convParams(chs[0], m.channels, 3)
  return params
}

function unetMacs(m: ModelConfig): number {
  const levels = m.channelMult.length
  const chs = m.channelMult.map((mult) => m.baseCh * mult)
  const hidden = 4 * m.baseCh
  let macs = 0
  const resPx: number[] = []
  for (let i = 0; i < levels; i++) resPx.push(m.imgSize / 2 ** i)
  const resBlock = (inCh: number, outCh: number, px: number) => {
    macs += convMacs(inCh, outCh, 3, px) + convMacs(outCh, outCh, 3, px) + convMacs(hidden, outCh, 1, 1)
  }
  const attnBlock = (ch: number, px: number) => {
    const n = px
    macs += convMacs(ch, 3 * ch, 1, px) + convMacs(ch, ch, 1, px) + n * n * ch * 2
  }
  let curCh: number = m.channels
  macs += convMacs(curCh, chs[0], 3, m.imgSize * m.imgSize)
  curCh = chs[0]
  for (let i = 0; i < levels; i++) {
    for (let j = 0; j < m.numResBlocks; j++) {
      resBlock(curCh, chs[i], resPx[i] * resPx[i])
      curCh = chs[i]
      if (m.attnLevels[i]) attnBlock(chs[i], resPx[i] * resPx[i])
    }
    if (i < levels - 1) macs += convMacs(chs[i], chs[i], 3, resPx[i + 1] * resPx[i + 1])
  }
  resBlock(curCh, curCh, resPx[levels - 1] * resPx[levels - 1])
  if (m.midAttn) attnBlock(curCh, resPx[levels - 1] * resPx[levels - 1])
  resBlock(curCh, curCh, resPx[levels - 1] * resPx[levels - 1])
  for (let i = levels - 1; i >= 0; i--) {
    for (let j = 0; j < m.numResBlocks; j++) {
      resBlock(curCh + chs[i], chs[i], resPx[i] * resPx[i])
      curCh = chs[i]
      if (m.attnLevels[i]) attnBlock(chs[i], resPx[i] * resPx[i])
    }
    if (i > 0) macs += convMacs(chs[i], chs[i - 1], 3, resPx[i - 1] * resPx[i - 1])
  }
  macs += convMacs(chs[0], m.channels, 3, m.imgSize * m.imgSize)
  return macs
}

export function computeArchStats(cfg: LabConfig): ArchStats {
  const m = cfg.model
  const arch = archOfConfig(cfg)
  const size = m.imgSize
  const C = m.channels
  const hy = m.hybrid || DEFAULT_HYBRID
  const W = hy.width
  const levels = m.channelMult.length
  const chs = m.channelMult.map((mult) => m.baseCh * mult)
  const resPx: number[] = []
  for (let i = 0; i < levels; i++) resPx.push(m.imgSize / 2 ** i)

  const unetLevels = chs.map((ch, i) => ({ ch, res: resPx[i], attn: m.attnLevels[i] }))
  const tokLevels = [{ ch: W, res: hybridPatch(size), attn: true }]

  const base = (): ArchStats => ({
    unetParams: 0,
    layers: 0,
    convs: 0,
    attentionBlocks: 0,
    levels: [],
    macsPerSampleFwd: 0,
    imgSize: size,
    channels: C,
    receptiveHint: "",
    architecture: arch,
  })

  if (arch === "unet" || arch === "gad") {
    let params = unetParamCount(m)
    let layers = 0
    let convs = 0
    let attnBlocks = 0
    // count convs/attn like the original estimator
    convs += 2 // temb linears counted as layers below; keep original counting:
    const countRes = (inCh: number, outCh: number) => {
      layers += inCh !== outCh ? 3 : 2
      convs += inCh !== outCh ? 3 : 2
    }
    const countAttn = () => {
      layers += 1
      attnBlocks += 1
    }
    let curCh: number = m.channels
    layers += 1; convs += 1
    curCh = chs[0]
    for (let i = 0; i < levels; i++) {
      for (let j = 0; j < m.numResBlocks; j++) {
        countRes(curCh, chs[i])
        curCh = chs[i]
        if (m.attnLevels[i]) countAttn()
      }
      if (i < levels - 1) { layers += 1; convs += 1 }
    }
    layers += 2
    if (m.midAttn) { layers += 1; attnBlocks += 1 }
    for (let i = levels - 1; i >= 0; i--) {
      for (let j = 0; j < m.numResBlocks; j++) {
        countRes(curCh + chs[i], chs[i])
        curCh = chs[i]
        if (m.attnLevels[i]) countAttn()
      }
      if (i > 0) { layers += 1; convs += 1 }
    }
    layers += 1; convs += 1
    let macs = unetMacs(m)
    let hint = `${levels} levels · ${m.numResBlocks} res-blocks/level · bottleneck ${resPx[levels - 1]}×${resPx[levels - 1]}`
    if (arch === "gad") {
      params += convParams(chs[0], 4, 3) + linParams(4, 1) // D head
      layers += 4
      convs += 1
      hint = `U-Net + D head · λ=${hy.advWeight} · ~4 fwd/bwd passes per step`
    }
    return {
      ...base(),
      unetParams: params,
      layers,
      convs,
      attentionBlocks: attnBlocks,
      levels: unetLevels,
      macsPerSampleFwd: macs,
      receptiveHint: hint,
    }
  }

  if (arch === "transdiff") {
    const g = hybridGrid(size)
    const p = hybridPatch(size)
    const Ntok = (size / p) * (size / p)
    const params =
      arStageParams(W, hy.arDepth, C, g) +
      linParams(m.timeEmbDim, W) + linParams(W, W) + // dit.temb.1/2
      linParams(C * p * p, W) + // dit.in
      Ntok * W + // dit.pos
      hy.depth * ditXBlockParams(W) +
      2 * W + // dit.lnF
      linParams(W, C * p * p) // dit.out
    const macs =
      Ntok * (hy.depth * (12 * W * W + 2 * Ntok * W)) +
      arStageParams(W, hy.arDepth, C, g) * 2 // crude transformer mac estimate
    return {
      ...base(),
      unetParams: params,
      layers: hy.depth + hy.arDepth + 4,
      convs: 0,
      attentionBlocks: hy.depth * 2 + hy.arDepth,
      levels: tokLevels,
      macsPerSampleFwd: macs,
      receptiveHint: `AR seq ${g * g + 1} · ${hy.depth} DiT blocks × ${W}d · flow matching`,
    }
  }

  if (arch === "hart") {
    const g = hybridGrid(size)
    const perImg = C * size * size
    const hid = 2 * W
    const params =
      arStageParams(W, hy.arDepth, C, g) +
      linParams(m.timeEmbDim, W) + linParams(W, W) + // rd.temb
      linParams(W, W) + // rd.cond
      linParams(perImg + 2 * W, hid) + // rd.fcIn
      linParams(hid, hid) + // rd.fcMid
      linParams(hid, perImg) // rd.out
    const macs = arStageParams(W, hy.arDepth, C, g) * 2 + (perImg + 2 * W) * hid * 2 + hid * hid + hid * perImg
    return {
      ...base(),
      unetParams: params,
      layers: hy.arDepth + 6,
      convs: 0,
      attentionBlocks: hy.arDepth,
      levels: tokLevels,
      macsPerSampleFwd: macs,
      receptiveHint: `AR seq ${g * g + 1} · residual MLP ${hid}d · 8-step refine`,
    }
  }

  if (arch === "hidit") {
    const pLat = size <= 8 ? 2 : size <= 16 ? 4 : 8
    const pPix = pLat / 2
    const Nlat = (size / pLat) * (size / pLat)
    const Npix = (size / pPix) * (size / pPix)
    const params =
      linParams(m.timeEmbDim, W) + linParams(W, W) +
      linParams(C * pLat * pLat, W) +
      Nlat * W +
      linParams(C * pPix * pPix, W) +
      Npix * W +
      hy.depth * ditBlockParams(W) +
      linParams(W, C * pLat * pLat) +
      linParams(W, C * pPix * pPix)
    const Nmax = Nlat + Npix
    const macs = Nmax * hy.depth * (12 * W * W + 2 * Nmax * W)
    return {
      ...base(),
      unetParams: params,
      layers: hy.depth + 6,
      convs: 0,
      attentionBlocks: hy.depth,
      levels: tokLevels,
      macsPerSampleFwd: macs,
      receptiveHint: `latent ${Nlat} + pixel ${Npix} tokens · gate τ=${hy.tau}`,
    }
  }

  // latteflow
  const p = hybridPatch(size)
  const Ntok = (size / p) * (size / p)
  const K = Math.max(2, Math.min(4, hy.groups))
  const bpg = Math.max(1, Math.ceil(Math.max(1, hy.depth) / K))
  const params =
    linParams(m.timeEmbDim, W) + linParams(W, W) +
    linParams(C * p * p, W) +
    Ntok * W +
    K * ditXBlockParams(W) + // group heads cross-attend
    (K * bpg - K) * ditBlockParams(W) +
    2 * W +
    linParams(W, C * p * p)
  const macs = Ntok * bpg * (12 * W * W + 2 * Ntok * W) // only one group runs per step
  return {
    ...base(),
    unetParams: params,
    layers: K * bpg + 4,
    convs: 0,
    attentionBlocks: K * bpg,
    levels: tokLevels,
    macsPerSampleFwd: macs,
    receptiveHint: `${K} expert groups × ${bpg} blocks · only 1 group active per step`,
  }
}

// ------------------------------------------------------------
// Validation & honest heuristics
// ------------------------------------------------------------

export interface ConfigIssue {
  severity: "info" | "warn" | "error"
  title: string
  message: string
}

export function validateConfig(cfg: LabConfig, uploadCount: number, benchmarkMsPerStep: number | null): ConfigIssue[] {
  const issues: ConfigIssue[] = []
  const m = cfg.model
  const arch = archOfConfig(cfg)
  const stats = computeArchStats(cfg)
  const isTransformer = arch !== "unet" && arch !== "gad"
  const isFlow = arch === "transdiff" || arch === "latteflow"

  // structural validation (U-Net family)
  if (arch === "unet" || arch === "gad") {
    if (m.channelMult.length !== m.attnLevels.length) {
      issues.push({
        severity: "error",
        title: "Attention levels mismatch",
        message: "attnLevels must have one entry per resolution level.",
      })
    }
    if (m.channelMult.length > imgSizeAllowedLevels(m.imgSize)) {
      issues.push({
        severity: "error",
        title: "Too many levels for this image size",
        message: `${m.imgSize}px supports at most ${imgSizeAllowedLevels(m.imgSize)} levels.`,
      })
    }
    const headsOk = m.attnHeads >= 1 && m.attnHeads <= 8
    const chDivisible = m.channelMult.every((mult) => (m.baseCh * mult) % m.attnHeads === 0)
    if (!headsOk || !chDivisible) {
      issues.push({
        severity: "error",
        title: "Attention heads must divide channel widths",
        message: `Every level's channels (base × mult) must be divisible by heads (${m.attnHeads}).`,
      })
    }
  } else {
    const hy = m.hybrid || DEFAULT_HYBRID
    if (hy.width % hy.heads !== 0) {
      issues.push({
        severity: "error",
        title: "Heads must divide the transformer width",
        message: `Width ${hy.width} is not divisible by ${hy.heads} heads — the engine falls back to 1 head.`,
      })
    }
    if (arch === "latteflow" && hy.depth < hy.groups) {
      issues.push({
        severity: "warn",
        title: "Fewer blocks than expert groups",
        message: `Depth ${hy.depth} with ${hy.groups} groups leaves some groups with a single block — increase depth for richer experts.`,
      })
    }
  }
  if (arch === "gad" && m.dropout > 0) {
    issues.push({
      severity: "error",
      title: "GAD requires dropout = 0",
      message: "The adversarial branch re-runs the generator pass; dropout noise between passes would corrupt the gradient.",
    })
  }
  if (isFlow) {
    issues.push({
      severity: "info",
      title: "Continuous-time flow objective",
      message: `${arch === "transdiff" ? "TransDiff's decoder" : "LaTtE-Flow"} trains with flow matching on continuous t ∈ [0,1] — the β schedule below only affects the other architectures (and HART's residual MLP).`,
    })
  }

  // dataset
  const sources = [cfg.useSynthetic, cfg.useReal, cfg.useUploads && uploadCount > 0]
  if (!sources.some(Boolean)) {
    issues.push({
      severity: "error",
      title: "No training data selected",
      message: "Enable the synthetic generator, the bundled photo set, or upload images.",
    })
  }
  if (cfg.useUploads && uploadCount === 0) {
    issues.push({
      severity: "warn",
      title: "Uploads enabled but empty",
      message: "Upload images in the dataset panel or disable the uploads source.",
    })
  }
  const datasetCount =
    (cfg.useSynthetic ? cfg.synthetic.count : 0) + (cfg.useReal ? 16 : 0) + (cfg.useUploads ? uploadCount : 0)
  if (datasetCount > 0 && datasetCount < 24 && cfg.train.steps > 400) {
    issues.push({
      severity: "info",
      title: "Tiny dataset — the model will memorize",
      message: `${datasetCount} images × ${cfg.train.steps} steps: expect near-perfect reproduction instead of generalization. Perfect for "learn to draw my images".`,
    })
  }

  // learning-rate heuristics for AdamW on toy models
  if (cfg.train.optimizer !== "sgd") {
    const lr = cfg.train.learningRate
    if (lr > 0.004) {
      issues.push({
        severity: "warn",
        title: "Learning rate very hot",
        message: "Above ~4e-3 Adam(W) commonly diverges on diffusion MSE — watch for NaN.",
      })
    } else if (lr < 0.0001) {
      issues.push({
        severity: "info",
        title: "Learning rate very low",
        message: "At toy scale 3e-4 … 2e-3 converges much faster.",
      })
    }
  }
  if (cfg.train.optimizer === "sgd" && cfg.train.learningRate < 0.01) {
    issues.push({
      severity: "info",
      title: "SGD needs a bigger LR",
      message: "Plain SGD typically wants ~0.05–0.2 on this objective (and converges slower than Adam).",
    })
  }
  if (cfg.train.emaDecay > 0 && cfg.train.emaDecay >= 0.999 && cfg.train.steps < 900) {
    issues.push({
      severity: "info",
      title: "EMA decay is slow for a short run",
      message: `EMA 0.999 needs ~1000+ steps to catch up; use ≈0.99–0.995 for ${cfg.train.steps} steps.`,
    })
  }
  if (benchmarkMsPerStep && benchmarkMsPerStep > 0) {
    const gadFactor = arch === "gad" ? 1 : 1 // gad's ms/step already includes the extra passes
    const totalMin = (benchmarkMsPerStep * cfg.train.steps * gadFactor) / 60000
    if (totalMin > 25) {
      issues.push({
        severity: "warn",
        title: "Long run ahead",
        message: `Benchmarked ~${benchmarkMsPerStep.toFixed(0)} ms/step → ≈${Math.round(totalMin)} min for ${cfg.train.steps.toLocaleString()} steps. Fewer levels/channels or a smaller image trains faster.`,
      })
    }
    if (totalMin < 0.5) {
      issues.push({
        severity: "info",
        title: "Very fast run",
        message: "Room to grow: more channels, more steps, or a bigger image will buy quality.",
      })
    }
  }
  if (m.imgSize === 32 && stats.macsPerSampleFwd > 250e6) {
    issues.push({
      severity: "warn",
      title: "Heavy 32×32 configuration",
      message: "This model is expensive in pure JS — consider 16×16 while iterating.",
    })
  }
  if (cfg.train.batchSize < 4) {
    issues.push({
      severity: "info",
      title: "Small batch → noisy gradients",
      message: "Batch 2–3 works but the loss curve will be jagged (that's real gradient noise).",
    })
  }
  if (issues.length === 0) {
    issues.push({
      severity: "info",
      title: "Configuration looks healthy",
      message: `${(stats.unetParams / 1e6).toFixed(2)}M trainable parameters across ${stats.layers} layers.`,
    })
  }
  return issues
}

// ------------------------------------------------------------
// Formatting helpers
// ------------------------------------------------------------

export function fmtParams(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`
  return `${Math.round(n)}`
}

export function fmtGMacs(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} G`
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)} M`
  return `${(n / 1e3).toFixed(0)} K`
}

export function fmtTime(seconds: number): string {
  if (!isFinite(seconds)) return "—"
  if (seconds < 60) return `${seconds.toFixed(0)}s`
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ${Math.floor(seconds % 60)}s`
  return `${Math.floor(seconds / 3600)}h ${Math.floor((seconds % 3600) / 60)}m`
}

export function fmtMs(n: number): string {
  if (n >= 1000) return `${(n / 1000).toFixed(1)}s`
  return `${n.toFixed(0)}ms`
}
