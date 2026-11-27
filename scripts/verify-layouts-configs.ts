import type { LabConfig } from "../src/lib/diffusion/types"
import { DEFAULT_HYBRID } from "../src/lib/diffusion/types"

/** Mirrors selfTestConfigs() in public/workers/diffusion-worker.js exactly. */
export function selfTestConfigsLike(): Record<string, LabConfig> {
  const base = (arch: string): LabConfig => ({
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
      architecture: arch as LabConfig["model"]["architecture"],
      hybrid: { ...DEFAULT_HYBRID, width: 16, depth: 2, arDepth: 1, heads: 2, groups: 2, tau: 0.5, advWeight: 0.1 },
    },
    diffusion: { timesteps: 16, betaSchedule: "cosine", betaStart: 0.0001, betaEnd: 0.02 },
    train: {
      steps: 12, batchSize: 4, learningRate: 0.002, lrScheduler: "constant", warmupSteps: 0,
      optimizer: "adamw", weightDecay: 0, emaDecay: 0, gradClip: 0, holdout: 0, valEvery: 0,
      augmentHFlip: false, augmentVFlip: false, seed: 1, previewEvery: 0, previewBatch: 2, previewSteps: 4,
    },
    synthetic: { count: 8, seed: 3, maxShapes: 2 },
    useSynthetic: true, useReal: false, useUploads: false,
  })
  return {
    unet: base("unet"),
    transdiff: base("transdiff"),
    hart: base("hart"),
    hidit: base("hidit"),
    latteflow: base("latteflow"),
    gad: base("gad"),
  }
}
