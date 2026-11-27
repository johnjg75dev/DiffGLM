// ============================================================
// DiffusionLab — main thread ↔ worker message protocol
// The worker (public/workers/diffusion-worker.js) owns the real
// weights and runs the actual training/sampling math.
// ============================================================

import type { LabConfig } from "./types"

export type SamplerId = "ddim" | "ddpm"

// ---- main → worker ----

export interface InitMsg {
  type: "init"
  config: LabConfig
}
export interface DatasetMsg {
  type: "dataset"
  kind: "real" | "uploads"
  buffer: ArrayBuffer // NCHW float32, range [-1, 1]
  count: number
  channels: number
  size: number
}
export interface ClearDatasetMsg {
  type: "clearDataset"
  kind: "real" | "uploads"
}
export interface BenchmarkMsg {
  type: "benchmark"
  config: LabConfig
}
export interface StartMsg {
  type: "start"
}
export interface SetStepsMsg {
  type: "setSteps"
  /** new total step budget (>= 1) — extends a restored run */
  steps: number
}
export interface PauseMsg {
  type: "pause"
}
export interface ResumeMsg {
  type: "resume"
}
export interface StopMsg {
  type: "stop"
}
export interface SampleMsg {
  type: "sample"
  reqId: number
  batch: number
  steps: number
  sampler: SamplerId
  eta: number
  seed: number
  useEMA: boolean
  wantTraj: boolean
  trajPoints: number
  wantMetrics: boolean
}
export interface ExportWeightsMsg {
  type: "exportWeights"
  reqId: number
}
export interface ExportWeightsFullMsg {
  type: "exportWeightsFull"
  reqId: number
}
export interface PrepareMsg {
  type: "prepare"
}
export interface ImportWeightsMsg {
  type: "importWeights"
  /** Packed buffer produced by exportWeights (header + aligned float32 payload). */
  buffer: ArrayBuffer
}

export type MainToWorkerMsg =
  | InitMsg
  | DatasetMsg
  | ClearDatasetMsg
  | BenchmarkMsg
  | StartMsg
  | SetStepsMsg
  | PauseMsg
  | ResumeMsg
  | StopMsg
  | SampleMsg
  | ExportWeightsMsg
  | ExportWeightsFullMsg
  | PrepareMsg
  | ImportWeightsMsg

// ---- worker → main ----

export interface ReadyMsg {
  type: "ready"
}
export interface BenchmarkResultMsg {
  type: "benchmark"
  reqKey: string
  msPerStep: number
  params: number
  sampleMs: number
}
export interface ProgressMsg {
  type: "progress"
  runId: number
  step: number
  loss: number
  emaLoss: number
  lr: number
  gradNorm: number
  msPerStep: number
  valLoss: number | null
  weightNorm: number
  epoch: number
}
export interface PreviewMsg {
  type: "preview"
  runId: number
  step: number
  grid: Float32Array // previewBatch * C * H * W
  n: number
  c: number
  h: number
  w: number
  traj: Float32Array | null // trajPoints * C * H * W (sample 0)
  trajPoints: number
  x0s: Float32Array | null // trajPoints * C * H * W (sample 0, model's x0 estimate)
  seconds: number
}
export interface DoneMsg {
  type: "done"
  runId: number
  steps: number
  finalLoss: number
  valLoss: number | null
  seconds: number
  params: number
  reason: "completed" | "diverged" | "stopped"
  message?: string
}
export interface SampleResultMsg {
  type: "samples"
  reqId: number
  grid: Float32Array
  n: number
  c: number
  h: number
  w: number
  traj: Float32Array | null
  trajPoints: number
  x0s: Float32Array | null
  seconds: number
  metrics: {
    pixelFrechet: number
    diversity: number
    valLoss: number | null
    datasetCount: number
    generated: number
  } | null
  nn: Float32Array | null // n * C * H * W nearest dataset neighbours
}
export interface WeightsExportMsg {
  type: "weights"
  reqId: number
  buffer: ArrayBuffer
  params: number
  trainedSteps: number
  /** JSON signature of the model config these weights were built for. */
  modelKey: string
}
export interface WeightsFullExportMsg {
  type: "weightsFull"
  reqId: number
  buffer: ArrayBuffer
  params: number
  trainedSteps: number
  modelKey: string
  /** raw EMA tensors (packed like buffer) — null when EMA is off/absent */
  emaBuffer: ArrayBuffer | null
  /** init snapshot for the sampler's EMA bias correction — null when EMA absent */
  emaInitBuffer: ArrayBuffer | null
  emaDecay: number
  emaStep: number
}
export interface PreparedMsg {
  type: "prepared"
  count: number
}
export interface WeightsImportedMsg {
  type: "weightsImported"
  params: number
  trainedSteps: number
}
export interface LogMsg {
  type: "log"
  level: "info" | "warn" | "error"
  text: string
}

export type WorkerToMainMsg =
  | ReadyMsg
  | BenchmarkResultMsg
  | ProgressMsg
  | PreviewMsg
  | DoneMsg
  | SampleResultMsg
  | WeightsExportMsg
  | WeightsFullExportMsg
  | PreparedMsg
  | WeightsImportedMsg
  | LogMsg
