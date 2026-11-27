"use client"

// ============================================================
// DiffusionLab — global lab state (Zustand)
// Real training runs inside public/workers/diffusion-worker.js;
// this store mirrors worker messages for the UI.
// ============================================================

import { create } from "zustand"
import {
  type LabConfig,
  type ModelConfig,
  type DiffusionConfig,
  type TrainConfig,
  type SyntheticConfig,
  DEFAULT_CONFIG,
  applyPresetConfig,
} from "@/lib/diffusion/types"
import type { SamplerId } from "@/lib/diffusion/protocol"
import type { UploadedImage } from "@/lib/diffusion/dataset"

export type TrainingStatus =
  | "idle"
  | "preparing"
  | "running"
  | "paused"
  | "restored"
  | "completed"
  | "failed"

export interface TrainPoint {
  step: number
  loss: number
  ema: number
  gradNorm: number
  lr: number
  val: number | null
}

export interface EngineState {
  status: TrainingStatus
  runId: number
  step: number
  totalSteps: number
  points: TrainPoint[]
  events: string[]
  elapsedSec: number
  msPerStep: number
  etaSec: number
  crashReason: string | null
  finalLoss: number | null
  valLoss: number | null
  diverged: boolean
  lastPreviewStep: number
  savedId: string | null
  /** name of the archived run the engine was restored from */
  restoredFrom: string | null
}

export interface PreviewState {
  step: number
  grid: Float32Array
  n: number
  c: number
  h: number
  w: number
  traj: Float32Array | null
  trajPoints: number
  x0s: Float32Array | null
  seconds: number
}

export interface ProgressionEntry {
  step: number
  url: string
}

export interface EvalSettings {
  sampler: SamplerId
  steps: number
  eta: number
  batch: number
  seed: number
  useEMA: boolean
}

export interface GallerySample {
  id: number
  grid: Float32Array
  n: number
  c: number
  h: number
  w: number
  nn: Float32Array | null
  metrics: {
    pixelFrechet: number
    diversity: number
    valLoss: number | null
    datasetCount: number
    generated: number
  } | null
  seconds: number
  settings: EvalSettings
  stepAt: number
  traj: Float32Array | null
  trajPoints: number
  x0s: Float32Array | null
}

export interface BenchmarkState {
  msPerStep: number | null
  params: number | null
  sampleMs: number | null
  running: boolean
}

interface LabStore {
  config: LabConfig
  uploads: UploadedImage[]
  realCount: number

  setExperimentName: (name: string) => void
  applyPreset: (presetId: string) => void
  setModel: (patch: Partial<ModelConfig>) => void
  setDiffusion: (patch: Partial<DiffusionConfig>) => void
  setTrain: (patch: Partial<TrainConfig>) => void
  setSynthetic: (patch: Partial<SyntheticConfig>) => void
  setUseReal: (v: boolean) => void
  setUseSynthetic: (v: boolean) => void
  setUseUploads: (v: boolean) => void
  addUploads: (imgs: UploadedImage[]) => void
  removeUpload: (id: string) => void
  setRealCount: (n: number) => void
  loadConfig: (cfg: LabConfig) => void

  engine: EngineState
  benchmark: BenchmarkState
  preview: PreviewState | null
  progression: ProgressionEntry[]
  gallery: GallerySample[]
  evalSettings: EvalSettings
  samplingBusy: boolean
  weightsBlobUrl: string | null

  // engine actions (called by the worker hook)
  setPreparing: () => void
  setBenchmark: (b: Partial<BenchmarkState>) => void
  pushProgress: (p: {
    runId: number
    step: number
    loss: number
    emaLoss: number
    lr: number
    gradNorm: number
    msPerStep: number
    valLoss: number | null
  }) => void
  setPreview: (p: PreviewState) => void
  finishRun: (p: {
    runId: number
    reason: "completed" | "diverged" | "stopped"
    finalLoss: number
    valLoss: number | null
    message?: string
  }) => void
  resetEngine: () => void
  pushEvent: (text: string) => void
  setPaused: (paused: boolean) => void
  markRestored: (p: { step: number; totalSteps: number; fromName: string }) => void
  addGallerySample: (s: GallerySample) => void
  setSamplingBusy: (v: boolean) => void
  setEvalSettings: (patch: Partial<EvalSettings>) => void
  setWeightsBlobUrl: (url: string | null) => void
  markSaved: (id: string) => void
}

const initialEngine: EngineState = {
  status: "idle",
  runId: 0,
  step: 0,
  totalSteps: 0,
  points: [],
  events: [],
  elapsedSec: 0,
  msPerStep: 0,
  etaSec: Infinity,
  crashReason: null,
  finalLoss: null,
  valLoss: null,
  diverged: false,
  lastPreviewStep: 0,
  savedId: null,
  restoredFrom: null,
}

const initialBenchmark: BenchmarkState = { msPerStep: null, params: null, sampleMs: null, running: false }

export const useLabStore = create<LabStore>((set, get) => ({
  config: DEFAULT_CONFIG,
  uploads: [],
  realCount: 16,

  setExperimentName: (name) => set((s) => ({ config: { ...s.config, experimentName: name } })),

  applyPreset: (presetId) => set((s) => ({ config: applyPresetConfig(presetId, s.config) })),

  setModel: (patch) =>
    set((s) => ({
      config: {
        ...s.config,
        presetId: "custom",
        model: { ...s.config.model, ...patch },
      },
    })),

  setDiffusion: (patch) =>
    set((s) => ({
      config: { ...s.config, presetId: "custom", diffusion: { ...s.config.diffusion, ...patch } },
    })),

  setTrain: (patch) =>
    set((s) => ({
      config: { ...s.config, presetId: "custom", train: { ...s.config.train, ...patch } },
    })),

  setSynthetic: (patch) =>
    set((s) => ({
      config: { ...s.config, presetId: "custom", synthetic: { ...s.config.synthetic, ...patch } },
    })),

  setUseReal: (v) => set((s) => ({ config: { ...s.config, useReal: v } })),
  setUseSynthetic: (v) => set((s) => ({ config: { ...s.config, useSynthetic: v } })),
  setUseUploads: (v) => set((s) => ({ config: { ...s.config, useUploads: v } })),

  addUploads: (imgs) => set((s) => ({ uploads: [...s.uploads, ...imgs] })),
  removeUpload: (id) => set((s) => ({ uploads: s.uploads.filter((u) => u.id !== id) })),
  setRealCount: (n) => set({ realCount: n }),

  loadConfig: (cfg) =>
    set({
      config: cfg,
      engine: { ...initialEngine },
      preview: null,
      progression: [],
      gallery: [],
    }),

  engine: initialEngine,
  benchmark: initialBenchmark,
  preview: null,
  progression: [],
  gallery: [],
  evalSettings: { sampler: "ddim", steps: 30, eta: 0, batch: 16, seed: 1234, useEMA: true },
  samplingBusy: false,
  weightsBlobUrl: null,

  setPreparing: () =>
    set({
      engine: { ...initialEngine, status: "preparing", totalSteps: get().config.train.steps },
    }),

  setBenchmark: (b) => set((s) => ({ benchmark: { ...s.benchmark, ...b } })),

  pushProgress: (p) =>
    set((s) => {
      const total = s.config.train.steps
      const points =
        s.engine.points.length > 2400
          ? s.engine.points.filter((_, i) => i % 2 === 0)
          : s.engine.points
      const last = points[points.length - 1]
      if (last && last.step === p.step) return s
      const next: TrainPoint[] = [
        ...points,
        {
          step: p.step,
          loss: p.loss,
          ema: p.emaLoss,
          gradNorm: p.gradNorm,
          lr: p.lr,
          val: p.valLoss,
        },
      ]
      const elapsed = (p.msPerStep * p.step) / 1000
      const eta = p.msPerStep > 0 ? (p.msPerStep * (total - p.step)) / 1000 : Infinity
      return {
        engine: {
          ...s.engine,
          // keep "paused" sticky: an in-flight progress message posted before
          // the pause must not flip the UI back to "running"
          status: s.engine.status === "paused" ? "paused" : "running",
          runId: p.runId,
          step: p.step,
          totalSteps: total,
          points: next,
          msPerStep: p.msPerStep,
          elapsedSec: elapsed,
          etaSec: eta,
          valLoss: p.valLoss,
        },
      }
    }),

  setPreview: (p) =>
    set((s) => ({
      preview: p,
      engine: { ...s.engine, lastPreviewStep: p.step },
      progression:
        p.step === 0 || s.progression.length === 0 || p.step - s.progression[s.progression.length - 1].step >= 1
          ? [...s.progression, { step: p.step, url: "" }].slice(-40)
          : s.progression,
    })),

  finishRun: (p) =>
    set((s) => ({
      engine: {
        ...s.engine,
        status: p.reason === "diverged" ? "failed" : p.reason === "stopped" ? "idle" : "completed",
        finalLoss: p.finalLoss,
        valLoss: p.valLoss,
        crashReason: p.message ?? null,
        diverged: p.reason === "diverged",
        etaSec: 0,
      },
    })),

  resetEngine: () =>
    set({
      engine: { ...initialEngine },
      preview: null,
      progression: [],
    }),

  pushEvent: (text) =>
    set((s) => ({ engine: { ...s.engine, events: [...s.engine.events, text].slice(-120) } })),

  setPaused: (paused) =>
    set((s) => ({
      engine: { ...s.engine, status: paused ? "paused" : "running" },
    })),

  markRestored: ({ step, totalSteps, fromName }) =>
    set((s) => ({
      engine: {
        ...initialEngine,
        status: "restored",
        step,
        totalSteps,
        restoredFrom: fromName,
      },
    })),

  addGallerySample: (sample) => set((s) => ({ gallery: [sample, ...s.gallery].slice(0, 12) })),
  setSamplingBusy: (v) => set({ samplingBusy: v }),
  setEvalSettings: (patch) => set((s) => ({ evalSettings: { ...s.evalSettings, ...patch } })),
  setWeightsBlobUrl: (url) => set({ weightsBlobUrl: url }),
  markSaved: (id) => set((s) => ({ engine: { ...s.engine, savedId: id } })),
}))

/** Is a trained model available for evaluation? */
export function selectModelReady(s: LabStore): boolean {
  return (
    (s.engine.status === "completed" ||
      s.engine.status === "failed" ||
      s.engine.status === "paused" ||
      s.engine.status === "restored") &&
    s.engine.step > 0
  )
}
