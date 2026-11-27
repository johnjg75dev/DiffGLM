"use client"

// ============================================================
// DiffusionLab — Web Worker engine bridge
// Owns the real training worker, routes messages into the store,
// and exposes start/pause/stop/sample actions.
// ============================================================

import { useCallback, useEffect, useRef } from "react"
import { toast } from "sonner"
import { useLabStore } from "@/store/lab-store"
import type {
  MainToWorkerMsg,
  WorkerToMainMsg,
  SampleMsg,
} from "@/lib/diffusion/protocol"
import type { LabConfig } from "@/lib/diffusion/types"
import { buildRealDataset, buildUploadDataset } from "@/lib/diffusion/dataset"
import { canvasToDataUrl } from "@/lib/diffusion/render"
import { base64ToArrayBuffer } from "@/lib/diffusion/weight-layout"

let reqIdCounter = 1

export interface RawWeights {
  buffer: ArrayBuffer
  params: number
  trainedSteps: number
  /** JSON signature of the model config these weights were built for. */
  modelKey: string
}

export interface FullWeights extends RawWeights {
  /** packed raw-EMA tensor payload — null when EMA is off or not yet built */
  emaBuffer: ArrayBuffer | null
  /** packed init snapshot for the EMA bias correction — null when EMA absent */
  emaInitBuffer: ArrayBuffer | null
  emaDecay: number
  emaStep: number
}

export function useTrainingEngine() {
  const workerRef = useRef<Worker | null>(null)
  const readyRef = useRef(false)
  const pendingRef = useRef<Array<{ resolve: () => void; reject: (e: Error) => void }>>([])
  const weightsPendingRef = useRef<Map<number, { resolve: (r: RawWeights) => void; reject: (e: Error) => void }>>(new Map())
  const fullWeightsPendingRef = useRef<Map<number, { resolve: (r: FullWeights) => void; reject: (e: Error) => void }>>(new Map())
  const importPendingRef = useRef<((r: { params: number; trainedSteps: number }) => void) | null>(null)
  const store = useLabStore
  const bootWorker = useCallback(() => {
    if (workerRef.current) return workerRef.current
    const worker = new Worker("/workers/diffusion-worker.js")
    workerRef.current = worker
    worker.onmessage = (e: MessageEvent<WorkerToMainMsg>) => {
      const m = e.data
      const s = store.getState()
      switch (m.type) {
        case "ready":
          readyRef.current = true
          pendingRef.current.forEach((p) => p.resolve())
          pendingRef.current = []
          break
        case "benchmark":
          s.setBenchmark({ msPerStep: m.msPerStep, params: m.params, sampleMs: m.sampleMs, running: false })
          break
        case "progress":
          s.pushProgress({
            runId: m.runId,
            step: m.step,
            loss: m.loss,
            emaLoss: m.emaLoss,
            lr: m.lr,
            gradNorm: m.gradNorm,
            msPerStep: m.msPerStep,
            valLoss: m.valLoss,
          })
          break
        case "preview": {
          const prog = s.progression
          const last = prog[prog.length - 1]
          const entry = { step: m.step, url: "" }
          const nextProg =
            !last || m.step > last.step ? [...prog, entry].slice(-40) : prog
          s.setPreview({
            step: m.step,
            grid: m.grid,
            n: m.n,
            c: m.c,
            h: m.h,
            w: m.w,
            traj: m.traj,
            trajPoints: m.trajPoints,
            x0s: m.x0s,
            seconds: m.seconds,
          })
          // fill in the filmstrip thumbnail once canvases render (component handles it)
          if (!last || m.step > last.step) {
            useLabStore.setState({ progression: nextProg })
          }
          break
        }
        case "done":
          s.finishRun({
            runId: m.runId,
            reason: m.reason,
            finalLoss: m.finalLoss,
            valLoss: m.valLoss,
            message: m.message,
          })
          if (m.reason === "diverged") {
            toast.error("Training diverged", {
              description: "Loss hit NaN — lower the learning rate and try again.",
            })
          } else if (m.reason === "completed") {
            toast.success("Training complete", {
              description: `Final loss ${m.finalLoss.toFixed(4)} · ${m.steps.toLocaleString()} steps · ${Math.round(m.seconds)}s`,
            })
          }
          break
        case "samples": {
          s.setSamplingBusy(false)
          if (m.n === 0) {
            toast.error("Sampling failed", { description: "Model or dataset not initialized." })
            break
          }
          s.addGallerySample({
            id: m.reqId,
            grid: m.grid,
            n: m.n,
            c: m.c,
            h: m.h,
            w: m.w,
            nn: m.nn,
            metrics: m.metrics,
            seconds: m.seconds,
            settings: s.evalSettings,
            stepAt: s.engine.step,
            traj: m.traj,
            trajPoints: m.trajPoints,
            x0s: m.x0s,
          })
          break
        }
        case "weights": {
          s.setSamplingBusy(false)
          const pending = weightsPendingRef.current.get(m.reqId)
          if (pending) {
            weightsPendingRef.current.delete(m.reqId)
            pending.resolve({
              buffer: m.buffer,
              params: m.params,
              trainedSteps: m.trainedSteps,
              modelKey: m.modelKey,
            })
            break
          }
          // no pending request (legacy path): download straight away
          downloadWeightsBlob(s.config.experimentName, m.buffer)
          toast.success("Weights exported", {
            description: `${m.params.toLocaleString()} parameters${m.trainedSteps > 0 ? ` · ${m.trainedSteps.toLocaleString()} steps of training` : ""}.`,
          })
          break
        }
        case "weightsFull": {
          const pending = fullWeightsPendingRef.current.get(m.reqId)
          if (pending) {
            fullWeightsPendingRef.current.delete(m.reqId)
            pending.resolve({
              buffer: m.buffer,
              params: m.params,
              trainedSteps: m.trainedSteps,
              modelKey: m.modelKey,
              emaBuffer: m.emaBuffer,
              emaInitBuffer: m.emaInitBuffer,
              emaDecay: m.emaDecay,
              emaStep: m.emaStep,
            })
          }
          break
        }
        case "weightsImported": {
          s.pushEvent(`weights imported · ${m.params.toLocaleString()} params · trained ${m.trainedSteps.toLocaleString()} steps`)
          const resolveImport = importPendingRef.current
          importPendingRef.current = null
          resolveImport?.({ params: m.params, trainedSteps: m.trainedSteps })
          break
        }
        case "log":
          if (m.level === "error") toast.error("Engine error", { description: m.text })
          s.pushEvent(m.text)
          break
      }
    }
    worker.onerror = (e) => {
      toast.error("Worker crashed", { description: String((e as ErrorEvent).message ?? e) })
    }
    return worker
  }, [store])

  useEffect(() => {
    bootWorker()
    return () => {
      workerRef.current?.terminate()
      workerRef.current = null
      readyRef.current = false
    }
  }, [bootWorker])

  const post = useCallback(
    (msg: MainToWorkerMsg, transfer?: Transferable[]) => {
      const worker = bootWorker()
      if (readyRef.current || msg.type === "init") {
        worker.postMessage(msg, (transfer ?? []) as Transferable[])
      } else {
        // queue until worker signals ready
        new Promise<void>((resolve) => {
          pendingRef.current.push({ resolve, reject: () => undefined })
        }).then(() => worker.postMessage(msg, (transfer ?? []) as Transferable[]))
      }
    },
    [bootWorker],
  )

  const runBenchmark = useCallback(
    async (config: LabConfig) => {
      const s = store.getState()
      s.setBenchmark({ running: true })
      post({ type: "benchmark", config })
    },
    [post, store],
  )

  const startTraining = useCallback(
    async (config: LabConfig, uploads: { previewUrl: string }[]) => {
      const s = store.getState()
      s.setPreparing()
      s.pushEvent(`initializing ${config.model.imgSize}×${config.model.imgSize} model…`)
      try {
        // fresh datasets at the current image size
        const size = config.model.imgSize
        if (config.useReal) {
          const res = await buildRealDataset(size)
          if (res) {
            post(
              {
                type: "dataset",
                kind: "real",
                buffer: res.buffer,
                count: res.count,
                channels: 3,
                size,
              },
              [res.buffer],
            )
          }
        } else {
          post({ type: "clearDataset", kind: "real" })
        }
        if (config.useUploads && uploads.length > 0) {
          const res = await buildUploadDataset(
            uploads.map((u) => ({ id: "", name: "", previewUrl: u.previewUrl })),
            size,
          )
          if (res) {
            post(
              {
                type: "dataset",
                kind: "uploads",
                buffer: res.buffer,
                count: res.count,
                channels: 3,
                size,
              },
              [res.buffer],
            )
          }
        } else {
          post({ type: "clearDataset", kind: "uploads" })
        }
        post({ type: "init", config })
        post({ type: "start" })
      } catch (err) {
        s.resetEngine()
        toast.error("Failed to start training", { description: String(err) })
      }
    },
    [post, store],
  )

  const pauseTraining = useCallback(() => {
    store.getState().setPaused(true)
    post({ type: "pause" })
  }, [post, store])

  const resumeTraining = useCallback(() => {
    store.getState().setPaused(false)
    post({ type: "resume" })
  }, [post])

  const stopTraining = useCallback(() => {
    post({ type: "stop" })
  }, [post])

  const requestSampling = useCallback(
    (opts: {
      batch: number
      steps: number
      sampler: "ddim" | "ddpm"
      eta: number
      seed: number
      useEMA: boolean
      wantTraj: boolean
      wantMetrics: boolean
    }) => {
      const s = store.getState()
      s.setSamplingBusy(true)
      const msg: SampleMsg = {
        type: "sample",
        reqId: reqIdCounter++,
        ...opts,
        trajPoints: 6,
      }
      post(msg)
    },
    [post],
  )

  const exportWeightsRaw = useCallback(
    () =>
      new Promise<RawWeights>((resolve, reject) => {
        const reqId = reqIdCounter++
        weightsPendingRef.current.set(reqId, { resolve, reject })
        post({ type: "exportWeights", reqId })
      }),
    [post],
  )

  const exportWeightsFullRaw = useCallback(
    () =>
      new Promise<FullWeights>((resolve, reject) => {
        const reqId = reqIdCounter++
        fullWeightsPendingRef.current.set(reqId, { resolve, reject })
        post({ type: "exportWeightsFull", reqId })
      }),
    [post],
  )

  const exportWeights = useCallback(() => {
    const s = store.getState()
    s.setSamplingBusy(true)
    exportWeightsRaw()
      .then((r) => {
        store.getState().setSamplingBusy(false)
        downloadWeightsBlob(s.config.experimentName, r.buffer)
        toast.success("Weights exported", {
          description: `${r.params.toLocaleString()} parameters${r.trainedSteps > 0 ? ` · ${r.trainedSteps.toLocaleString()} steps of training` : ""}.`,
        })
      })
      .catch((err: unknown) => {
        store.getState().setSamplingBusy(false)
        toast.error("Weight export failed", { description: String(err) })
      })
  }, [exportWeightsRaw, store])

  /* Restore an archived run: rebuild the exact design, load the trained
   * weights, reassemble the datasets and leave the engine ready to
   * RESUME training or run inference immediately. */
  const restoreRun = useCallback(
    async (experiment: {
      name: string
      config: LabConfig
      weightsB64: string | null
      uploadsB64: string | null
    }) => {
      const s = store.getState()
      const cfg = experiment.config
      s.resetEngine()
      s.loadConfig(cfg)
      s.pushEvent(`restoring “${experiment.name}”…`)
      try {
        const size = cfg.model.imgSize
        if (cfg.useReal) {
          const res = await buildRealDataset(size)
          if (res) {
            post({ type: "dataset", kind: "real", buffer: res.buffer, count: res.count, channels: 3, size }, [res.buffer])
          }
        } else {
          post({ type: "clearDataset", kind: "real" })
        }
        if (cfg.useUploads && experiment.uploadsB64) {
          const buf = base64ToArrayBuffer(experiment.uploadsB64)
          const f32 = new Float32Array(buf)
          const count = f32.length / (3 * size * size)
          if (Number.isInteger(count) && count > 0) {
            const copy = buf.slice(0)
            post({ type: "dataset", kind: "uploads", buffer: copy, count, channels: 3, size }, [copy])
          }
        } else {
          post({ type: "clearDataset", kind: "uploads" })
        }
        post({ type: "init", config: cfg })
        let trainedSteps = 0
        if (experiment.weightsB64) {
          const buf = base64ToArrayBuffer(experiment.weightsB64)
          const copy = buf.slice(0)
          trainedSteps = await new Promise<{ params: number; trainedSteps: number }>((resolve, reject) => {
            importPendingRef.current = resolve
            post({ type: "importWeights", buffer: copy }, [copy])
            setTimeout(() => {
              if (importPendingRef.current === resolve) {
                importPendingRef.current = null
                reject(new Error("weight import timed out"))
              }
            }, 10000)
          }).then((r) => r.trainedSteps)
        }
        post({ type: "prepare" })
        store.getState().markRestored({ step: trainedSteps, totalSteps: cfg.train.steps, fromName: experiment.name })
        toast.success("Run restored", {
          description: `“${experiment.name}” · ${trainedSteps.toLocaleString()} trained steps · resume training in Train or sample in Evaluate.`,
        })
      } catch (err) {
        store.getState().resetEngine()
        toast.error("Restore failed", { description: String(err) })
      }
    },
    [post, store],
  )

  /* Continue a restored run: optionally extend the step budget, then start
   * training from the restored weights (no re-init — weights survive). */
  const continueTraining = useCallback(
    (addSteps: number | null) => {
      const s = store.getState()
      const cfgNow = s.config
      if (addSteps && addSteps > 0) {
        const newTotal = s.engine.step + addSteps
        s.setTrain({ steps: newTotal })
        post({ type: "setSteps", steps: newTotal })
      }
      post({ type: "start" })
    },
    [post],
  )

  return { startTraining, pauseTraining, resumeTraining, stopTraining, requestSampling, exportWeights, exportWeightsRaw, exportWeightsFullRaw, runBenchmark, restoreRun, continueTraining }
}

function downloadWeightsBlob(experimentName: string, buffer: ArrayBuffer) {
  const url = URL.createObjectURL(new Blob([buffer], { type: "application/octet-stream" }))
  const s = useLabStore.getState()
  s.setWeightsBlobUrl(url)
  const a = document.createElement("a")
  a.href = url
  a.download = `${experimentName || "model"}-weights.bin`
  document.body.appendChild(a)
  a.click()
  a.remove()
}
