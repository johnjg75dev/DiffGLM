"use client"

// ============================================================
// DiffusionLab — neural network laboratory
// Design → Train → Evaluate your own diffusion model.
// Real weights, real backprop, real sampling — all on your CPU.
// ============================================================

import { useEffect, useState } from "react"
import { Tabs, TabsContent } from "@/components/ui/tabs"
import { LabHeader } from "@/components/lab/header"
import { DesignStudio } from "@/components/lab/design-studio"
import { TrainingConsole } from "@/components/lab/training-console"
import { EvaluationPlayground } from "@/components/lab/evaluation-playground"
import { ArchivePanel } from "@/components/lab/archive-panel"
import { useTrainingEngine } from "@/hooks/use-training-engine"
import { useLabStore } from "@/store/lab-store"
import { buildUploadDataset } from "@/lib/diffusion/dataset"

function arrayBufferToBase64(buf: ArrayBuffer): string {
  const bytes = new Uint8Array(buf)
  let bin = ""
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i])
  return btoa(bin)
}

export default function Page() {
  const [tab, setTab] = useState<string>("design")

  // engine lives here so training continues while browsing other tabs
  const engine = useTrainingEngine()

  // expose engine actions for components that trigger them
  useEffect(() => {
    ;(window as unknown as { __labEngine?: object }).__labEngine = {
      startTraining: engine.startTraining,
      pauseTraining: engine.pauseTraining,
      resumeTraining: engine.resumeTraining,
      stopTraining: engine.stopTraining,
      requestSampling: engine.requestSampling,
      exportWeights: engine.exportWeights,
      exportWeightsRaw: engine.exportWeightsRaw,
      exportWeightsFullRaw: engine.exportWeightsFullRaw,
      runBenchmark: engine.runBenchmark,
      restoreRun: engine.restoreRun,
      continueTraining: engine.continueTraining,
    }
  }, [engine])

  // auto-archive completed runs — with their trained weights and upload
  // dataset so any archived run can be fully restored and resumed
  const status = useLabStore((s) => s.engine.status)
  const savedId = useLabStore((s) => s.engine.savedId)
  useEffect(() => {
    if (status !== "completed" && status !== "failed") return
    if (savedId) return
    let cancelled = false
    ;(async () => {
      const st = useLabStore.getState()
      const params = st.benchmark.params ?? 0
      const quality = st.engine.finalLoss !== null ? 1 / (1 + st.engine.finalLoss * 5) : 0.1
      const metrics = JSON.stringify({
        valLoss: st.engine.valLoss,
        finalLoss: st.engine.finalLoss,
        diverged: st.engine.diverged,
      })
      // trained weights (packed engine format) — only when they match the
      // current design so a restore always rebuilds the exact architecture
      let weightsB64: string | null = null
      try {
        const raw = await engine.exportWeightsRaw()
        if (raw && raw.trainedSteps > 0 && raw.modelKey === JSON.stringify(st.config.model)) {
          weightsB64 = arrayBufferToBase64(raw.buffer)
        }
      } catch {
        weightsB64 = null
      }
      // uploads dataset — required to resume a run that learned user images
      let uploadsB64: string | null = null
      if (st.config.useUploads && st.uploads.length > 0) {
        try {
          const u = await buildUploadDataset(
            st.uploads.map((up) => ({ id: up.id, name: up.name, previewUrl: up.previewUrl })),
            st.config.model.imgSize,
          )
          if (u) uploadsB64 = arrayBufferToBase64(u.buffer)
        } catch {
          uploadsB64 = null
        }
      }
      if (cancelled) return
      await fetch("/api/experiments", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: st.config.experimentName || "unnamed-run",
          status: status === "completed" ? "completed" : "diverged",
          config: JSON.stringify(st.config),
          metrics,
          qualityScore: Math.min(1, Math.max(0, quality)),
          finalLoss: st.engine.finalLoss,
          steps: st.engine.step,
          simSeconds: Math.round(st.engine.elapsedSec),
          paramsTotal: params,
          weightsB64,
          uploadsB64,
        }),
      })
        .then((r) => (r.ok ? r.json() : Promise.reject(new Error("save failed"))))
        .then((d) => {
          useLabStore.getState().markSaved(d.experiment.id)
        })
        .catch(() => {
          // archived silently in background; don't nag the user
        })
    })()
    return () => {
      cancelled = true
    }
  }, [status, savedId])

  const handleGoToTrain = () => {
    const st = useLabStore.getState()
    // starting from Design always launches a fresh run with the current config
    if (st.engine.status !== "running" && st.engine.status !== "preparing") {
      engine.startTraining(st.config, st.uploads.map((u) => ({ previewUrl: u.previewUrl })))
    }
    setTab("train")
  }

  return (
    <div className="flex min-h-screen flex-col bg-lab-grid">
      <LabHeader tab={tab} onTabChange={setTab} />

      <main className="mx-auto w-full max-w-[1600px] flex-1 px-4 py-6 sm:px-6" data-testid="lab-main">
        <Tabs value={tab} onValueChange={setTab} className="mt-2">
          <TabsContent value="design" className="mt-0" data-testid="tab-design">
            <DesignStudio onGoToTrain={handleGoToTrain} />
          </TabsContent>
          <TabsContent value="train" className="mt-0" data-testid="tab-train">
            <TrainingConsole
              onGoToEvaluate={() => setTab("evaluate")}
              engine={engine}
            />
          </TabsContent>
          <TabsContent value="evaluate" className="mt-0" data-testid="tab-evaluate">
            <EvaluationPlayground
              onGoToTrain={() => setTab("train")}
              engine={engine}
            />
          </TabsContent>
          <TabsContent value="archive" className="mt-0" data-testid="tab-archive">
            <ArchivePanel
              onGoToTrain={() => setTab("train")}
              onGoToEvaluate={() => setTab("evaluate")}
            />
          </TabsContent>
        </Tabs>
      </main>

      <footer className="mt-auto border-t border-border/60 bg-card/40 pb-[env(safe-area-inset-bottom)] backdrop-blur-sm">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-x-6 gap-y-1 px-4 py-3 sm:px-6">
          <p className="text-[11px] text-muted-foreground">
            DiffusionLab — design, train and evaluate your own diffusion model, parameter by parameter.
          </p>
          <p className="font-mono text-[10px] text-muted-foreground">
            6 architectures · real weights trained in a Web Worker on your CPU · no GPU required
          </p>
        </div>
      </footer>
    </div>
  )
}
