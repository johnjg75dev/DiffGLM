"use client"

// ============================================================
// DiffusionLab — Training Console
// Real-time controls, loss curves, live preview grid (fixed seed),
// training progression filmstrip, and the denoising trajectory
// showing what happens inside the model.
// ============================================================

import { useEffect, useMemo, useRef, useState } from "react"
import { toast } from "sonner"
import { Activity, Eye, Gauge, Layers, Pause, Play, Rewind, RotateCcw, Square, Telescope } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Progress } from "@/components/ui/progress"
import { SectionCard, StatTile } from "@/components/lab/primitives"
import { LossChart, GradNormChart, LrChart } from "@/components/lab/training-charts"
import { SampleGrid, SampleStrip } from "@/components/lab/sample-card"
import { useLabStore } from "@/store/lab-store"
import { fmtTime, fmtParams } from "@/lib/diffusion/types"
import type { LabConfig } from "@/lib/diffusion/types"

export function TrainingConsole({
  onGoToEvaluate,
  engine,
}: {
  onGoToEvaluate: () => void
  engine: {
    startTraining: (c: LabConfig, uploads: { previewUrl: string }[]) => void
    pauseTraining: () => void
    resumeTraining: () => void
    stopTraining: () => void
    continueTraining?: (addSteps: number | null) => void
  }
}) {
  const config = useLabStore((s) => s.config)
  const uploads = useLabStore((s) => s.uploads)
  const st = useLabStore((s) => s.engine)
  const preview = useLabStore((s) => s.preview)
  const progression = useLabStore((s) => s.progression)
  const benchmark = useLabStore((s) => s.benchmark)

  const started = st.status !== "idle"
  const running = st.status === "running"
  const restored = st.status === "restored"
  const lastLoss = st.points.length > 0 ? st.points[st.points.length - 1] : null
  const [extendSteps, setExtendSteps] = useState(300)

  const handleStart = () => {
    if (st.status === "paused") {
      engine.resumeTraining()
      return
    }
    engine.startTraining(config, uploads.map((u) => ({ previewUrl: u.previewUrl })))
  }

  const handleContinue = (addSteps: number | null) => {
    if (!engine.continueTraining) {
      toast.error("Engine not ready")
      return
    }
    engine.continueTraining(addSteps)
    toast.success(addSteps ? `Continuing for ${addSteps} more steps` : "Resuming training", {
      description: addSteps
        ? `Step budget extended to ${(st.step + addSteps).toLocaleString()} — training continues from the restored weights.`
        : `Training continues from step ${st.step.toLocaleString()} to ${st.totalSteps.toLocaleString()}.`,
    })
  }

  const shape = useMemo(
    () => ({ c: config.model.channels, h: config.model.imgSize, w: config.model.imgSize }),
    [config.model.channels, config.model.imgSize],
  )

  const estMinutes =
    benchmark.msPerStep !== null ? (benchmark.msPerStep * config.train.steps) / 60000 : null

  return (
    <div className="space-y-4 pb-8">
      {/* restored-run banner */}
      {restored && (
        <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/5 p-4" data-testid="restored-banner">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="space-y-0.5">
              <div className="flex items-center gap-2 text-sm font-semibold">
                <RotateCcw className="size-4 text-emerald-400" aria-hidden />
                Restored &ldquo;{st.restoredFrom ?? "archived run"}&rdquo;
              </div>
              <p className="text-[11px] leading-relaxed text-muted-foreground">
                All training parameters are back in Design, and the engine holds the trained weights ·{" "}
                step <span className="font-mono text-foreground">{st.step.toLocaleString()}</span> of{" "}
                <span className="font-mono text-foreground">{st.totalSteps.toLocaleString()}</span>. Resume training below or
                generate images in Evaluate.
              </p>
            </div>
            <Button onClick={onGoToEvaluate} variant="outline" size="sm" className="gap-1.5">
              <Telescope className="size-3.5" aria-hidden /> Run inference
            </Button>
          </div>
          <div className="mt-3 flex flex-wrap items-center gap-2">
            {st.step < st.totalSteps ? (
              <Button
                onClick={() => handleContinue(null)}
                size="sm"
                className="gap-1.5 bg-emerald-600 font-semibold text-white hover:bg-emerald-500"
                data-testid="continue-training"
              >
                <Play className="size-3.5" aria-hidden /> Resume to step {st.totalSteps.toLocaleString()}
              </Button>
            ) : (
              <span className="rounded-md border border-border/60 bg-background/40 px-2 py-1 text-[10px] text-muted-foreground">
                this run already reached its step budget — extend it to keep training
              </span>
            )}
            <div className="flex items-center gap-1.5">
              {[100, 300, 1000].map((n) => (
                <Button
                  key={n}
                  onClick={() => setExtendSteps(n)}
                  variant={extendSteps === n ? "default" : "outline"}
                  size="sm"
                  className="h-7 px-2.5 text-[11px]"
                  aria-pressed={extendSteps === n}
                >
                  +{n}
                </Button>
              ))}
              <Button
                onClick={() => handleContinue(extendSteps)}
                variant="outline"
                size="sm"
                className="h-7 gap-1.5 text-[11px]"
                data-testid="extend-training"
              >
                <Play className="size-3" aria-hidden /> Continue for {extendSteps} more
              </Button>
            </div>
          </div>
        </div>
      )}

      {/* control bar */}
      <div className="sticky top-[104px] z-30 rounded-xl border border-border/60 bg-card/85 p-3 backdrop-blur-md sm:p-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2">
            {st.status === "running" ? (
              <Button onClick={engine.pauseTraining} variant="outline" size="sm" className="gap-1.5" data-testid="pause-training">
                <Pause className="size-3.5" aria-hidden /> Pause
              </Button>
            ) : (
              <Button
                onClick={handleStart}
                size="sm"
                className="gap-1.5 bg-emerald-600 font-semibold text-white hover:bg-emerald-500"
                data-testid="start-training"
              >
                <Play className="size-3.5" aria-hidden />
                {st.status === "paused" ? "Resume" : st.status === "restored" ? "Restart (fresh)" : started ? "Restart" : "Train"}
              </Button>
            )}
            {started && (
              <Button
                onClick={() => {
                  engine.stopTraining()
                  toast.info("Training stopped", { description: "The current weights are kept for sampling." })
                }}
                variant="outline"
                size="sm"
                className="gap-1.5"
                data-testid="stop-training"
              >
                <Square className="size-3.5" aria-hidden /> Stop
              </Button>
            )}
            {st.status === "completed" && (
              <Button onClick={onGoToEvaluate} size="sm" className="gap-1.5" data-testid="to-evaluate">
                <Telescope className="size-3.5" aria-hidden /> Evaluate
              </Button>
            )}
          </div>

          <div className="flex flex-1 flex-wrap items-center gap-x-4 gap-y-1 font-mono text-[11px] text-muted-foreground">
            <span className="flex items-center gap-1.5">
              {running && <span className="size-1.5 animate-pulse rounded-full bg-emerald-400" aria-hidden />}
              <span className="text-foreground">{st.status}</span>
            </span>
            {started && (
              <>
                <span>
                  step <span className="text-foreground">{st.step.toLocaleString()}</span>/{st.totalSteps.toLocaleString()}
                </span>
                <span>
                  loss <span className="text-emerald-400">{lastLoss ? lastLoss.ema.toFixed(4) : "—"}</span>
                </span>
                {lastLoss?.val != null && (
                  <span>
                    val <span className="text-amber-400">{lastLoss.val.toFixed(4)}</span>
                  </span>
                )}
                <span>
                  {st.msPerStep.toFixed(0)} ms/step
                </span>
                {running && isFinite(st.etaSec) && <span>ETA {fmtTime(st.etaSec)}</span>}
              </>
            )}
            {!started && estMinutes !== null && (
              <span>
                est. <span className="text-foreground">{fmtTime(estMinutes * 60)}</span> on this device
              </span>
            )}
          </div>

          {st.status === "failed" && (
            <span className="rounded-md border border-rose-500/40 bg-rose-500/10 px-2 py-1 text-[10px] text-rose-300">
              diverged — lower the learning rate
            </span>
          )}
        </div>
        {started && (
          <Progress
            value={(st.step / Math.max(1, st.totalSteps)) * 100}
            className="mt-3 h-1.5"
            data-testid="training-progress"
          />
        )}
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        {/* live preview */}
        <SectionCard
          title="What the model draws now"
          icon={Eye}
          right={
            preview ? (
              <span className="font-mono text-[10px] text-muted-foreground">
                step {preview.step.toLocaleString()} · {preview.seconds.toFixed(1)}s · fixed seed
              </span>
            ) : undefined
          }
        >
          <SampleGrid
            tensor={preview?.grid ?? null}
            n={preview?.n ?? config.train.previewBatch}
            shape={preview ? { c: preview.c, h: preview.h, w: preview.w } : shape}
            label="training previews appear here every N steps — watch the same noise turn into images"
          />
          <p className="mt-2 text-[10px] leading-relaxed text-muted-foreground">
            Same starting noise every preview — the only thing changing is the weights. This is the model&apos;s
            current idea of the dataset.
          </p>
        </SectionCard>

        {/* loss charts */}
        <SectionCard title="Optimization" icon={Activity}>
          <LossChart points={st.points} />
          <div className="mt-3 grid grid-cols-2 gap-3">
            <div>
              <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                Gradient norm
              </div>
              <GradNormChart points={st.points} />
            </div>
            <div>
              <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                Learning rate
              </div>
              <LrChart points={st.points} />
            </div>
          </div>
        </SectionCard>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        {/* trajectory / internals */}
        <SectionCard title="Inside the sampler" icon={Gauge}>
          <div className="space-y-4">
            <div>
              <div className="mb-1.5 flex items-center justify-between">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                  Denoising trajectory (xₜ → x₀)
                </span>
                <span className="font-mono text-[9px] text-muted-foreground">sample 1</span>
              </div>
              <SampleStrip
                tensor={preview?.traj ?? null}
                points={preview?.trajPoints ?? 0}
                shape={preview ? { c: preview.c, h: preview.h, w: preview.w } : shape}
                label="the sampler walks from pure noise to an image"
              />
            </div>
            <div>
              <div className="mb-1.5 flex items-center justify-between">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                  Model&apos;s x₀ estimate at each step
                </span>
                <span className="font-mono text-[9px] text-muted-foreground">the denoising prediction</span>
              </div>
              <SampleStrip
                tensor={preview?.x0s ?? null}
                points={preview?.trajPoints ?? 0}
                shape={preview ? { c: preview.c, h: preview.h, w: preview.w } : shape}
                label="what the model believes the clean image looks like at every step"
              />
            </div>
          </div>
        </SectionCard>

        {/* stats + progression */}
        <SectionCard title="Run statistics" icon={Layers}>
          <div className="space-y-4">
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
              <StatTile
                label="Final loss"
                value={st.finalLoss !== null ? st.finalLoss.toFixed(4) : lastLoss ? lastLoss.ema.toFixed(4) : "—"}
                sub="EMA of ε-prediction MSE"
                tone="good"
              />
              <StatTile
                label="Validation"
                value={st.valLoss !== null ? st.valLoss.toFixed(4) : lastLoss?.val != null ? lastLoss.val.toFixed(4) : "—"}
                sub="held-out images"
                tone={st.valLoss !== null && st.finalLoss !== null && st.valLoss > st.finalLoss * 1.35 ? "warn" : "default"}
              />
              <StatTile
                label="Elapsed"
                value={started ? fmtTime(st.elapsedSec) : "—"}
                sub={started ? `${st.step.toLocaleString()} real steps` : "not started"}
              />
            </div>
            <div>
              <div className="mb-2 flex items-center justify-between">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                  Training progression
                </span>
                <span className="font-mono text-[9px] text-muted-foreground">
                  {progression.length > 0 ? `step ${progression[progression.length - 1].step.toLocaleString()}` : "—"}
                </span>
              </div>
              <ProgressionStrip />
            </div>
            {st.events.length > 0 && (
              <div className="max-h-32 overflow-y-auto rounded-lg border border-border/60 bg-background/40 p-2 font-mono text-[10px] leading-relaxed text-muted-foreground">
                {st.events.slice(-10).reverse().map((e, i) => (
                  <div key={i} className="truncate">
                    <span className="text-emerald-500/70">›</span> {e}
                  </div>
                ))}
              </div>
            )}
          </div>
        </SectionCard>
      </div>
    </div>
  )
}

function ProgressionStrip() {
  const progression = useLabStore((s) => s.progression)
  const preview = useLabStore((s) => s.preview)
  const containerRef = useRef<HTMLDivElement>(null)

  // whenever a new preview arrives, append its dataURL to the progression
  useEffect(() => {
    if (!preview || progression.length === 0) return
    const last = progression[progression.length - 1]
    if (last.step === preview.step && last.url === "") {
      // render the grid to a data URL via a scratch canvas
      const canvas = document.createElement("canvas")
      import("@/lib/diffusion/render").then(({ renderGrid, canvasToDataUrl }) => {
        renderGrid(canvas, preview.grid, preview.n, { c: preview.c, h: preview.h, w: preview.w }, { upscale: 4 })
        const url = canvasToDataUrl(canvas, 200)
        useLabStore.setState((s) => ({
          progression: s.progression.map((p) => (p.step === preview.step && p.url === "" ? { ...p, url } : p)),
        }))
      })
    }
  }, [preview, progression])

  if (progression.length === 0) {
    return (
      <div className="flex min-h-16 items-center justify-center rounded-lg border border-dashed border-border/60 text-[11px] text-muted-foreground">
        snapshots of the preview grid appear here as training progresses
      </div>
    )
  }
  return (
    <div ref={containerRef} className="flex gap-1.5 overflow-x-auto pb-1">
      {progression.map((p, i) => (
        <div key={`${p.step}-${i}`} className="shrink-0 text-center">
          {p.url ? (
            <img
              src={p.url}
              alt={`preview at step ${p.step}`}
              className="h-16 w-16 rounded border border-border/60 object-cover"
              style={{ imageRendering: "pixelated" }}
            />
          ) : (
            <div className="h-16 w-16 animate-pulse rounded border border-border/60 bg-muted/30" />
          )}
          <div className="mt-0.5 font-mono text-[8px] text-muted-foreground">{p.step}</div>
        </div>
      ))}
    </div>
  )
}
