"use client"

// ============================================================
// DiffusionLab — Evaluation Playground
// Sample from the trained weights: sampler choice, steps, seed,
// batch; real computed metrics (pooled-pixel Fréchet, diversity),
// nearest dataset neighbours, denoising trajectory, weight export.
// ============================================================

import { useMemo, useState } from "react"
import { toast } from "sonner"
import { Crosshair, Download, Image as ImageIcon, Ruler, Sparkles, Telescope } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { SectionCard, StatTile, SliderRow } from "@/components/lab/primitives"
import { SampleGrid, SampleStrip } from "@/components/lab/sample-card"
import { useLabStore, selectModelReady } from "@/store/lab-store"
import { fmtTime } from "@/lib/diffusion/types"

export function EvaluationPlayground({
  onGoToTrain,
  engine,
}: {
  onGoToTrain: () => void
  engine: {
    requestSampling: (opts: {
      batch: number
      steps: number
      sampler: "ddim" | "ddpm"
      eta: number
      seed: number
      useEMA: boolean
      wantTraj: boolean
      wantMetrics: boolean
    }) => void
    exportWeights: () => void
  }
}) {
  const ready = useLabStore(selectModelReady)
  const busy = useLabStore((s) => s.samplingBusy)
  const gallery = useLabStore((s) => s.gallery)
  const settings = useLabStore((s) => s.evalSettings)
  const setSettings = useLabStore((s) => s.setEvalSettings)
  const engineState = useLabStore((s) => s.engine)
  const weightsUrl = useLabStore((s) => s.weightsBlobUrl)
  const config = useLabStore((s) => s.config)
  const [showNN, setShowNN] = useState(false)
  const [selected, setSelected] = useState<number>(0)

  const latest = gallery[0] ?? null
  const shape = useMemo(
    () => ({ c: config.model.channels, h: config.model.imgSize, w: config.model.imgSize }),
    [config.model.channels, config.model.imgSize],
  )

  const handleSample = () => {
    if (!ready) return
    engine.requestSampling({
      batch: settings.batch,
      steps: settings.steps,
      sampler: settings.sampler,
      eta: settings.eta,
      seed: settings.seed,
      useEMA: settings.useEMA,
      wantTraj: true,
      wantMetrics: true,
    })
  }

  return (
    <div className="space-y-4 pb-8">
      {!ready && (
        <div className="flex flex-col items-center gap-3 rounded-xl border border-dashed border-border/60 bg-background/40 p-8 text-center">
          <Telescope className="size-8 text-muted-foreground" aria-hidden />
          <div className="text-sm font-semibold">No trained weights yet</div>
          <p className="max-w-md text-xs text-muted-foreground">
            Train a model first — the sampler then runs real denoising with the weights your run produced.
            You can also sample from a paused run.
          </p>
          <Button onClick={onGoToTrain} variant="outline" size="sm">
            Go to training
          </Button>
        </div>
      )}

      <div className="grid gap-4 lg:grid-cols-[1fr_340px]">
        {/* generated batch */}
        <SectionCard
          title="Generated batch"
          icon={Sparkles}
          right={
            latest ? (
              <span className="font-mono text-[10px] text-muted-foreground">
                {latest.settings.sampler.toUpperCase()} · {latest.settings.steps} steps · {latest.seconds.toFixed(1)}s ·
                weights @ step {latest.stepAt.toLocaleString()}
              </span>
            ) : undefined
          }
        >
          <SampleGrid
            tensor={latest?.grid ?? null}
            n={latest?.n ?? settings.batch}
            shape={latest ? { c: latest.c, h: latest.h, w: latest.w } : shape}
            label={ready ? "press Sample to denoise a fresh batch" : "train first"}
          />
          {latest?.metrics && (
            <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
              <StatTile
                label="Pixel-Fréchet"
                value={
                  latest.metrics.pixelFrechet >= 0
                    ? latest.metrics.pixelFrechet >= 1000
                      ? latest.metrics.pixelFrechet.toFixed(0)
                      : latest.metrics.pixelFrechet.toFixed(2)
                    : "—"
                }
                sub="vs dataset (lower = better)"
                tone={latest.metrics.pixelFrechet >= 0 && latest.metrics.pixelFrechet < 5 ? "good" : "warn"}
              />
              <StatTile
                label="Diversity"
                value={latest.metrics.diversity.toFixed(2)}
                sub="mean pairwise distance"
              />
              <StatTile
                label="Val loss"
                value={latest.metrics.valLoss !== null ? latest.metrics.valLoss.toFixed(4) : "—"}
                sub="ε-prediction MSE"
              />
              <StatTile
                label="Dataset"
                value={latest.metrics.datasetCount.toLocaleString()}
                sub="reference images"
              />
            </div>
          )}
        </SectionCard>

        {/* sampler controls */}
        <SectionCard title="Sampler" icon={Ruler}>
          <div className="space-y-4">
            <div>
              <div className="mb-2 text-xs font-medium">Algorithm</div>
              <div className="flex gap-1.5">
                {(["ddim", "ddpm"] as const).map((smp) => (
                  <button
                    key={smp}
                    onClick={() => setSettings({ sampler: smp })}
                    disabled={busy}
                    className={`flex-1 rounded-md border px-2 py-1.5 font-mono text-[11px] uppercase transition-colors ${
                      settings.sampler === smp
                        ? "border-emerald-500/60 bg-emerald-500/10 text-emerald-400"
                        : "border-border/60 hover:border-emerald-500/40"
                    }`}
                  >
                    {smp}
                  </button>
                ))}
              </div>
              <p className="mt-1.5 text-[10px] leading-tight text-muted-foreground">
                {settings.sampler === "ddim"
                  ? "Deterministic ODE solver — fast and reproducible."
                  : "Ancestral DDPM — adds fresh noise each step (η=1)."}
              </p>
            </div>
            <SliderRow
              label="Steps"
              value={settings.steps}
              min={5}
              max={100}
              step={1}
              onChange={(v) => setSettings({ steps: v })}
              display={String(settings.steps)}
            />
            {settings.sampler === "ddim" && (
              <SliderRow
                label="η (noise)"
                value={settings.eta}
                min={0}
                max={1}
                step={0.05}
                onChange={(v) => setSettings({ eta: v })}
                display={settings.eta.toFixed(2)}
                hint="0 = deterministic, 1 = DDPM-like stochasticity."
              />
            )}
            <SliderRow
              label="Batch"
              value={settings.batch}
              min={4}
              max={32}
              step={2}
              onChange={(v) => setSettings({ batch: v })}
              display={String(settings.batch)}
            />
            <div className="flex items-center gap-2">
              <span className="text-[11px] text-muted-foreground">seed</span>
              <Input
                type="number"
                value={settings.seed}
                onChange={(e) => setSettings({ seed: Number(e.target.value) || 0 })}
                className="h-8 flex-1 font-mono text-xs"
              />
              <Button
                variant="outline"
                size="sm"
                className="h-8"
                onClick={() => setSettings({ seed: Math.floor(Math.random() * 100000) })}
              >
                randomize
              </Button>
            </div>
            <label className="flex items-center justify-between text-xs">
              <span className="text-muted-foreground">Use EMA weights</span>
              <input
                type="checkbox"
                checked={settings.useEMA}
                onChange={(e) => setSettings({ useEMA: e.target.checked })}
                className="size-4 accent-emerald-500"
              />
            </label>
            <Button
              onClick={handleSample}
              disabled={!ready || busy}
              className="w-full gap-2 bg-emerald-600 font-semibold text-white hover:bg-emerald-500"
              data-testid="sample-button"
            >
              {busy ? (
                <>
                  <span className="size-3.5 animate-spin rounded-full border-2 border-white/40 border-t-white" aria-hidden />
                  denoising…
                </>
              ) : (
                <>
                  <Sparkles className="size-4" aria-hidden /> Sample {settings.batch} images
                </>
              )}
            </Button>
            {latest?.traj && latest.trajPoints > 0 && (
              <div>
                <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                  Denoising trajectory
                </div>
                <SampleStrip
                  tensor={latest.traj}
                  points={latest.trajPoints}
                  shape={latest ? { c: latest.c, h: latest.h, w: latest.w } : shape}
                />
              </div>
            )}
            {ready && (
              <div className="space-y-2 border-t border-border/60 pt-3">
                <Button
                  onClick={() => {
                    engine.exportWeights()
                  }}
                  disabled={busy}
                  variant="outline"
                  size="sm"
                  className="w-full gap-2"
                  data-testid="export-weights"
                >
                  <Download className="size-3.5" aria-hidden /> Export weights (.bin)
                </Button>
                {weightsUrl && (
                  <a
                    href={weightsUrl}
                    download={`${config.experimentName || "model"}-weights.bin`}
                    className="block rounded-md border border-emerald-500/40 bg-emerald-500/10 px-3 py-2 text-center text-xs font-medium text-emerald-300 hover:bg-emerald-500/20"
                  >
                    re-download .bin
                  </a>
                )}
                <p className="text-[10px] leading-relaxed text-muted-foreground">
                  Raw float32 parameter dump with a JSON header — every weight from your
                  run, {engineState.step.toLocaleString()} steps of real training. The
                  download starts automatically when you export.
                </p>
              </div>
            )}
          </div>
        </SectionCard>
      </div>

      {/* nearest neighbours */}
      {latest?.nn && latest.metrics && (
        <SectionCard
          title="Nearest dataset neighbours"
          icon={Crosshair}
          right={
            <button
              onClick={() => setShowNN((v) => !v)}
              className="rounded border border-border/60 px-2 py-1 text-[10px] text-muted-foreground hover:border-emerald-500/40"
            >
              {showNN ? "hide" : "show"}
            </button>
          }
        >
          {showNN ? (
            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                  Generated
                </div>
                <SampleGrid
                  tensor={latest.grid}
                  n={Math.min(8, latest.n)}
                  shape={{ c: latest.c, h: latest.h, w: latest.w }}
                  maxWidth={340}
                />
              </div>
              <div>
                <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                  Closest training image (L2)
                </div>
                <SampleGrid
                  tensor={latest.nn}
                  n={Math.min(8, latest.n)}
                  shape={{ c: latest.c, h: latest.h, w: latest.w }}
                  maxWidth={340}
                />
              </div>
            </div>
          ) : (
            <p className="text-[11px] text-muted-foreground">
              Every generated image next to its nearest training image — see memorization vs generalization at a glance.
            </p>
          )}
        </SectionCard>
      )}

      {/* gallery */}
      {gallery.length > 1 && (
        <SectionCard title="Session gallery" icon={ImageIcon}>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
            {gallery.map((g) => (
              <button
                key={g.id}
                onClick={() => setSelected(g.id)}
                className={`overflow-hidden rounded-lg border text-left transition-all hover:border-emerald-500/50 ${
                  selected === g.id ? "border-emerald-500/60" : "border-border/60"
                }`}
              >
                <div className="w-full" data-selected={selected === g.id}>
                  <SampleGrid
                    tensor={g.grid}
                    n={g.n}
                    shape={{ c: g.c, h: g.h, w: g.w }}
                    maxWidth={999}
                    upscale={3}
                  />
                </div>
                <div className="flex items-center justify-between px-2 py-1.5 font-mono text-[9px] text-muted-foreground">
                  <span>
                    {g.settings.sampler}·{g.settings.steps}st·seed {g.settings.seed}
                  </span>
                  <span>{g.metrics && g.metrics.pixelFrechet >= 0 ? `FD ${g.metrics.pixelFrechet.toFixed(1)}` : ""}</span>
                </div>
              </button>
            ))}
          </div>
        </SectionCard>
      )}
    </div>
  )
}
