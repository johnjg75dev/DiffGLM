"use client"

// ============================================================
// DiffusionLab — Design Studio
// Model architecture, dataset (synthetic / real / uploads),
// diffusion schedule, training hyperparameters, live benchmark.
// ============================================================

import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { toast } from "sonner"
import { AlertTriangle, CheckCircle2, Cpu, Database, FileCode2, Info, Package, Sliders, Sparkles, Upload, X } from "lucide-react"
import { Switch } from "@/components/ui/switch"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Progress } from "@/components/ui/progress"
import { SliderRow, SectionCard, StatTile, ParamChip, InfoTip } from "@/components/lab/primitives"
import { useLabStore } from "@/store/lab-store"
import {
  PRESETS,
  computeArchStats,
  validateConfig,
  fmtParams,
  fmtGMacs,
  fmtTime,
  imgSizeAllowedLevels,
  DEFAULT_HYBRID,
  type LabConfig,
  type ArchitectureId,
  type HybridConfig,
} from "@/lib/diffusion/types"
import { fileToPreview, loadRealManifest, buildRealDataset, buildUploadDataset, type UploadedImage } from "@/lib/diffusion/dataset"
import {
  buildStandaloneModelHTML,
  fetchEngineSource,
  downloadTextFile,
  suggestModelFilename,
  type ModelKitDataset,
  type ModelKitWeights,
} from "@/lib/diffusion/model-export"
import {
  buildPytorchKitZip,
  downloadBinaryFile,
  suggestPyKitFilename,
  type PyKitDataset,
  type PyKitWeights,
} from "@/lib/diffusion/pytorch-export"
import { genSynthetic } from "@/lib/diffusion/synthetic"
import { buildTensorLayout, parseWeightsBuffer } from "@/lib/diffusion/weight-layout"
import { TOOLTIPS } from "@/lib/diffusion/tooltips"
import type { FullWeights, RawWeights } from "@/hooks/use-training-engine"
import { SchedulePreview, ArchitectureViz } from "@/components/lab/architecture-viz"
import { cn } from "@/lib/utils"

const ARCH_LABELS: Record<ArchitectureId, string> = {
  unet: "U-Net",
  transdiff: "TransDiff",
  hart: "HART",
  hidit: "Hi-DiT",
  latteflow: "LaTtE-Flow",
  gad: "GAD",
}

const ARCH_TAGLINES: Record<ArchitectureId, string> = {
  unet: "conv DDPM · the classic",
  transdiff: "AR encoder + flow DiT",
  hart: "AR tokens + residual MLP",
  hidit: "dual-stream gated DiT",
  latteflow: "flow · expert groups",
  gad: "one net = G + D",
}

const ARCH_BLURBS: Record<ArchitectureId, string> = {
  unet: "",
  transdiff:
    "Stage A: a causal transformer autoregressively models a small grid of quantized semantic tokens. Stage B: a DiT decoder with cross-attention on those features denoises the image with flow matching (v-prediction, Euler sampling). Both stages train jointly — CE on tokens + velocity MSE.",
  hart:
    "The AR transformer predicts discrete tokens (a coarse 4×4 grid quantized to 64 colors); the image decodes from them, and a tiny diffusion MLP refines the continuous residual left over — conditioned on the AR's last hidden state. Sampling: AR tokens → coarse image → 8-step residual refine.",
  hidit:
    "One shared DiT backbone over two token streams: a coarse latent stream (always active) and a fine pixel stream injected only when the noise level drops below τ. A lightweight pixel head predicts high-frequency detail on top of the latent head's ε-estimate.",
  latteflow:
    "Flow matching where the blocks are split into K contiguous expert groups — each group owns a slice of t∈[0,1] and only that group runs per sampling step (group heads cross-attend to the shared input tokens for coherence). Sampling activates ~1/K of the network per step.",
  gad:
    "The U-Net is both generator and discriminator: a light D head reads the backbone's pre-output features on real images vs the model's own denoised estimates, trained with an LSGAN loss alongside the diffusion loss. ~3 extra forward/backward passes per step.",
}

const ARCH_TOOLTIPS: Record<ArchitectureId, string> = {
  unet: "The classic pixel-space DDPM U-Net: convolutions, GroupNorm, optional attention, sinusoidal time embeddings. The most sample-efficient choice at tiny scale.",
  transdiff: "TransDiff: an autoregressive transformer encodes semantics; a small flow-matching DiT decoder turns them into pixels via cross-attention. Trains end-to-end.",
  hart: "HART: discrete AR tokens capture the coarse structure, a tiny diffusion MLP refines the continuous residual in ~8 steps. The cheapest sampling of all six.",
  hidit: "Hi-DiT: a single DiT with two token streams — the pixel stream switches on only in the low-noise regime (t < τ), so detail is modeled exactly where it matters.",
  latteflow: "LaTtE-Flow: flow matching distributed over timestep-specialized expert groups. Sampling runs only the group that owns the current t — faster steps, same depth.",
  gad: "GAD: generative adversarial diffusion — the same U-Net plays generator and discriminator through a two-branch forward. Watch the diffusion loss, not the total.",
}

export function DesignStudio({ onGoToTrain }: { onGoToTrain: () => void }) {
  const config = useLabStore((s) => s.config)
  const uploads = useLabStore((s) => s.uploads)
  const benchmark = useLabStore((s) => s.benchmark)
  const applyPreset = useLabStore((s) => s.applyPreset)
  const setModel = useLabStore((s) => s.setModel)
  const setDiffusion = useLabStore((s) => s.setDiffusion)
  const setTrain = useLabStore((s) => s.setTrain)
  const setSynthetic = useLabStore((s) => s.setSynthetic)
  const setUseReal = useLabStore((s) => s.setUseReal)
  const setUseSynthetic = useLabStore((s) => s.setUseSynthetic)
  const setUseUploads = useLabStore((s) => s.setUseUploads)
  const addUploads = useLabStore((s) => s.addUploads)
  const removeUpload = useLabStore((s) => s.removeUpload)
  const setRealCount = useLabStore((s) => s.setRealCount)
  useLabStore((s) => s.engine.status) // subscribe for re-render
  const fileRef = useRef<HTMLInputElement>(null)

  const archStats = useMemo(() => computeArchStats(config), [config])
  const arch = (config.model.architecture || "unet") as ArchitectureId
  const showUnet = arch === "unet" || arch === "gad"
  const hy = config.model.hybrid ?? DEFAULT_HYBRID
  const setHybrid = (patch: Partial<HybridConfig>) =>
    setModel({ hybrid: { ...(config.model.hybrid ?? DEFAULT_HYBRID), ...patch } })
  const issues = useMemo(
    () => validateConfig(config, uploads.length, benchmark.msPerStep),
    [config, uploads.length, benchmark.msPerStep],
  )

  // benchmark on config change (debounced), only while idle
  const engineStatus = useLabStore((s) => s.engine.status)
  useEffect(() => {
    if (engineStatus !== "idle") return
    const t = setTimeout(() => {
      const st = useLabStore.getState()
      if (st.engine.status === "idle") {
        ;(window as unknown as { __labEngine?: { runBenchmark: (c: LabConfig) => void } }).__labEngine?.runBenchmark(st.config)
      }
    }, 600)
    return () => clearTimeout(t)
  }, [config, engineStatus])

  // load real manifest for thumbnails
  const [realImages, setRealImages] = useState<{ id: string; name: string; thumb: string }[]>([])
  useEffect(() => {
    loadRealManifest()
      .then((m) => setRealImages(m.images))
      .then(() => setRealCount(realImagesCount()))
      .catch(() => setRealImages([]))
    function realImagesCount() {
      return 16
    }
  }, [setRealCount])

  const handleUpload = useCallback(
    async (files: FileList | null) => {
      if (!files || files.length === 0) return
      const imgs: UploadedImage[] = []
      for (const file of Array.from(files).slice(0, 24)) {
        if (!file.type.startsWith("image/")) continue
        try {
          imgs.push(await fileToPreview(file))
        } catch {
          // skip
        }
      }
      if (imgs.length > 0) {
        addUploads(imgs)
        setUseUploads(true)
        toast.success(`${imgs.length} image${imgs.length > 1 ? "s" : ""} added`, {
          description: "They'll be resized to the model's input and learned during training.",
        })
      }
    },
    [addUploads, setUseUploads],
  )

  const datasetCount =
    (config.useSynthetic ? config.synthetic.count : 0) +
    (config.useReal ? 16 : 0) +
    (config.useUploads ? uploads.length : 0)

  const estMinutes =
    benchmark.msPerStep !== null ? (benchmark.msPerStep * config.train.steps) / 60000 : null

  /* ---------- standalone model export ---------- */
  const [exportingKit, setExportingKit] = useState(false)
  const handleDownloadModel = useCallback(async () => {
    const st = useLabStore.getState()
    const cfgNow = st.config
    const hasSource = cfgNow.useSynthetic || cfgNow.useReal || (cfgNow.useUploads && st.uploads.length > 0)
    if (!hasSource) {
      toast.error("No training data", {
        description: "Enable a dataset source first — the exported model needs something to learn.",
      })
      return
    }
    setExportingKit(true)
    toast.info("Packaging model…", {
      description: "Collecting the design, the training engine, your dataset sources and weights.",
    })
    try {
      const engineSource = await fetchEngineSource()
      let real: ModelKitDataset | null = null
      let uploadsKit: ModelKitDataset | null = null
      try {
        if (cfgNow.useReal) real = await buildRealDataset(cfgNow.model.imgSize)
      } catch {
        real = null
      }
      try {
        if (cfgNow.useUploads && st.uploads.length > 0) {
          uploadsKit = await buildUploadDataset(
            st.uploads.map((u) => ({ id: u.id, name: u.name, previewUrl: u.previewUrl })),
            cfgNow.model.imgSize,
          )
        }
      } catch {
        uploadsKit = null
      }
      // bundle the weights only when the worker holds trained weights for this exact design
      let weights: ModelKitWeights | null = null
      try {
        const raw = await (
          window as unknown as { __labEngine?: { exportWeightsRaw?: () => Promise<RawWeights> } }
        ).__labEngine?.exportWeightsRaw?.()
        // the worker reports the architecture signature the weights were built for —
        // only bundle them when it matches the design being exported
        if (raw && raw.trainedSteps > 0 && raw.modelKey === JSON.stringify(cfgNow.model)) {
          weights = raw
        }
      } catch {
        weights = null
      }
      const html = buildStandaloneModelHTML({
        config: cfgNow,
        engineSource,
        weights,
        real,
        uploads: uploadsKit,
      })
      downloadTextFile(suggestModelFilename(cfgNow.experimentName), html, "text/html")
      toast.success("Model kit downloaded", {
        description: weights
          ? `Self-contained HTML with the trained weights (${weights.trainedSteps.toLocaleString()} steps) — open it in any browser.`
          : "Self-contained HTML — open it in any browser and press Start training.",
      })
    } catch (err) {
      toast.error("Model export failed", { description: String(err) })
    } finally {
      setExportingKit(false)
    }
  }, [])

  /* ---------- python / pytorch kit export ---------- */
  const [exportingPy, setExportingPy] = useState(false)
  const handleDownloadPytorch = useCallback(async () => {
    const st = useLabStore.getState()
    const cfgNow = st.config
    const hasSource = cfgNow.useSynthetic || cfgNow.useReal || (cfgNow.useUploads && st.uploads.length > 0)
    if (!hasSource) {
      toast.error("No training data", {
        description: "Enable a dataset source first — the exported kit needs something to learn.",
      })
      return
    }
    setExportingPy(true)
    toast.info("Building Python kit…", {
      description: "Converting the architecture, weights and datasets to PyTorch sources.",
    })
    try {
      const size = cfgNow.model.imgSize
      const channels = cfgNow.model.channels

      // datasets — synthetic is regenerated bit-exact on the main thread,
      // real/uploads reuse the same builders the training engine uses
      let synthetic: PyKitDataset | null = null
      if (cfgNow.useSynthetic) {
        const s = cfgNow.synthetic
        synthetic = { images: genSynthetic(s.count, channels, size, size, s.seed, s.maxShapes), count: s.count }
      }
      let real: PyKitDataset | null = null
      try {
        if (cfgNow.useReal) {
          const r = await buildRealDataset(size)
          if (r) real = { images: new Float32Array(r.buffer), count: r.count }
        }
      } catch {
        real = null
      }
      let uploadsKit: PyKitDataset | null = null
      try {
        if (cfgNow.useUploads && st.uploads.length > 0) {
          const u = await buildUploadDataset(
            st.uploads.map((up) => ({ id: up.id, name: up.name, previewUrl: up.previewUrl })),
            size,
          )
          if (u) uploadsKit = { images: new Float32Array(u.buffer), count: u.count }
        }
      } catch {
        uploadsKit = null
      }

      // weights (raw + EMA) — bundled only when the worker holds them for THIS design
      let weights: PyKitWeights | null = null
      try {
        const raw = await (
          window as unknown as {
            __labEngine?: { exportWeightsFullRaw?: () => Promise<FullWeights> }
          }
        ).__labEngine?.exportWeightsFullRaw?.()
        if (raw && raw.trainedSteps > 0 && raw.modelKey === JSON.stringify(cfgNow.model)) {
          const specs = buildTensorLayout(cfgNow)
          const parsed = parseWeightsBuffer(raw.buffer, specs)
          const emaParsed = raw.emaBuffer ? parseWeightsBuffer(raw.emaBuffer, specs) : null
          const emaInitParsed = raw.emaInitBuffer ? parseWeightsBuffer(raw.emaInitBuffer, specs) : null
          weights = {
            params: raw.params,
            trainedSteps: raw.trainedSteps,
            modelKey: raw.modelKey,
            modelTensors: parsed.tensors,
            emaTensors: emaParsed?.tensors ?? null,
            emaInitTensors: emaInitParsed?.tensors ?? null,
            emaDecay: raw.emaDecay,
            emaStep: raw.emaStep,
          }
        }
      } catch {
        weights = null
      }

      const zip = buildPytorchKitZip({
        config: cfgNow,
        weights,
        synthetic,
        real,
        uploads: uploadsKit,
      })
      downloadBinaryFile(suggestPyKitFilename(cfgNow.experimentName), zip, "application/zip")
      toast.success("Python kit downloaded", {
        description: weights
          ? `PyTorch sources + trained weights (${weights.trainedSteps.toLocaleString()} steps) — unzip, pip install -r requirements.txt, then run train.py / sample.py / evaluate.py.`
          : "PyTorch sources — unzip, pip install -r requirements.txt, then python train.py.",
      })
    } catch (err) {
      toast.error("Python export failed", { description: String(err) })
    } finally {
      setExportingPy(false)
    }
  }, [])

  return (
    <div className="space-y-4 pb-8">
      {/* presets */}
      <SectionCard title="Presets" icon={Sparkles}>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              onClick={() => applyPreset(p.id)}
              className={cn(
                "rounded-lg border p-3 text-left transition-all hover:border-emerald-500/50 hover:bg-emerald-500/5",
                config.presetId === p.id
                  ? "border-emerald-500/60 bg-emerald-500/10"
                  : "border-border/60 bg-background/40",
              )}
              data-testid={`preset-${p.id}`}
            >
              <div className="text-xs font-semibold">{p.name}</div>
              <div className="mt-0.5 text-[10px] leading-tight text-muted-foreground">{p.tagline}</div>
            </button>
          ))}
        </div>
      </SectionCard>

      <div className="grid gap-4 lg:grid-cols-2">
        {/* architecture */}
        <SectionCard
          title={`${ARCH_LABELS[arch]} Architecture`}
          icon={Cpu}
          right={<ParamChip label="params" value={fmtParams(archStats.unetParams)} />}
        >
          <div className="space-y-4">
            {/* architecture selector — six real, trainable designs */}
            <div>
              <div className="mb-2 flex items-center gap-1">
                <span className="text-xs font-medium">Architecture</span>
                <InfoTip content={TOOLTIPS.architecture} />
              </div>
              <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3" data-testid="arch-selector">
                {(Object.keys(ARCH_LABELS) as ArchitectureId[]).map((id) => (
                  <button
                    key={id}
                    onClick={() => setModel({ architecture: id })}
                    className={cn(
                      "rounded-md border px-2 py-1.5 text-left transition-colors",
                      arch === id
                        ? "border-emerald-500/60 bg-emerald-500/10 text-emerald-400"
                        : "border-border/60 hover:border-emerald-500/40",
                    )}
                    title={ARCH_TOOLTIPS[id]}
                    data-testid={`arch-${id}`}
                  >
                    <div className="text-[11px] font-semibold">{ARCH_LABELS[id]}</div>
                    <div className="text-[9px] leading-tight text-muted-foreground">{ARCH_TAGLINES[id]}</div>
                  </button>
                ))}
              </div>
            </div>

            {showUnet ? null : (
              <div className="space-y-3 rounded-lg border border-border/60 bg-background/40 p-3">
                <SliderRow
                  label="Transformer width"
                  value={hy.width}
                  min={24}
                  max={128}
                  step={8}
                  onChange={(v) => setHybrid({ width: v })}
                  display={`${hy.width}d`}
                  tooltip={TOOLTIPS.hyWidth}
                />
                <SliderRow
                  label="Blocks (depth)"
                  value={hy.depth}
                  min={1}
                  max={8}
                  step={1}
                  onChange={(v) => setHybrid({ depth: v })}
                  display={String(hy.depth)}
                  tooltip={TOOLTIPS.hyDepth}
                />
                {(arch === "transdiff" || arch === "hart") && (
                  <SliderRow
                    label="AR encoder blocks"
                    value={hy.arDepth}
                    min={1}
                    max={4}
                    step={1}
                    onChange={(v) => setHybrid({ arDepth: v })}
                    display={String(hy.arDepth)}
                    tooltip={TOOLTIPS.hyArDepth}
                  />
                )}
                <SliderRow
                  label="Attention heads"
                  value={hy.heads}
                  min={1}
                  max={4}
                  step={1}
                  onChange={(v) => setHybrid({ heads: v })}
                  display={String(hy.heads)}
                  hint="Heads must divide the transformer width."
                  tooltip={TOOLTIPS.attnHeads}
                />
                {arch === "latteflow" && (
                  <SliderRow
                    label="Expert groups"
                    value={hy.groups}
                    min={2}
                    max={4}
                    step={1}
                    onChange={(v) => setHybrid({ groups: v })}
                    display={String(hy.groups)}
                    tooltip={TOOLTIPS.hyGroups}
                  />
                )}
                {arch === "hidit" && (
                  <SliderRow
                    label="Pixel gate τ"
                    value={hy.tau}
                    min={0.15}
                    max={0.85}
                    step={0.05}
                    onChange={(v) => setHybrid({ tau: v })}
                    display={hy.tau.toFixed(2)}
                    tooltip={TOOLTIPS.hyTau}
                  />
                )}
                <p className="text-[10px] leading-relaxed text-muted-foreground">{ARCH_BLURBS[arch]}</p>
              </div>
            )}

            {arch === "gad" && (
              <SliderRow
                label="Adversarial weight λ"
                value={hy.advWeight}
                min={0}
                max={0.3}
                step={0.01}
                onChange={(v) => setHybrid({ advWeight: v })}
                display={hy.advWeight.toFixed(2)}
                tooltip={TOOLTIPS.advWeight}
              />
            )}

            <div className="grid grid-cols-2 gap-3">
              <div className="space-y-1.5">
                <span className="flex items-center gap-1 text-xs font-medium">
                  Image size <InfoTip content={TOOLTIPS.imgSize} />
                </span>
                <div className="flex gap-1.5">
                  {([8, 16, 32] as const).map((sz) => (
                    <button
                      key={sz}
                      onClick={() => {
                        const maxLevels = imgSizeAllowedLevels(sz)
                        const mult = config.model.channelMult.slice(0, maxLevels)
                        while (mult.length < 2) mult.push(mult.length + 1)
                        setModel({ imgSize: sz, channelMult: mult, attnLevels: config.model.attnLevels.slice(0, mult.length) })
                      }}
                      className={cn(
                        "flex-1 rounded-md border px-2 py-1.5 font-mono text-xs transition-colors",
                        config.model.imgSize === sz
                          ? "border-emerald-500/60 bg-emerald-500/10 text-emerald-400"
                          : "border-border/60 hover:border-emerald-500/40",
                      )}
                    >
                      {sz}px
                    </button>
                  ))}
                </div>
              </div>
              <div className="space-y-1.5">
                <span className="flex items-center gap-1 text-xs font-medium">
                  Channels <InfoTip content={TOOLTIPS.channels} />
                </span>
                <div className="flex gap-1.5">
                  {([1, 3] as const).map((c) => (
                    <button
                      key={c}
                      onClick={() => setModel({ channels: c })}
                      className={cn(
                        "flex-1 rounded-md border px-2 py-1.5 font-mono text-xs transition-colors",
                        config.model.channels === c
                          ? "border-emerald-500/60 bg-emerald-500/10 text-emerald-400"
                          : "border-border/60 hover:border-emerald-500/40",
                      )}
                    >
                      {c === 1 ? "grayscale" : "RGB"}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {showUnet && (
            <>
            <SliderRow
              label="Base channels"
              value={config.model.baseCh}
              min={8}
              max={64}
              step={4}
              onChange={(v) => {
                const mult = config.model.channelMult.map((m) => m)
                setModel({ baseCh: v, channelMult: mult })
              }}
              display={String(config.model.baseCh)}
              tooltip={TOOLTIPS.baseCh}
            />

            <div>
              <div className="mb-2 flex items-center justify-between">
                <span className="flex items-center gap-1 text-xs font-medium">
                  Resolution levels <InfoTip content={TOOLTIPS.levels} />
                </span>
                <span className="font-mono text-[11px] text-emerald-300">{config.model.channelMult.length} levels</span>
              </div>
              <div className="space-y-2">
                {config.model.channelMult.map((mult, i) => {
                  const res = config.model.imgSize / 2 ** i
                  return (
                    <div key={i} className="flex items-center gap-2">
                      <span className="w-12 font-mono text-[10px] text-muted-foreground">{res}×{res}</span>
                      <input
                        type="range"
                        min={1}
                        max={4}
                        step={1}
                        value={mult}
                        title={TOOLTIPS.levelMult}
                        onChange={(e) => {
                          const next = [...config.model.channelMult]
                          next[i] = Number(e.target.value)
                          setModel({ channelMult: next })
                        }}
                        className="flex-1 accent-emerald-500"
                        aria-label={`level ${i} multiplier`}
                      />
                      <span className="w-16 text-right font-mono text-[10px] text-emerald-300">
                        {config.model.baseCh * mult}ch
                      </span>
                      <button
                        onClick={() => {
                          const next = [...config.model.attnLevels]
                          next[i] = !next[i]
                          setModel({ attnLevels: next })
                        }}
                        className={cn(
                          "rounded border px-1.5 py-0.5 font-mono text-[9px] transition-colors",
                          config.model.attnLevels[i]
                            ? "border-emerald-500/60 bg-emerald-500/10 text-emerald-400"
                            : "border-border/60 text-muted-foreground hover:border-emerald-500/40",
                        )}
                        title={TOOLTIPS.levelAttn}
                      >
                        attn
                      </button>
                    </div>
                  )
                })}
                <div className="flex gap-2 pt-1">
                  <button
                    onClick={() => {
                      if (config.model.channelMult.length >= imgSizeAllowedLevels(config.model.imgSize)) return
                      setModel({
                        channelMult: [...config.model.channelMult, config.model.channelMult.length + 1],
                        attnLevels: [...config.model.attnLevels, false],
                      })
                    }}
                    disabled={config.model.channelMult.length >= imgSizeAllowedLevels(config.model.imgSize)}
                    className="rounded border border-border/60 px-2 py-1 text-[10px] text-muted-foreground transition-colors hover:border-emerald-500/40 disabled:opacity-40"
                  >
                    + level
                  </button>
                  <button
                    onClick={() => {
                      if (config.model.channelMult.length <= 2) return
                      setModel({
                        channelMult: config.model.channelMult.slice(0, -1),
                        attnLevels: config.model.attnLevels.slice(0, -1),
                      })
                    }}
                    disabled={config.model.channelMult.length <= 2}
                    className="rounded border border-border/60 px-2 py-1 text-[10px] text-muted-foreground transition-colors hover:border-emerald-500/40 disabled:opacity-40"
                  >
                    − level
                  </button>
                </div>
              </div>
            </div>

            <SliderRow
              label="Res blocks / level"
              value={config.model.numResBlocks}
              min={1}
              max={2}
              step={1}
              onChange={(v) => setModel({ numResBlocks: v })}
              display={String(config.model.numResBlocks)}
              tooltip={TOOLTIPS.resBlocks}
            />
            <SliderRow
              label="Attention heads"
              value={config.model.attnHeads}
              min={1}
              max={8}
              step={1}
              onChange={(v) => setModel({ attnHeads: v })}
              display={String(config.model.attnHeads)}
              hint="Heads must divide every attended level's channel width."
              tooltip={TOOLTIPS.attnHeads}
            />
            <SliderRow
              label="Time embedding dim"
              value={config.model.timeEmbDim}
              min={16}
              max={128}
              step={16}
              onChange={(v) => setModel({ timeEmbDim: v })}
              display={String(config.model.timeEmbDim)}
              tooltip={TOOLTIPS.timeEmb}
            />
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1">
                <div className="text-xs font-medium">Bottleneck attention</div>
                <InfoTip content={TOOLTIPS.midAttn} />
              </div>
              <div className="text-[10px] text-muted-foreground">Self-attention at the deepest block.</div>
              <Switch checked={config.model.midAttn} onCheckedChange={(v) => setModel({ midAttn: v })} />
            </div>
            <SliderRow
              label="Dropout"
              value={config.model.dropout}
              min={0}
              max={0.3}
              step={0.05}
              onChange={(v) => setModel({ dropout: v })}
              display={config.model.dropout.toFixed(2)}
              tooltip={TOOLTIPS.dropout}
            />
            </>
            )}
            <ArchitectureViz config={config} />
          </div>
        </SectionCard>

        {/* dataset */}
        <SectionCard
          title="Training Data"
          icon={Database}
          right={<ParamChip label="images" value={datasetCount.toLocaleString()} />}
        >
          <div className="space-y-4">
            {/* synthetic */}
            <div className="rounded-lg border border-border/60 bg-background/40 p-3">
              <div className="flex items-center justify-between">
                <div className="flex items-start gap-1">
                  <div>
                    <div className="flex items-center gap-1 text-xs font-semibold">
                      Synthetic shape generator <InfoTip content={TOOLTIPS.synthetic} />
                    </div>
                    <div className="text-[10px] text-muted-foreground">
                      Procedural circles, rings, stars, gradients — infinite variety.
                    </div>
                  </div>
                </div>
                <Switch checked={config.useSynthetic} onCheckedChange={setUseSynthetic} />
              </div>
              {config.useSynthetic && (
                <div className="mt-3 space-y-3">
                  <SliderRow
                    label="Dataset size"
                    value={config.synthetic.count}
                    min={64}
                    max={4096}
                    step={64}
                    onChange={(v) => setSynthetic({ count: v })}
                    display={config.synthetic.count.toLocaleString()}
                    tooltip={TOOLTIPS.synthCount}
                  />
                  <SliderRow
                    label="Shapes per image"
                    value={config.synthetic.maxShapes}
                    min={1}
                    max={6}
                    step={1}
                    onChange={(v) => setSynthetic({ maxShapes: v })}
                    display={`1–${config.synthetic.maxShapes}`}
                    tooltip={TOOLTIPS.synthShapes}
                  />
                  <div className="flex items-center gap-2">
                    <span className="flex items-center gap-1 text-[10px] text-muted-foreground">
                      seed <InfoTip content={TOOLTIPS.synthSeed} />
                    </span>
                    <Input
                      type="number"
                      value={config.synthetic.seed}
                      onChange={(e) => setSynthetic({ seed: Number(e.target.value) || 0 })}
                      className="h-7 w-24 font-mono text-xs"
                    />
                  </div>
                </div>
              )}
            </div>

            {/* real photos */}
            <div className="rounded-lg border border-border/60 bg-background/40 p-3">
              <div className="flex items-center justify-between">
                <div>
                  <div className="flex items-center gap-1 text-xs font-semibold">
                    Real photo set <InfoTip content={TOOLTIPS.real} />
                  </div>
                  <div className="text-[10px] text-muted-foreground">
                    {realImages.length} bundled photographs, resized to the model input.
                  </div>
                </div>
                <Switch checked={config.useReal} onCheckedChange={setUseReal} />
              </div>
              {config.useReal && realImages.length > 0 && (
                <div className="mt-3 flex flex-wrap gap-1.5">
                  {realImages.map((img) => (
                    <img
                      key={img.id}
                      src={img.thumb}
                      alt={img.name}
                      className="size-10 rounded border border-border/60 object-cover"
                      loading="lazy"
                    />
                  ))}
                </div>
              )}
            </div>

            {/* uploads */}
            <div className="rounded-lg border border-border/60 bg-background/40 p-3">
              <div className="flex items-center justify-between">
                <div>
                  <div className="flex items-center gap-1 text-xs font-semibold">
                    Your images <InfoTip content={TOOLTIPS.uploadsSrc} />
                  </div>
                  <div className="text-[10px] text-muted-foreground">
                    Upload photos — the model learns to draw them.
                  </div>
                </div>
                <Switch
                  checked={config.useUploads && uploads.length > 0}
                  onCheckedChange={(v) => uploads.length > 0 && setUseUploads(v)}
                />
              </div>
              <div className="mt-3">
                <input
                  ref={fileRef}
                  type="file"
                  accept="image/*"
                  multiple
                  className="hidden"
                  onChange={(e) => {
                    handleUpload(e.target.files)
                    e.target.value = ""
                  }}
                />
                <button
                  onClick={() => fileRef.current?.click()}
                  className="flex w-full items-center justify-center gap-2 rounded-lg border border-dashed border-border/70 px-3 py-4 text-xs text-muted-foreground transition-colors hover:border-emerald-500/50 hover:text-foreground"
                  data-testid="upload-button"
                >
                  <Upload className="size-3.5" aria-hidden />
                  drop or select images
                </button>
                {uploads.length > 0 && (
                  <div className="mt-3 flex flex-wrap gap-1.5">
                    {uploads.map((u) => (
                      <div key={u.id} className="group relative">
                            <img
                          src={u.previewUrl}
                          alt={u.name}
                          className="size-10 rounded border border-border/60 object-cover"
                        />
                        <button
                          onClick={() => removeUpload(u.id)}
                          className="absolute -right-1 -top-1 hidden size-4 items-center justify-center rounded-full bg-rose-500 text-white group-hover:flex"
                          aria-label={`remove ${u.name}`}
                        >
                          <X className="size-2.5" aria-hidden />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2">
              <StatTile label="Train" value={(Math.round(datasetCount * (1 - config.train.holdout))).toLocaleString()} sub="images" />
              <StatTile label="Val" value={Math.round(datasetCount * config.train.holdout).toLocaleString()} sub="held out" />
              <StatTile label="MACs/fwd" value={fmtGMacs(archStats.macsPerSampleFwd)} sub="per sample" />
            </div>
          </div>
        </SectionCard>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        {/* diffusion schedule */}
        <SectionCard title="Diffusion Schedule" icon={Sliders}>
          <div className="space-y-4">
            <SliderRow
              label="Timesteps T"
              value={config.diffusion.timesteps}
              min={100}
              max={1000}
              step={50}
              onChange={(v) => setDiffusion({ timesteps: v })}
              display={String(config.diffusion.timesteps)}
              tooltip={TOOLTIPS.timesteps}
            />
            <div>
              <div className="mb-2 flex items-center gap-1 text-xs font-medium">
                Beta schedule <InfoTip content={TOOLTIPS.betaSchedule} />
              </div>
              <div className="flex gap-1.5">
                {(["linear", "cosine", "quadratic"] as const).map((b) => (
                  <button
                    key={b}
                    onClick={() => setDiffusion({ betaSchedule: b })}
                    className={cn(
                      "flex-1 rounded-md border px-2 py-1.5 font-mono text-[11px] transition-colors",
                      config.diffusion.betaSchedule === b
                        ? "border-emerald-500/60 bg-emerald-500/10 text-emerald-400"
                        : "border-border/60 hover:border-emerald-500/40",
                    )}
                  >
                    {b}
                  </button>
                ))}
              </div>
            </div>
            {config.diffusion.betaSchedule !== "cosine" && (
              <div className="grid grid-cols-2 gap-3">
                <div className="space-y-1.5">
                  <span className="flex items-center gap-1 text-[11px] text-muted-foreground">
                    β start <InfoTip content={TOOLTIPS.betaStart} />
                  </span>
                  <Input
                    type="number"
                    step="0.00005"
                    value={config.diffusion.betaStart}
                    onChange={(e) => setDiffusion({ betaStart: Number(e.target.value) })}
                    className="h-8 font-mono text-xs"
                  />
                </div>
                <div className="space-y-1.5">
                  <span className="flex items-center gap-1 text-[11px] text-muted-foreground">
                    β end <InfoTip content={TOOLTIPS.betaEnd} />
                  </span>
                  <Input
                    type="number"
                    step="0.005"
                    value={config.diffusion.betaEnd}
                    onChange={(e) => setDiffusion({ betaEnd: Number(e.target.value) })}
                    className="h-8 font-mono text-xs"
                  />
                </div>
              </div>
            )}
            <SchedulePreview config={config} />
          </div>
        </SectionCard>

        {/* training hyperparams */}
        <SectionCard title="Training" icon={Sliders}>
          <div className="space-y-4">
            <div className="grid grid-cols-2 gap-3">
              <SliderRow
                label="Steps"
                value={config.train.steps}
                min={100}
                max={5000}
                step={50}
                onChange={(v) => setTrain({ steps: v })}
                display={config.train.steps.toLocaleString()}
                tooltip={TOOLTIPS.steps}
              />
              <SliderRow
                label="Batch size"
                value={config.train.batchSize}
                min={2}
                max={32}
                step={1}
                onChange={(v) => setTrain({ batchSize: v })}
                display={String(config.train.batchSize)}
                tooltip={TOOLTIPS.batchSize}
              />
            </div>
            <div className="space-y-1.5">
              <div className="flex items-baseline justify-between">
                <span className="flex items-center gap-1 text-xs font-medium">
                  Learning rate <InfoTip content={TOOLTIPS.lr} />
                </span>
                <span className="font-mono text-xs text-emerald-300">
                  {config.train.learningRate.toExponential(2)}
                </span>
              </div>
              <input
                type="range"
                min={-5}
                max={-2}
                step={0.05}
                value={Math.log10(config.train.learningRate)}
                onChange={(e) => setTrain({ learningRate: 10 ** Number(e.target.value) })}
                className="w-full accent-emerald-500"
                aria-label="learning rate (log scale)"
              />
              <p className="text-[10px] text-muted-foreground">log scale — 1e-4 … 1e-2</p>
            </div>
            <div>
              <div className="mb-2 flex items-center gap-1 text-xs font-medium">
                LR schedule <InfoTip content={TOOLTIPS.lrScheduler} />
              </div>
              <div className="flex gap-1.5">
                {(["constant", "warmup-cosine", "warmup-linear"] as const).map((l) => (
                  <button
                    key={l}
                    onClick={() => setTrain({ lrScheduler: l })}
                    className={cn(
                      "flex-1 rounded-md border px-2 py-1.5 font-mono text-[10px] transition-colors",
                      config.train.lrScheduler === l
                        ? "border-emerald-500/60 bg-emerald-500/10 text-emerald-400"
                        : "border-border/60 hover:border-emerald-500/40",
                    )}
                  >
                    {l}
                  </button>
                ))}
              </div>
            </div>
            <div className="grid grid-cols-2 gap-3">
              <SliderRow
                label="Warmup steps"
                value={config.train.warmupSteps}
                min={0}
                max={500}
                step={10}
                onChange={(v) => setTrain({ warmupSteps: v })}
                display={String(config.train.warmupSteps)}
                tooltip={TOOLTIPS.warmup}
              />
              <SliderRow
                label="Grad clip"
                value={config.train.gradClip}
                min={0}
                max={5}
                step={0.25}
                onChange={(v) => setTrain({ gradClip: v })}
                display={config.train.gradClip === 0 ? "off" : config.train.gradClip.toFixed(2)}
                tooltip={TOOLTIPS.gradClip}
              />
            </div>
            <div>
              <div className="mb-2 flex items-center gap-1 text-xs font-medium">
                Optimizer <InfoTip content={TOOLTIPS.optimizer} />
              </div>
              <div className="flex gap-1.5">
                {(["adamw", "adam", "sgd"] as const).map((o) => (
                  <button
                    key={o}
                    onClick={() => setTrain({ optimizer: o })}
                    className={cn(
                      "flex-1 rounded-md border px-2 py-1.5 font-mono text-[11px] uppercase transition-colors",
                      config.train.optimizer === o
                        ? "border-emerald-500/60 bg-emerald-500/10 text-emerald-400"
                        : "border-border/60 hover:border-emerald-500/40",
                    )}
                  >
                    {o}
                  </button>
                ))}
              </div>
            </div>
            <div className="grid grid-cols-2 gap-3">
              <SliderRow
                label="EMA decay"
                value={config.train.emaDecay}
                min={0}
                max={0.9995}
                step={0.0005}
                onChange={(v) => setTrain({ emaDecay: v })}
                display={config.train.emaDecay === 0 ? "off" : config.train.emaDecay.toFixed(4)}
                hint="Averaged weights used for sampling."
                tooltip={TOOLTIPS.ema}
              />
              <SliderRow
                label="Validation split"
                value={config.train.holdout}
                min={0}
                max={0.3}
                step={0.05}
                onChange={(v) => setTrain({ holdout: v })}
                display={`${Math.round(config.train.holdout * 100)}%`}
                tooltip={TOOLTIPS.holdout}
              />
            </div>
            <div className="flex items-center gap-4">
              <div className="flex items-center gap-2 text-xs">
                <Switch
                  checked={config.train.augmentHFlip}
                  onCheckedChange={(v) => setTrain({ augmentHFlip: v })}
                />
                <span className="flex items-center gap-1">
                  h-flip aug <InfoTip content={TOOLTIPS.hflip} />
                </span>
              </div>
              <div className="flex items-center gap-2 text-xs">
                <Switch
                  checked={config.train.augmentVFlip}
                  onCheckedChange={(v) => setTrain({ augmentVFlip: v })}
                />
                <span className="flex items-center gap-1">
                  v-flip aug <InfoTip content={TOOLTIPS.vflip} />
                </span>
              </div>
              <div className="ml-auto flex items-center gap-2">
                <span className="flex items-center gap-1 text-[10px] text-muted-foreground">
                  seed <InfoTip content={TOOLTIPS.seed} />
                </span>
                <Input
                  type="number"
                  value={config.train.seed}
                  onChange={(e) => setTrain({ seed: Number(e.target.value) || 0 })}
                  className="h-7 w-20 font-mono text-xs"
                />
              </div>
            </div>
          </div>
        </SectionCard>
      </div>

      {/* readiness / benchmark */}
      <SectionCard title="Preflight" icon={CheckCircle2}>
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <StatTile
              label="Parameters"
              value={benchmark.params !== null ? fmtParams(benchmark.params) : fmtParams(archStats.unetParams)}
              sub={benchmark.params !== null ? "actual" : "estimate"}
            />
            <StatTile
              label="Step time"
              value={benchmark.running ? "measuring…" : benchmark.msPerStep !== null ? `${benchmark.msPerStep.toFixed(0)} ms` : "—"}
              sub="benchmark on this device"
              tone={benchmark.msPerStep !== null && benchmark.msPerStep > 1500 ? "warn" : "default"}
            />
            <StatTile
              label="ETA"
              value={estMinutes !== null ? fmtTime(estMinutes * 60) : "—"}
              sub={`${config.train.steps.toLocaleString()} steps`}
              tone={estMinutes !== null && estMinutes > 15 ? "warn" : "good"}
            />
            <StatTile
              label="Dataset"
              value={datasetCount.toLocaleString()}
              sub={`${Math.round(datasetCount * (1 - config.train.holdout))} train / ${Math.round(datasetCount * config.train.holdout)} val`}
            />
          </div>

          {engineStatus !== "idle" && (
            <Progress
              value={engineStatus === "completed" ? 100 : 50}
              className="h-1"
            />
          )}

          <div className="space-y-1.5">
            {issues.map((issue, i) => (
              <div key={i} className="flex items-start gap-2 text-[11px]">
                {issue.severity === "error" ? (
                  <AlertTriangle className="mt-0.5 size-3.5 shrink-0 text-rose-400" aria-hidden />
                ) : issue.severity === "warn" ? (
                  <AlertTriangle className="mt-0.5 size-3.5 shrink-0 text-amber-400" aria-hidden />
                ) : (
                  <Info className="mt-0.5 size-3.5 shrink-0 text-emerald-400" aria-hidden />
                )}
                <div>
                  <span className="font-medium">{issue.title}</span>
                  <span className="text-muted-foreground"> — {issue.message}</span>
                </div>
              </div>
            ))}
          </div>

          <div className="grid gap-2 sm:grid-cols-3">
            <Button
              onClick={() => {
                const hasSource =
                  config.useSynthetic || config.useReal || (config.useUploads && uploads.length > 0)
                if (!hasSource) {
                  toast.error("No training data", { description: "Enable a dataset source first." })
                  return
                }
                onGoToTrain()
              }}
              className="w-full bg-emerald-600 font-semibold text-white hover:bg-emerald-500"
              size="lg"
              data-testid="goto-train"
            >
              Start training →
            </Button>
            <Button
              onClick={handleDownloadModel}
              disabled={exportingKit}
              variant="outline"
              size="lg"
              className="w-full gap-2"
              data-testid="download-model"
            >
              {exportingKit ? (
                <>
                  <span
                    className="size-4 animate-spin rounded-full border-2 border-emerald-500/40 border-t-emerald-400"
                    aria-hidden
                  />
                  Packaging…
                </>
              ) : (
                <>
                  <Package className="size-4" aria-hidden />
                  Download model (.html)
                </>
              )}
            </Button>
            <Button
              onClick={handleDownloadPytorch}
              disabled={exportingPy}
              variant="outline"
              size="lg"
              className="w-full gap-2"
              data-testid="download-python"
            >
              {exportingPy ? (
                <>
                  <span
                    className="size-4 animate-spin rounded-full border-2 border-emerald-500/40 border-t-emerald-400"
                    aria-hidden
                  />
                  Building…
                </>
              ) : (
                <>
                  <FileCode2 className="size-4" aria-hidden />
                  Download Python (PyTorch)
                </>
              )}
            </Button>
          </div>
          <p className="flex items-start justify-center gap-1 text-center text-[10px] leading-relaxed text-muted-foreground">
            <span>{TOOLTIPS.exportModel}</span>
          </p>
        </div>
      </SectionCard>
    </div>
  )
}
