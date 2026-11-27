"use client"

// ============================================================
// DiffusionLab — architecture diagram + noise schedule preview
// One compact data-flow diagram per architecture family.
// ============================================================

import { useMemo } from "react"
import type { LabConfig, ArchitectureId } from "@/lib/diffusion/types"

/* ---------------- U-Net (original) ---------------- */

function UnetFlow({ config }: { config: LabConfig }) {
  const levels = config.model.channelMult.length
  const items = useMemo(() => {
    const out: { label: string; ch: number; res: number; attn: boolean; kind: "in" | "down" | "mid" | "up" | "out" }[] = []
    const m = config.model
    out.push({ label: "input", ch: m.channels, res: m.imgSize, attn: false, kind: "in" })
    for (let i = 0; i < levels; i++) {
      const ch = m.baseCh * m.channelMult[i]
      const res = m.imgSize / 2 ** i
      out.push({ label: `d${i}`, ch, res, attn: m.attnLevels[i], kind: "down" })
    }
    out.push({ label: "mid", ch: m.baseCh * m.channelMult[levels - 1], res: m.imgSize / 2 ** (levels - 1), attn: m.midAttn, kind: "mid" })
    for (let i = levels - 1; i >= 0; i--) {
      const ch = m.baseCh * m.channelMult[i]
      const res = m.imgSize / 2 ** i
      out.push({ label: `u${i}`, ch, res, attn: m.attnLevels[i], kind: "up" })
    }
    out.push({ label: "out", ch: m.channels, res: m.imgSize, attn: false, kind: "out" })
    return out
  }, [config, levels])

  const colors: Record<string, string> = {
    in: "bg-sky-500/15 border-sky-500/40 text-sky-300",
    down: "bg-emerald-500/15 border-emerald-500/40 text-emerald-300",
    mid: "bg-violet-500/15 border-violet-500/40 text-violet-300",
    up: "bg-amber-500/15 border-amber-500/40 text-amber-300",
    out: "bg-rose-500/15 border-rose-500/40 text-rose-300",
  }

  return (
    <div className="rounded-lg border border-border/60 bg-background/40 p-3">
      <div className="mb-2 flex items-center justify-between">
        <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">Data flow</span>
        <span className="font-mono text-[9px] text-muted-foreground">{levels} levels · skip connections U-shaped</span>
      </div>
      <div className="flex flex-wrap items-center gap-1">
        {items.map((it, i) => (
          <div key={i} className="flex items-center gap-1">
            <div
              className={`rounded border px-2 py-1.5 text-center ${colors[it.kind]}`}
              title={`${it.label}: ${it.ch} channels @ ${it.res}×${it.res}`}
            >
              <div className="font-mono text-[9px] font-bold">{it.ch}ch</div>
              <div className="font-mono text-[8px] opacity-80">
                {it.res}px{it.attn ? " ·attn" : ""}
              </div>
            </div>
            {i < items.length - 1 && (
              <span className="text-[9px] text-muted-foreground">
                {it.kind === "down" && items[i + 1].kind === "down" ? "↓2" : it.kind === "up" && items[i + 1].kind === "up" ? "↑2" : "→"}
              </span>
            )}
          </div>
        ))}
      </div>
    </div>
  )
}

/* ---------------- hybrid diagrams ---------------- */

function Box({ children, tone, title }: { children: React.ReactNode; tone: string; title?: string }) {
  return (
    <div
      className={`rounded border px-2 py-1.5 text-center ${tone}`}
      title={title}
    >
      {children}
    </div>
  )
}

const TONES = {
  ar: "bg-violet-500/15 border-violet-500/40 text-violet-300",
  dit: "bg-emerald-500/15 border-emerald-500/40 text-emerald-300",
  mlp: "bg-amber-500/15 border-amber-500/40 text-amber-300",
  tokens: "bg-sky-500/15 border-sky-500/40 text-sky-300",
  out: "bg-rose-500/15 border-rose-500/40 text-rose-300",
  gate: "bg-fuchsia-500/15 border-fuchsia-500/40 text-fuchsia-300",
  d: "bg-orange-500/15 border-orange-500/40 text-orange-300",
}

function Arrow({ label }: { label?: string }) {
  return (
    <span className="flex shrink-0 items-center gap-0.5 text-[9px] text-muted-foreground">
      {label && <span className="font-mono">{label}</span>}
      <span aria-hidden>→</span>
    </span>
  )
}

function Row({ label, hint, children }: { label: string; hint: string; children: React.ReactNode }) {
  return (
    <div className="rounded-lg border border-border/60 bg-background/40 p-3">
      <div className="mb-2 flex items-center justify-between gap-2">
        <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">{label}</span>
        <span className="font-mono text-[9px] text-muted-foreground">{hint}</span>
      </div>
      <div className="flex flex-wrap items-center gap-1.5">{children}</div>
    </div>
  )
}

function TransDiffFlow({ config }: { config: LabConfig }) {
  const hy = config.model.hybrid
  return (
    <Row label="Data flow" hint={`AR ${hy.arDepth} blk · DiT ${hy.depth} blk · flow matching`}>
      <Box tone={TONES.tokens} title="class/image semantics → quantized token grid">
        <div className="text-[9px] font-bold">semantic tokens</div>
        <div className="font-mono text-[8px] opacity-80">grid + BOS</div>
      </Box>
      <Arrow />
      <Box tone={TONES.ar} title="causal transformer — autoregressive token model">
        <div className="text-[9px] font-bold">Stage A</div>
        <div className="font-mono text-[8px] opacity-80">AR {hy.width}d ×{hy.arDepth}</div>
      </Box>
      <Arrow label="cross-attn" />
      <Box tone={TONES.dit} title="DiT decoder with adaLN timestep conditioning">
        <div className="text-[9px] font-bold">Stage B</div>
        <div className="font-mono text-[8px] opacity-80">DiT {hy.width}d ×{hy.depth}</div>
      </Box>
      <Arrow label="Euler" />
      <Box tone={TONES.out}>
        <div className="text-[9px] font-bold">image</div>
        <div className="font-mono text-[8px] opacity-80">v-field ∫dt</div>
      </Box>
    </Row>
  )
}

function HartFlow({ config }: { config: LabConfig }) {
  const hy = config.model.hybrid
  return (
    <Row label="Data flow" hint={`AR ${hy.arDepth} blk · MLP ${2 * hy.width}d · 8-step refine`}>
      <Box tone={TONES.tokens} title="image → quantized token grid + continuous residual">
        <div className="text-[9px] font-bold">tokens + residual</div>
        <div className="font-mono text-[8px] opacity-80">discrete | continuous</div>
      </Box>
      <Arrow />
      <Box tone={TONES.ar} title="scalable AR transformer over discrete tokens">
        <div className="text-[9px] font-bold">AR transformer</div>
        <div className="font-mono text-[8px] opacity-80">{hy.width}d ×{hy.arDepth}</div>
      </Box>
      <Arrow label="cond" />
      <Box tone={TONES.mlp} title="tiny residual diffusion MLP — 8 denoising steps">
        <div className="text-[9px] font-bold">residual MLP</div>
        <div className="font-mono text-[8px] opacity-80">{2 * hy.width}d · 8 steps</div>
      </Box>
      <Arrow label="+" />
      <Box tone={TONES.out} title="coarse structure + refined residual">
        <div className="text-[9px] font-bold">image</div>
        <div className="font-mono text-[8px] opacity-80">coarse + detail</div>
      </Box>
    </Row>
  )
}

function HiDiTFlow({ config }: { config: LabConfig }) {
  const hy = config.model.hybrid
  const size = config.model.imgSize
  const pLat = size <= 8 ? 2 : size <= 16 ? 4 : 8
  const pPix = pLat / 2
  const Nlat = (size / pLat) ** 2
  const Npix = (size / pPix) ** 2
  return (
    <Row label="Data flow" hint={`shared DiT ${hy.depth} blk · gate τ=${hy.tau.toFixed(2)}`}>
      <Box tone={TONES.tokens} title="coarse patch stream — always active">
        <div className="text-[9px] font-bold">latent stream</div>
        <div className="font-mono text-[8px] opacity-80">{Nlat} tokens</div>
      </Box>
      <Box tone={TONES.gate} title={`pixel stream injected when t/T < ${hy.tau.toFixed(2)}`}>
        <div className="text-[9px] font-bold">pixel stream</div>
        <div className="font-mono text-[8px] opacity-80">{Npix} tok · t&lt;τ</div>
      </Box>
      <Arrow label="concat" />
      <Box tone={TONES.dit} title="ONE shared backbone over both streams">
        <div className="text-[9px] font-bold">shared DiT</div>
        <div className="font-mono text-[8px] opacity-80">{hy.width}d ×{hy.depth}</div>
      </Box>
      <Arrow label="2 heads" />
      <Box tone={TONES.out} title="latent head + sub-pixel detail head">
        <div className="text-[9px] font-bold">ε estimate</div>
        <div className="font-mono text-[8px] opacity-80">main + detail</div>
      </Box>
    </Row>
  )
}

function LaTTEFlow({ config }: { config: LabConfig }) {
  const hy = config.model.hybrid
  return (
    <Row label="Data flow" hint={`${hy.groups} expert groups · only 1 active per step`}>
      <Box tone={TONES.tokens} title="patchified noise + positional embedding">
        <div className="text-[9px] font-bold">input tokens</div>
        <div className="font-mono text-[8px] opacity-80">shared context</div>
      </Box>
      <Arrow />
      <div className="flex flex-col gap-1">
        {Array.from({ length: hy.groups }).map((_, k) => (
          <Box key={k} tone={k === 0 ? TONES.dit : TONES.ar} title={`group ${k}: t ∈ [${k / hy.groups}, ${(k + 1) / hy.groups})`}>
            <div className="text-[8px] font-bold">group {k}</div>
            <div className="font-mono text-[8px] opacity-80">
              t∈[{(k / hy.groups).toFixed(1)}, {((k + 1) / hy.groups).toFixed(1)})
            </div>
          </Box>
        ))}
      </div>
      <Arrow label="v(x,t)" />
      <Box tone={TONES.out}>
        <div className="text-[9px] font-bold">velocity</div>
        <div className="font-mono text-[8px] opacity-80">flow Euler</div>
      </Box>
    </Row>
  )
}

function GadFlow({ config }: { config: LabConfig }) {
  const hy = config.model.hybrid
  return (
    <Row label="Data flow" hint={`single U-Net · λ=${hy.advWeight.toFixed(2)} adversarial`}>
      <Box tone={TONES.tokens} title="noisy input x_t">
        <div className="text-[9px] font-bold">x_t + t</div>
        <div className="font-mono text-[8px] opacity-80">noisy latent</div>
      </Box>
      <Arrow />
      <Box tone={TONES.dit} title="one shared U-Net backbone">
        <div className="text-[9px] font-bold">shared U-Net</div>
        <div className="font-mono text-[8px] opacity-80">encoder·mid·decoder</div>
      </Box>
      <Arrow label="ε̂" />
      <Box tone={TONES.out} title="generator head — diffusion loss">
        <div className="text-[9px] font-bold">G head</div>
        <div className="font-mono text-[8px] opacity-80">ε prediction</div>
      </Box>
      <Arrow label="x̂₀ vs x₀" />
      <Box tone={TONES.d} title="discriminator head on the same backbone — real/fake logit">
        <div className="text-[9px] font-bold">D head</div>
        <div className="font-mono text-[8px] opacity-80">real/fake logit</div>
      </Box>
    </Row>
  )
}

export function ArchitectureViz({ config }: { config: LabConfig }) {
  const arch = (config.model.architecture || "unet") as ArchitectureId
  if (arch === "transdiff") return <TransDiffFlow config={config} />
  if (arch === "hart") return <HartFlow config={config} />
  if (arch === "hidit") return <HiDiTFlow config={config} />
  if (arch === "latteflow") return <LaTTEFlow config={config} />
  if (arch === "gad") return <GadFlow config={config} />
  return <UnetFlow config={config} />
}

export function SchedulePreview({ config }: { config: LabConfig }) {
  const points = useMemo(() => {
    const T = config.diffusion.timesteps
    const beta: number[] = []
    const ab: number[] = [1]
    if (config.diffusion.betaSchedule === "linear") {
      for (let t = 1; t <= T; t++)
        beta.push(config.diffusion.betaStart + ((config.diffusion.betaEnd - config.diffusion.betaStart) * (t - 1)) / (T - 1))
    } else if (config.diffusion.betaSchedule === "quadratic") {
      const a = Math.sqrt(config.diffusion.betaStart)
      const b = Math.sqrt(config.diffusion.betaEnd)
      for (let t = 1; t <= T; t++) {
        const v = a + ((b - a) * (t - 1)) / (T - 1)
        beta.push(v * v)
      }
    } else {
      const f = (t: number) => Math.pow(Math.cos(((t / T + 0.008) / 1.008) * (Math.PI / 2)), 2)
      const f0 = f(0)
      let prev = 1
      for (let t = 1; t <= T; t++) {
        const abT = Math.max(0.001, f(t) / f0)
        beta.push(Math.min(0.999, 1 - abT / prev))
        prev = abT
      }
    }
    for (let t = 1; t <= T; t++) ab.push(ab[t - 1] * (1 - beta[t - 1]))
    const n = 64
    const step = Math.max(1, Math.floor(T / n))
    const out: { t: number; ab: number; beta: number }[] = []
    for (let t = 0; t <= T; t += step) {
      out.push({ t, ab: ab[t] ?? 1, beta: beta[t - 1] ?? 0 })
    }
    return out
  }, [config.diffusion])

  const arch = (config.model.architecture || "unet") as ArchitectureId
  const isFlow = arch === "transdiff" || arch === "latteflow"

  const maxAb = 1
  return (
    <div className="rounded-lg border border-border/60 bg-background/40 p-3">
      <div className="mb-2 flex items-center justify-between">
        <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
          Signal ᾱₜ across t
        </span>
        <span className="font-mono text-[9px] text-muted-foreground">
          {isFlow ? "flow arch: schedule affects HART's MLP only" : "how much of x₀ survives at each step"}
        </span>
      </div>
      <div className="flex h-16 items-end gap-[1px]">
        {points.map((p, i) => (
          <div
            key={i}
            className="flex-1 rounded-t bg-emerald-500/60"
            style={{ height: `${(p.ab / maxAb) * 100}%` }}
            title={`t=${p.t} · ᾱ=${p.ab.toFixed(4)} · β=${p.beta.toFixed(5)}`}
          />
        ))}
      </div>
      <div className="mt-1 flex justify-between font-mono text-[9px] text-muted-foreground">
        <span>t=0 (clean)</span>
        <span>t={config.diffusion.timesteps} (pure noise)</span>
      </div>
    </div>
  )
}
