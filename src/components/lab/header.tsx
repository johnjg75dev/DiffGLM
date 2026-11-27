"use client"

// ============================================================
// DiffusionLab — sticky header with brand, run name, live stats
// ============================================================

import { useTheme } from "next-themes"
import { Activity, Archive, FlaskConical, Moon, Play, Sparkles, Sun } from "lucide-react"
import { Input } from "@/components/ui/input"
import { useLabStore } from "@/store/lab-store"
import { computeArchStats, getPreset } from "@/lib/diffusion/types"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"

export function LabHeader({
  tab,
  onTabChange,
}: {
  tab: string
  onTabChange: (t: string) => void
}) {
  const config = useLabStore((s) => s.config)
  const setExperimentName = useLabStore((s) => s.setExperimentName)
  const engine = useLabStore((s) => s.engine)
  const arch = computeArchStats(config)
  const presetName = config.presetId === "custom" ? "Custom" : (getPreset(config.presetId)?.name ?? "Custom")

  const { resolvedTheme, setTheme } = useTheme()

  return (
    <header className="sticky top-0 z-40 border-b border-border/60 bg-background/85 backdrop-blur-md">
      <div className="mx-auto flex max-w-[1600px] flex-wrap items-center gap-3 px-4 py-3 sm:px-6">
        {/* brand */}
        <div className="flex items-center gap-2.5">
          <div className="flex size-9 items-center justify-center rounded-lg bg-emerald-600 shadow-[0_0_20px_-4px_rgba(16,185,129,0.6)]">
            <Activity className="size-5 text-white" aria-hidden />
          </div>
          <div className="leading-tight">
            <div className="text-sm font-bold tracking-tight">
              DIFFUSION<span className="text-emerald-400">LAB</span>
            </div>
            <div className="text-[10px] text-muted-foreground">real training · in your browser</div>
          </div>
        </div>

        {/* experiment name */}
        <div className="order-3 w-full sm:order-none sm:w-auto sm:flex-1 sm:px-4">
          <Input
            value={config.experimentName}
            onChange={(e) => setExperimentName(e.target.value)}
            className="h-8 border-dashed bg-transparent font-mono text-xs"
            aria-label="Experiment name"
            placeholder="experiment name"
          />
        </div>

        {/* live stats */}
        <div className="flex items-center gap-2">
          {engine.status === "running" && (
            <span className="flex items-center gap-1.5 rounded-md border border-emerald-500/40 bg-emerald-500/10 px-2 py-1 font-mono text-[10px] text-emerald-300">
              <span className="size-1.5 animate-pulse rounded-full bg-emerald-400" aria-hidden />
              {engine.step.toLocaleString()}/{engine.totalSteps.toLocaleString()}
            </span>
          )}
          {engine.status === "completed" && (
            <span className="flex items-center gap-1.5 rounded-md border border-emerald-500/40 bg-emerald-500/10 px-2 py-1 font-mono text-[10px] text-emerald-300">
              trained · loss {engine.finalLoss !== null ? engine.finalLoss.toFixed(3) : "—"}
            </span>
          )}
          <span className="hidden items-center gap-1.5 rounded-md border border-border/60 bg-card/60 px-2 py-1 font-mono text-[10px] text-foreground md:flex">
            {fmtK(arch.unetParams)} <span className="text-muted-foreground">params</span>
          </span>
          <span className="hidden items-center gap-1.5 rounded-md border border-border/60 bg-card/60 px-2 py-1 text-[10px] text-muted-foreground lg:flex">
            <span className="font-mono text-foreground">{presetName}</span>
          </span>
          <button
            onClick={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}
            className="flex size-8 items-center justify-center rounded-md border border-border/60 text-muted-foreground transition-colors hover:text-foreground"
            aria-label="Toggle theme"
          >
            <Sun className="hidden size-3.5 dark:block" aria-hidden />
            <Moon className="block size-3.5 dark:hidden" aria-hidden />
          </button>
        </div>
      </div>

      {/* stage nav */}
      <div className="mx-auto max-w-[1600px] px-4 pb-2 sm:px-6">
        <Tabs value={tab} onValueChange={onTabChange}>
          <TabsList className="grid h-10 w-full max-w-2xl grid-cols-4">
            <TabsTrigger value="design" className="gap-1.5 text-xs sm:text-sm">
              <span className="hidden font-mono text-[9px] text-muted-foreground md:inline">01</span>
              <FlaskConical className="size-3.5" aria-hidden />
              <span className="hidden sm:inline">Design</span>
            </TabsTrigger>
            <TabsTrigger value="train" className="gap-1.5 text-xs sm:text-sm">
              <span className="hidden font-mono text-[9px] text-muted-foreground md:inline">02</span>
              <Play className="size-3.5" aria-hidden />
              <span className="hidden sm:inline">Train</span>
            </TabsTrigger>
            <TabsTrigger value="evaluate" className="gap-1.5 text-xs sm:text-sm">
              <span className="hidden font-mono text-[9px] text-muted-foreground md:inline">03</span>
              <Sparkles className="size-3.5" aria-hidden />
              <span className="hidden sm:inline">Evaluate</span>
            </TabsTrigger>
            <TabsTrigger value="archive" className="gap-1.5 text-xs sm:text-sm">
              <Archive className="size-3.5" aria-hidden />
              <span className="hidden sm:inline">Archive</span>
            </TabsTrigger>
          </TabsList>
        </Tabs>
      </div>
    </header>
  )
}

function fmtK(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}K`
  return `${n}`
}
