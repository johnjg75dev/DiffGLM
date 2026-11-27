"use client"

// ============================================================
// DiffusionLab — shared UI primitives
// ============================================================

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Slider } from "@/components/ui/slider"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { HelpCircle } from "lucide-react"
import { cn } from "@/lib/utils"
import type { LucideIcon } from "lucide-react"

/** Small info-icon tooltip explaining a configuration option. */
export function InfoTip({ content, className }: { content: string; className?: string }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button
          type="button"
          className={cn(
            "inline-flex size-[18px] shrink-0 items-center justify-center rounded-full text-muted-foreground/50 transition-colors hover:text-emerald-300 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-emerald-500/60",
            className,
          )}
          aria-label="what does this option do?"
          data-testid="info-tip"
        >
          <HelpCircle className="size-3" aria-hidden />
        </button>
      </TooltipTrigger>
      <TooltipContent side="top" className="max-w-[300px] whitespace-normal px-3 py-2 text-left leading-relaxed">
        {content}
      </TooltipContent>
    </Tooltip>
  )
}

export function SectionCard({
  title,
  icon: Icon,
  children,
  className,
  right,
}: {
  title: string
  icon: LucideIcon
  children: React.ReactNode
  className?: string
  right?: React.ReactNode
}) {
  return (
    <Card className={cn("border-border/60 bg-card/60 backdrop-blur-sm", className)}>
      <CardHeader className="pb-3">
        <CardTitle className="flex items-center justify-between gap-2 text-sm font-semibold tracking-wide uppercase">
          <span className="flex items-center gap-2 text-muted-foreground">
            <Icon className="size-4 text-emerald-400" aria-hidden />
            {title}
          </span>
          {right}
        </CardTitle>
      </CardHeader>
      <CardContent className="pt-0">{children}</CardContent>
    </Card>
  )
}

export function SliderRow({
  label,
  value,
  min,
  max,
  step,
  onChange,
  display,
  hint,
  tooltip,
}: {
  label: string
  value: number
  min: number
  max: number
  step: number
  onChange: (v: number) => void
  display: string
  hint?: string
  /** Longer explanation shown in an info-icon tooltip. */
  tooltip?: string
}) {
  return (
    <div className="space-y-1.5" data-testid={`slider-${label}`}>
      <div className="flex items-baseline justify-between gap-2">
        <span className="flex items-center gap-1 text-xs font-medium text-foreground/90">
          {label}
          {tooltip ? <InfoTip content={tooltip} /> : null}
        </span>
        <span className="font-mono text-xs text-emerald-300">{display}</span>
      </div>
      <Slider
        value={[value]}
        min={min}
        max={max}
        step={step}
        onValueChange={(v) => onChange(v[0])}
        aria-label={label}
      />
      {hint ? <p className="text-[10px] leading-tight text-muted-foreground">{hint}</p> : null}
    </div>
  )
}

export function StatTile({
  label,
  value,
  sub,
  tone = "default",
}: {
  label: string
  value: string
  sub?: string
  tone?: "default" | "good" | "warn" | "bad"
}) {
  return (
    <div className="rounded-lg border border-border/60 bg-background/40 p-3">
      <div className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground">{label}</div>
      <div
        className={cn(
          "mt-1 font-mono text-lg font-semibold tabular-nums leading-none",
          tone === "default" && "text-foreground",
          tone === "good" && "text-emerald-400",
          tone === "warn" && "text-amber-400",
          tone === "bad" && "text-rose-400",
        )}
      >
        {value}
      </div>
      {sub ? <div className="mt-1 text-[10px] text-muted-foreground">{sub}</div> : null}
    </div>
  )
}

export function ParamChip({ label, value }: { label: string; value: string }) {
  return (
    <span className="inline-flex items-baseline gap-1.5 rounded-md border border-border/60 bg-background/50 px-2 py-0.5">
      <span className="text-[10px] uppercase tracking-wide text-muted-foreground">{label}</span>
      <span className="font-mono text-[11px] text-foreground">{value}</span>
    </span>
  )
}
