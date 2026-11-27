"use client"

// ============================================================
// DiffusionLab — live training charts (loss / grad norm / lr)
// ============================================================

import { useMemo } from "react"
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts"
import type { TrainPoint } from "@/store/lab-store"

function downsample(points: TrainPoint[], max = 500): TrainPoint[] {
  if (points.length <= max) return points
  const stride = Math.ceil(points.length / max)
  const out = points.filter((_, i) => i % stride === 0)
  if (out[out.length - 1] !== points[points.length - 1]) out.push(points[points.length - 1])
  return out
}

const tooltipStyle = {
  backgroundColor: "hsl(var(--card))",
  border: "1px solid hsl(var(--border))",
  borderRadius: "8px",
  fontSize: "11px",
  fontFamily: "var(--font-mono, monospace)",
}

export function LossChart({ points }: { points: TrainPoint[] }) {
  const data = useMemo(() => downsample(points), [points])
  if (data.length < 2) {
    return <div className="flex h-48 items-center justify-center text-xs text-muted-foreground">waiting for training…</div>
  }
  return (
    <div className="h-48 w-full" data-testid="loss-chart">
      <ResponsiveContainer>
        <LineChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: -18 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" opacity={0.4} />
          <XAxis
            dataKey="step"
            tick={{ fontSize: 10, fill: "hsl(var(--muted-foreground))" }}
            stroke="hsl(var(--border))"
          />
          <YAxis
            tick={{ fontSize: 10, fill: "hsl(var(--muted-foreground))" }}
            stroke="hsl(var(--border))"
            domain={["auto", "auto"]}
          />
          <Tooltip contentStyle={tooltipStyle} labelFormatter={(v) => `step ${v}`} />
          <Line
            type="monotone"
            dataKey="loss"
            stroke="hsl(var(--muted-foreground))"
            strokeWidth={1}
            dot={false}
            opacity={0.45}
            name="loss"
            isAnimationActive={false}
          />
          <Line
            type="monotone"
            dataKey="ema"
            stroke="#10b981"
            strokeWidth={1.8}
            dot={false}
            name="EMA loss"
            isAnimationActive={false}
          />
          <Line
            type="monotone"
            dataKey="val"
            stroke="#f59e0b"
            strokeWidth={1.2}
            strokeDasharray="4 3"
            dot={false}
            name="validation"
            connectNulls
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

export function GradNormChart({ points }: { points: TrainPoint[] }) {
  const data = useMemo(() => downsample(points), [points])
  if (data.length < 2) {
    return <div className="flex h-32 items-center justify-center text-xs text-muted-foreground">—</div>
  }
  return (
    <div className="h-32 w-full">
      <ResponsiveContainer>
        <LineChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: -18 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" opacity={0.4} />
          <XAxis
            dataKey="step"
            tick={{ fontSize: 10, fill: "hsl(var(--muted-foreground))" }}
            stroke="hsl(var(--border))"
          />
          <YAxis
            tick={{ fontSize: 10, fill: "hsl(var(--muted-foreground))" }}
            stroke="hsl(var(--border))"
          />
          <Tooltip contentStyle={tooltipStyle} labelFormatter={(v) => `step ${v}`} />
          <Line
            type="monotone"
            dataKey="gradNorm"
            stroke="#f43f5e"
            strokeWidth={1.4}
            dot={false}
            name="grad norm"
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

export function LrChart({ points }: { points: TrainPoint[] }) {
  const data = useMemo(() => downsample(points), [points])
  if (data.length < 2) {
    return <div className="flex h-24 items-center justify-center text-xs text-muted-foreground">—</div>
  }
  return (
    <div className="h-24 w-full">
      <ResponsiveContainer>
        <LineChart data={data} margin={{ top: 6, right: 8, bottom: 0, left: -18 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" opacity={0.4} />
          <XAxis
            dataKey="step"
            tick={{ fontSize: 10, fill: "hsl(var(--muted-foreground))" }}
            stroke="hsl(var(--border))"
          />
          <YAxis
            tick={{ fontSize: 10, fill: "hsl(var(--muted-foreground))" }}
            stroke="hsl(var(--border))"
            tickFormatter={(v: number) => v.toExponential(0)}
          />
          <Tooltip contentStyle={tooltipStyle} labelFormatter={(v) => `step ${v}`} />
          <Line
            type="monotone"
            dataKey="lr"
            stroke="#8b5cf6"
            strokeWidth={1.4}
            dot={false}
            name="learning rate"
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}
