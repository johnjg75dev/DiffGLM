"use client"

// ============================================================
// DiffusionLab — canvas-based sample rendering components
// ============================================================

import { useEffect, useRef } from "react"
import { renderGrid, renderStrip, type TensorShape } from "@/lib/diffusion/render"
import { cn } from "@/lib/utils"

export function SampleGrid({
  tensor,
  n,
  shape,
  upscale = 8,
  className,
  maxWidth = 420,
  label,
}: {
  tensor: Float32Array | null
  n: number
  shape: TensorShape
  upscale?: number
  className?: string
  maxWidth?: number
  label?: string
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    if (ref.current) renderGrid(ref.current, tensor, n, shape, { upscale })
  }, [tensor, n, shape.c, shape.h, shape.w, upscale])
  if (!tensor || n === 0) {
    return (
      <div
        className={cn(
          "flex min-h-24 items-center justify-center rounded-lg border border-dashed border-border/60 bg-background/40 p-6 text-center text-[11px] text-muted-foreground",
          className,
        )}
      >
        {label ?? "no samples yet"}
      </div>
    )
  }
  return (
    <canvas
      ref={ref}
      className={cn("w-full rounded-lg border border-border/60 bg-background/40", className)}
      style={{ maxWidth, imageRendering: "pixelated" }}
      aria-label={label ?? "generated samples"}
    />
  )
}

export function SampleStrip({
  tensor,
  points,
  shape,
  upscale = 6,
  className,
  label,
}: {
  tensor: Float32Array | null
  points: number
  shape: TensorShape
  upscale?: number
  className?: string
  label?: string
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    if (ref.current) renderStrip(ref.current, tensor, points, shape, { upscale })
  }, [tensor, points, shape.c, shape.h, shape.w, upscale])
  if (!tensor || points === 0) {
    return (
      <div
        className={cn(
          "flex min-h-16 items-center justify-center rounded-lg border border-dashed border-border/60 bg-background/40 px-4 py-3 text-center text-[11px] text-muted-foreground",
          className,
        )}
      >
        {label ?? "—"}
      </div>
    )
  }
  return (
    <canvas
      ref={ref}
      className={cn("w-full rounded-lg border border-border/60 bg-background/40", className)}
      style={{ imageRendering: "pixelated" }}
      aria-label={label ?? "denoising progression"}
    />
  )
}
