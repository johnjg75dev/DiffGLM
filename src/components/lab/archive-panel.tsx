"use client"

// ============================================================
// DiffusionLab — Experiment archive (saved runs + comparison)
// Reload restores the configuration; Restore brings the run back
// with its trained weights — resume training or run inference.
// ============================================================

import { useCallback, useEffect, useState } from "react"
import { toast } from "sonner"
import { Archive, History, Loader2, RotateCcw, Trash2, UploadCloud } from "lucide-react"
import { Button } from "@/components/ui/button"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { SectionCard } from "./primitives"
import { useLabStore } from "@/store/lab-store"
import type { LabConfig } from "@/lib/diffusion/types"
import { fmtParams, fmtTime } from "@/lib/diffusion/types"

interface ExperimentRecord {
  id: string
  name: string
  status: string
  config: string
  metrics: string
  qualityScore: number
  finalLoss: number | null
  steps: number
  simSeconds: number
  paramsTotal: number
  createdAt: string
}

interface RunMetrics {
  valLoss?: number | null
  finalLoss?: number | null
}

interface ParsedExperiment extends Omit<ExperimentRecord, "config" | "metrics"> {
  config: LabConfig | null
  metrics: RunMetrics | null
}

const ARCH_LABELS: Record<string, string> = {
  unet: "U-Net",
  transdiff: "TransDiff",
  hart: "HART",
  hidit: "Hi-DiT",
  latteflow: "LaTtE-Flow",
  gad: "GAD",
}

export function ArchivePanel({ onGoToTrain, onGoToEvaluate }: { onGoToTrain: () => void; onGoToEvaluate: () => void }) {
  const loadConfig = useLabStore((s) => s.loadConfig)
  const engineStatus = useLabStore((s) => s.engine.status)
  const [records, setRecords] = useState<ParsedExperiment[]>([])
  const [loading, setLoading] = useState(true)
  const [restoringId, setRestoringId] = useState<string | null>(null)

  const refresh = useCallback(async () => {
    setLoading(true)
    try {
      const r = await fetch("/api/experiments")
      const d = await r.json()
      const parsed: ParsedExperiment[] = (d.experiments ?? []).map((e: ExperimentRecord) => {
        let cfg: LabConfig | null = null
        let met: RunMetrics | null = null
        try {
          cfg = JSON.parse(e.config) as LabConfig
        } catch {
          cfg = null
        }
        try {
          met = JSON.parse(e.metrics)
        } catch {
          met = null
        }
        return { ...e, config: cfg, metrics: met }
      })
      setRecords(parsed)
    } catch {
      toast.error("Failed to load archive")
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    refresh()
  }, [refresh])

  const remove = async (id: string) => {
    try {
      const r = await fetch(`/api/experiments/${id}`, { method: "DELETE" })
      if (!r.ok) throw new Error()
      setRecords((rs) => rs.filter((r2) => r2.id !== id))
    } catch {
      toast.error("Delete failed")
    }
  }

  /* full restore: config + trained weights + uploads dataset → engine */
  const restore = async (rec: ParsedExperiment) => {
    const engine = (
      window as unknown as {
        __labEngine?: {
          restoreRun: (e: { name: string; config: LabConfig; weightsB64: string | null; uploadsB64: string | null }) => Promise<void>
        }
      }
    ).__labEngine
    if (!engine?.restoreRun || !rec.config) {
      toast.error("Engine not ready")
      return
    }
    setRestoringId(rec.id)
    try {
      const r = await fetch(`/api/experiments/${rec.id}`)
      if (!r.ok) throw new Error("fetch failed")
      const d = await r.json()
      await engine.restoreRun({
        name: rec.name,
        config: d.experiment.config ? JSON.parse(d.experiment.config) : rec.config,
        weightsB64: d.experiment.weightsB64 ?? null,
        uploadsB64: d.experiment.uploadsB64 ?? null,
      })
      onGoToTrain()
    } catch (err) {
      toast.error("Restore failed", { description: String(err) })
    } finally {
      setRestoringId(null)
    }
  }

  /* config-only reload (no weights) — iterate on the design */
  const reloadConfig = (rec: ParsedExperiment) => {
    if (!rec.config) return
    loadConfig(rec.config)
    toast.success("Configuration loaded", {
      description: "All training parameters restored — tweak in Design or run again in Train.",
    })
  }

  const busy = engineStatus === "running" || engineStatus === "preparing"

  return (
    <SectionCard
      title="Experiment archive"
      icon={Archive}
      right={
        <Button variant="outline" size="sm" onClick={refresh} className="h-7 gap-1.5 text-[11px]">
          <RotateCcw className="size-3" aria-hidden /> refresh
        </Button>
      }
    >
      <div className="space-y-3">
        <p className="text-[11px] leading-relaxed text-muted-foreground">
          Completed runs are archived with their full configuration, metrics, trained weights and
          upload datasets. <span className="font-medium text-foreground">Restore</span> brings a run
          back exactly as it finished — resume training from its last step, or jump straight to
          inference in Evaluate. <span className="font-medium text-foreground">Reload</span> restores
          just the training parameters into Design.
        </p>
        {loading ? (
          <div className="py-10 text-center text-xs text-muted-foreground">loading…</div>
        ) : records.length === 0 ? (
          <div className="flex min-h-32 items-center justify-center rounded-lg border border-dashed border-border/60 text-xs text-muted-foreground">
            no archived runs yet — finish a training to see it here
          </div>
        ) : (
          <div className="max-h-[560px] overflow-y-auto rounded-lg border border-border/60">
            <Table>
              <TableHeader className="sticky top-0 bg-card/95 backdrop-blur-sm">
                <TableRow>
                  <TableHead className="text-[10px] uppercase">Run</TableHead>
                  <TableHead className="text-[10px] uppercase">Arch</TableHead>
                  <TableHead className="text-[10px] uppercase">Params</TableHead>
                  <TableHead className="text-[10px] uppercase">Steps</TableHead>
                  <TableHead className="text-[10px] uppercase">Loss</TableHead>
                  <TableHead className="text-[10px] uppercase">Val</TableHead>
                  <TableHead className="text-[10px] uppercase">Time</TableHead>
                  <TableHead className="w-56 text-[10px] uppercase"></TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {records.map((r) => {
                  const archId = r.config?.model?.architecture || "unet"
                  return (
                    <TableRow key={r.id}>
                      <TableCell>
                        <div className="font-mono text-xs">{r.name}</div>
                        <div className="text-[10px] text-muted-foreground">
                          {new Date(r.createdAt).toLocaleString()} ·{" "}
                          {r.status === "completed" ? (
                            <span className="text-emerald-400">completed</span>
                          ) : (
                            <span className="text-rose-400">{r.status}</span>
                          )}
                        </div>
                      </TableCell>
                      <TableCell>
                        <div className="font-mono text-[11px]">{ARCH_LABELS[archId] ?? archId}</div>
                        <div className="text-[10px] text-muted-foreground">
                          {r.config?.model ? `${r.config.model.imgSize}px · ${hybridSummary(r.config)}` : ""}
                        </div>
                      </TableCell>
                      <TableCell>
                        <div className="font-mono text-[11px]">{fmtParams(r.paramsTotal)}</div>
                        <div className="text-[10px] text-muted-foreground">params</div>
                      </TableCell>
                      <TableCell className="font-mono text-[11px]">{r.steps.toLocaleString()}</TableCell>
                      <TableCell className="font-mono text-[11px] text-emerald-400">
                        {r.finalLoss !== null ? r.finalLoss.toFixed(4) : "—"}
                      </TableCell>
                      <TableCell className="font-mono text-[11px] text-amber-400">
                        {r.metrics?.valLoss != null ? r.metrics.valLoss.toFixed(4) : "—"}
                      </TableCell>
                      <TableCell className="font-mono text-[11px] text-muted-foreground">
                        {fmtTime(r.simSeconds)}
                      </TableCell>
                      <TableCell>
                        <div className="flex gap-1">
                          <Button
                            variant="outline"
                            size="sm"
                            disabled={busy || restoringId !== null}
                            className="h-7 gap-1 px-2 text-[10px]"
                            onClick={() => restore(r)}
                            data-testid={`restore-${r.id}`}
                          >
                            {restoringId === r.id ? (
                              <Loader2 className="size-3 animate-spin" aria-hidden />
                            ) : (
                              <History className="size-3" aria-hidden />
                            )}
                            restore
                          </Button>
                          {r.config?.model && (
                            <Button
                              variant="outline"
                              size="sm"
                              className="h-7 px-2 text-[10px]"
                              onClick={() => reloadConfig(r)}
                            >
                              reload
                            </Button>
                          )}
                          <Button
                            variant="outline"
                            size="sm"
                            className="h-7 px-2 text-rose-400 hover:text-rose-300"
                            onClick={() => remove(r.id)}
                            aria-label={`delete ${r.name}`}
                          >
                            <Trash2 className="size-3" aria-hidden />
                          </Button>
                        </div>
                      </TableCell>
                    </TableRow>
                  )
                })}
              </TableBody>
            </Table>
          </div>
        )}
        <p className="flex items-center gap-1.5 text-[10px] text-muted-foreground">
          <UploadCloud className="size-3" aria-hidden />
          Restored runs can resume training (Train → Continue) or generate images immediately (Evaluate).
        </p>
      </div>
    </SectionCard>
  )
}

function hybridSummary(cfg: LabConfig): string {
  const m = cfg.model
  if (!m.architecture || m.architecture === "unet") {
    return `${m.channelMult.join("×")} · ${m.baseCh}ch`
  }
  const hy = m.hybrid
  return `${hy.width}d · ${hy.depth} blk${hy.groups ? ` · ${hy.groups} groups` : ""}`
}
