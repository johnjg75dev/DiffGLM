import { NextResponse } from "next/server";
import { db } from "@/lib/db";

const EXPERIMENT_SELECT = {
  id: true,
  name: true,
  status: true,
  config: true,
  metrics: true,
  qualityScore: true,
  finalLoss: true,
  steps: true,
  simSeconds: true,
  paramsTotal: true,
  createdAt: true,
} as const;

export async function GET() {
  try {
    // the weights/uploads blobs are intentionally excluded from the list —
    // fetch /api/experiments/[id] for a single run's restorable payload
    const experiments = await db.experiment.findMany({
      orderBy: { createdAt: "desc" },
      select: EXPERIMENT_SELECT,
    });

    return NextResponse.json({ experiments });
  } catch {
    return NextResponse.json({ error: "internal error" }, { status: 500 });
  }
}

const MAX_BLOB_BYTES = 12 * 1024 * 1024; // 12 MB per blob — plenty for toy models

function decodeB64(b64: unknown): Uint8Array<ArrayBuffer> | null {
  if (typeof b64 !== "string" || b64.length === 0) return null;
  const buf = Buffer.from(b64, "base64");
  if (buf.length > MAX_BLOB_BYTES) return null;
  const out = new Uint8Array(new ArrayBuffer(buf.length));
  out.set(buf);
  return out;
}

export async function POST(req: Request) {
  try {
    const body = await req.json();

    const {
      name, status, config, metrics, qualityScore, finalLoss, steps,
      simSeconds, paramsTotal, weightsB64, uploadsB64,
    } = body ?? {};

    if (typeof name !== "string" || name.trim().length === 0) {
      return NextResponse.json({ error: "name must be a non-empty string" }, { status: 400 });
    }
    if (typeof status !== "string" || status.trim().length === 0) {
      return NextResponse.json({ error: "status must be a string" }, { status: 400 });
    }
    if (typeof config !== "string" || !config.startsWith("{")) {
      return NextResponse.json({ error: "config must be a JSON string starting with '{'" }, { status: 400 });
    }
    if (typeof metrics !== "string") {
      return NextResponse.json({ error: "metrics must be a string" }, { status: 400 });
    }
    if (typeof qualityScore !== "number" || !Number.isFinite(qualityScore) || qualityScore < 0 || qualityScore > 1) {
      return NextResponse.json({ error: "qualityScore must be a number between 0 and 1" }, { status: 400 });
    }
    if (typeof steps !== "number" || !Number.isInteger(steps) || steps < 0) {
      return NextResponse.json({ error: "steps must be a non-negative integer" }, { status: 400 });
    }
    if (typeof simSeconds !== "number" || !Number.isInteger(simSeconds) || simSeconds < 0) {
      return NextResponse.json({ error: "simSeconds must be a non-negative integer" }, { status: 400 });
    }
    if (typeof paramsTotal !== "number" || !Number.isFinite(paramsTotal)) {
      return NextResponse.json({ error: "paramsTotal must be a number" }, { status: 400 });
    }

    const coercedFinalLoss =
      finalLoss === null || finalLoss === undefined ? null : Number(finalLoss);

    if (coercedFinalLoss !== null && !Number.isFinite(coercedFinalLoss)) {
      return NextResponse.json({ error: "finalLoss must be a number or null" }, { status: 400 });
    }

    const weights = decodeB64(weightsB64);
    const uploadsData = decodeB64(uploadsB64);

    const experiment = await db.experiment.create({
      data: {
        name: name.trim(),
        status: status.trim(),
        config,
        metrics,
        qualityScore,
        finalLoss: coercedFinalLoss,
        steps,
        simSeconds,
        paramsTotal,
        ...(weights ? { weights } : {}),
        ...(uploadsData ? { uploadsData } : {}),
      },
      select: EXPERIMENT_SELECT,
    });

    return NextResponse.json({ experiment }, { status: 201 });
  } catch (error) {
    // Invalid JSON body
    if (error instanceof SyntaxError) {
      return NextResponse.json({ error: "invalid JSON body" }, { status: 400 });
    }
    return NextResponse.json({ error: "internal error" }, { status: 500 });
  }
}
