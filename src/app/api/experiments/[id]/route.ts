import { NextResponse } from "next/server";
import { db } from "@/lib/db";

export async function GET(
  _req: Request,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await params;

    const experiment = await db.experiment.findUnique({ where: { id } });

    if (!experiment) {
      return NextResponse.json({ error: "not found" }, { status: 404 });
    }

    // weights + uploads ship as base64 so a run can be fully restored
    const weightsB64 = experiment.weights ? Buffer.from(experiment.weights).toString("base64") : null;
    const uploadsB64 = experiment.uploadsData ? Buffer.from(experiment.uploadsData).toString("base64") : null;
    const { weights: _w, uploadsData: _u, ...rest } = experiment;
    return NextResponse.json({ experiment: { ...rest, weightsB64, uploadsB64 } });
  } catch {
    return NextResponse.json({ error: "internal error" }, { status: 500 });
  }
}

export async function DELETE(
  _req: Request,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await params;

    const existing = await db.experiment.findUnique({ where: { id } });

    if (!existing) {
      return NextResponse.json({ error: "not found" }, { status: 404 });
    }

    await db.experiment.delete({ where: { id } });

    return NextResponse.json({ success: true });
  } catch {
    return NextResponse.json({ error: "internal error" }, { status: 500 });
  }
}
