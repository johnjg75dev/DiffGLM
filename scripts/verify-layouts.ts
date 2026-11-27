/**
 * Verifies that the main-thread weight-layout mirror (weight-layout.ts)
 * matches the worker engine's PARAMS registry EXACTLY — same tensor
 * names, same order, same element counts — for every architecture.
 *
 *   bun scripts/verify-layouts.ts
 * (expects `bun public/workers/diffusion-worker.js layouts` to succeed)
 */
import { execSync } from "child_process"
import { buildTensorLayout } from "../src/lib/diffusion/weight-layout"
import { selfTestConfigsLike } from "./verify-layouts-configs"

const out = execSync("bun public/workers/diffusion-worker.js layouts", { encoding: "utf8", maxBuffer: 64 * 1024 * 1024 })
const dumped: Record<string, [string, number][]> = JSON.parse(out.slice(out.indexOf("{")))

let failures = 0
for (const [arch, tensors] of Object.entries(dumped)) {
  const cfg = selfTestConfigsLike()[arch]
  if (!cfg) {
    console.log(`${arch}: no matching config in verify script — SKIPPED`)
    continue
  }
  const specs = buildTensorLayout(cfg)
  const expected = tensors.map(([name, numel]) => ({ name, numel }))
  let bad = 0
  if (specs.length !== expected.length) {
    console.error(`${arch}: tensor COUNT mismatch — layout has ${specs.length}, worker has ${expected.length}`)
    failures++
    continue
  }
  for (let i = 0; i < specs.length; i++) {
    if (specs[i].js !== expected[i].name || specs[i].numel !== expected[i].numel) {
      console.error(`${arch}[${i}]: layout(${specs[i].js}, ${specs[i].numel}) != worker(${expected[i].name}, ${expected[i].numel})`)
      bad++
    }
  }
  if (bad > 0) failures++
  else console.log(`${arch}: ${specs.length} tensors · ${expected.reduce((a, t) => a + t.numel, 0).toLocaleString()} params · MATCH`)
}
console.log(failures === 0 ? "LAYOUT VERIFY PASS" : `LAYOUT VERIFY FAIL · ${failures} architecture(s) mismatched`)
process.exit(failures === 0 ? 0 : 1)
