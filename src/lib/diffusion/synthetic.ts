// ============================================================
// DiffusionLab — synthetic shape dataset generator (main thread)
// Bit-exact port of the Web Worker's generator (same mulberry32
// PRNG, same call sequence, same pixel math) so the Python kit
// and any main-thread consumer get the SAME images the worker
// trains on. Keep in sync with public/workers/diffusion-worker.js.
// ============================================================

function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return function () {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function gauss(rng: () => number): number {
  let u1 = rng()
  while (u1 < 1e-12) u1 = rng()
  const u2 = rng()
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2)
}

function hslToRgb(h: number, s: number, l: number): [number, number, number] {
  h = ((h % 360) + 360) % 360
  const c = (1 - Math.abs(2 * l - 1)) * s
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1))
  const m = l - c / 2
  let r = 0,
    g = 0,
    b = 0
  if (h < 60) {
    r = c
    g = x
  } else if (h < 120) {
    r = x
    g = c
  } else if (h < 180) {
    g = c
    b = x
  } else if (h < 240) {
    g = x
    b = c
  } else if (h < 300) {
    r = x
    b = c
  } else {
    r = c
    b = x
  }
  return [r + m, g + m, b + m]
}

const STAR5: [number, number][] = (() => {
  const pts: [number, number][] = []
  for (let i = 0; i < 10; i++) {
    const r = i % 2 === 0 ? 1 : 0.45
    const a = -Math.PI / 2 + (i * Math.PI) / 5
    pts.push([Math.cos(a) * r, Math.sin(a) * r])
  }
  return pts
})()

function pointInPoly(px: number, py: number, poly: [number, number][]): boolean {
  let inside = false
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0],
      yi = poly[i][1]
    const xj = poly[j][0],
      yj = poly[j][1]
    if (yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) inside = !inside
  }
  return inside
}

interface Shape {
  type: number
  u: number
  v: number
  r: number
  rot: number
  col: [number, number, number]
  aspect: number
}

/**
 * Generate the synthetic shape dataset.
 * Returns NCHW float32 in [-1, 1] — identical to the worker's output.
 */
export function genSynthetic(
  count: number,
  C: number,
  H: number,
  W: number,
  seed: number,
  maxShapes: number,
): Float32Array {
  const rng = mulberry32(seed >>> 0 || 1)
  const out = new Float32Array(count * C * H * W)
  const buf = new Float32Array(C * H * W)
  for (let n = 0; n < count; n++) {
    const style = Math.floor(rng() * 4)
    const hue1 = rng() * 360,
      hue2 = (hue1 + 40 + rng() * 160) % 360
    const c1 = hslToRgb(hue1, 0.35 + rng() * 0.5, 0.35 + rng() * 0.35)
    const c2 = hslToRgb(hue2, 0.35 + rng() * 0.55, 0.3 + rng() * 0.4)
    const cx = 0.3 + rng() * 0.4,
      cy = 0.3 + rng() * 0.4
    const nShapes = 1 + Math.floor(rng() * maxShapes)
    const shapes: Shape[] = []
    for (let s = 0; s < nShapes; s++) {
      shapes.push({
        type: Math.floor(rng() * 9),
        u: 0.15 + rng() * 0.7,
        v: 0.15 + rng() * 0.7,
        r: 0.1 + rng() * 0.28,
        rot: rng() * Math.PI * 2,
        col: hslToRgb(rng() * 360, 0.5 + rng() * 0.45, 0.35 + rng() * 0.4),
        aspect: 0.5 + rng() * 0.9,
      })
    }
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        let r: number, g: number, b: number
        if (style === 0) {
          r = c1[0]
          g = c1[1]
          b = c1[2]
        } else if (style === 1) {
          const t = x / W
          r = c1[0] + (c2[0] - c1[0]) * t
          g = c1[1] + (c2[1] - c1[1]) * t
          b = c1[2] + (c2[2] - c1[2]) * t
        } else if (style === 2) {
          const t = y / H
          r = c1[0] + (c2[0] - c1[0]) * t
          g = c1[1] + (c2[1] - c1[1]) * t
          b = c1[2] + (c2[2] - c1[2]) * t
        } else {
          const dx = x / W - cx,
            dy = y / H - cy
          const t = Math.min(1, Math.sqrt(dx * dx + dy * dy) / 0.7)
          r = c1[0] + (c2[0] - c1[0]) * t
          g = c1[1] + (c2[1] - c1[1]) * t
          b = c1[2] + (c2[2] - c1[2]) * t
        }
        // 2×2 supersampled coverage
        let covR = 0,
          covG = 0,
          covB = 0
        for (let sy = 0; sy < 2; sy++)
          for (let sx = 0; sx < 2; sx++) {
            const px = (x + (sx + 0.5) / 2) / W
            const py = (y + (sy + 0.5) / 2) / H
            let hit: [number, number, number] | null = null
            for (const sh of shapes) {
              const dx = px - sh.u,
                dy = py - sh.v
              const co = Math.cos(-sh.rot),
                si = Math.sin(-sh.rot)
              const lx = ((dx * co - dy * si) / sh.r) * 2
              const ly = ((dx * si + dy * co) / sh.r) * 2
              let inside = false
              switch (sh.type) {
                case 0:
                  inside = lx * lx + ly * ly <= 1
                  break
                case 1: {
                  const d = Math.sqrt(lx * lx + ly * ly)
                  inside = Math.abs(d - 1) <= 0.3
                  break
                }
                case 2:
                  inside = Math.abs(lx) <= 1 && Math.abs(ly) <= 1
                  break
                case 3:
                  inside = Math.abs(lx) <= 1.3 && Math.abs(ly) <= 1.3 * sh.aspect
                  break
                case 4:
                  inside = pointInPoly(lx, ly, [
                    [0, -1.1],
                    [0.95, 0.75],
                    [-0.95, 0.75],
                  ])
                  break
                case 5:
                  inside = pointInPoly(lx, ly, STAR5)
                  break
                case 6:
                  inside =
                    (Math.abs(lx) <= 0.35 && Math.abs(ly) <= 1) ||
                    (Math.abs(lx) <= 1 && Math.abs(ly) <= 0.35)
                  break
                case 7:
                  inside = lx * lx + ly * ly <= 1 && ly >= -0.05
                  break
                case 8:
                  inside = Math.abs(lx) + Math.abs(ly) <= 1
                  break
              }
              if (inside) {
                hit = sh.col
                break
              }
            }
            if (hit) {
              covR += hit[0]
              covG += hit[1]
              covB += hit[2]
            }
          }
        const fr = covR * 0.25,
          fg = covG * 0.25,
          fb = covB * 0.25
        const br = r * (1 - fr) + fr
        const bg = g * (1 - fg) + fg
        const bb = b * (1 - fb) + fb
        // NCHW plane layout — matches the conv pipeline and the canvas renderer
        const o = y * W + x
        if (C === 3) {
          buf[o] = br
          buf[H * W + o] = bg
          buf[2 * H * W + o] = bb
        } else {
          buf[o] = 0.299 * br + 0.587 * bg + 0.114 * bb
        }
      }
    }
    const base = n * C * H * W
    for (let i = 0; i < buf.length; i++) out[base + i] = buf[i] * 2 - 1
  }
  return out
}

export { mulberry32, gauss }
