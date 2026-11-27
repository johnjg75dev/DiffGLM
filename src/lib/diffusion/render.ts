// ============================================================
// DiffusionLab — NCHW tensor → canvas rendering helpers
// ============================================================

export interface TensorShape {
  c: number
  h: number
  w: number
}

/** One NCHW image [c*h*w] → ImageData (grayscale or RGB, [-1,1] → [0,255]). */
export function tensorToImageData(
  data: Float32Array | number[],
  offset: number,
  shape: TensorShape,
  upscale = 1,
): ImageData {
  const { c, h, w } = shape
  const H = h * upscale
  const W = w * upscale
  const img = new ImageData(W, H)
  const px = new Uint8ClampedArray(W * H * 4)
  const n = h * w
  if (c >= 3) {
    for (let y = 0; y < H; y++) {
      const sy = Math.floor(y / upscale)
      for (let x = 0; x < W; x++) {
        const sx = Math.floor(x / upscale)
        const si = sy * w + sx
        const di = (y * W + x) * 4
        px[di] = clamp255(data[offset + si])
        px[di + 1] = clamp255(data[offset + n + si])
        px[di + 2] = clamp255(data[offset + 2 * n + si])
        px[di + 3] = 255
      }
    }
  } else {
    for (let y = 0; y < H; y++) {
      const sy = Math.floor(y / upscale)
      for (let x = 0; x < W; x++) {
        const sx = Math.floor(x / upscale)
        const si = sy * w + sx
        const di = (y * W + x) * 4
        const v = clamp255(data[offset + si])
        px[di] = v
        px[di + 1] = v
        px[di + 2] = v
        px[di + 3] = 255
      }
    }
  }
  img.data.set(px)
  return img
}

function clamp255(v: number): number {
  const x = (v + 1) * 127.5
  return x < 0 ? 0 : x > 255 ? 255 : x
}

/** Render a batch grid [n,c,h,w] onto a canvas with nearest-neighbor upscaling + gaps. */
export function renderGrid(
  canvas: HTMLCanvasElement,
  tensor: Float32Array | null,
  n: number,
  shape: TensorShape,
  opts: { upscale?: number; gap?: number; cols?: number; bg?: string } = {},
): void {
  const upscale = opts.upscale ?? 8
  const gap = opts.gap ?? 2
  const cols = opts.cols ?? (Math.ceil(Math.sqrt(n)) || 1)
  const rows = Math.ceil(n / cols)
  const ctx = canvas.getContext("2d")!
  canvas.width = cols * shape.w * upscale + (cols + 1) * gap
  canvas.height = rows * shape.h * upscale + (rows + 1) * gap
  ctx.fillStyle = opts.bg ?? "rgba(0,0,0,0.25)"
  ctx.fillRect(0, 0, canvas.width, canvas.height)
  if (!tensor) return
  const per = shape.c * shape.h * shape.w
  for (let i = 0; i < n; i++) {
    const col = i % cols
    const row = Math.floor(i / cols)
    const x = gap + col * (shape.w * upscale + gap)
    const y = gap + row * (shape.h * upscale + gap)
    const img = tensorToImageData(tensor, i * per, shape, upscale)
    ctx.putImageData(img, x, y)
  }
}

/** Render a horizontal filmstrip of points (e.g. denoising trajectory). */
export function renderStrip(
  canvas: HTMLCanvasElement,
  tensor: Float32Array | null,
  points: number,
  shape: TensorShape,
  opts: { upscale?: number; gap?: number; bg?: string } = {},
): void {
  const upscale = opts.upscale ?? 8
  const gap = opts.gap ?? 4
  const ctx = canvas.getContext("2d")!
  if (!tensor || points <= 0) {
    canvas.width = 1
    canvas.height = 1
    return
  }
  canvas.width = points * shape.w * upscale + (points + 1) * gap
  canvas.height = shape.h * upscale + 2 * gap
  ctx.fillStyle = opts.bg ?? "rgba(0,0,0,0.25)"
  ctx.fillRect(0, 0, canvas.width, canvas.height)
  const per = shape.c * shape.h * shape.w
  for (let i = 0; i < points; i++) {
    const x = gap + i * (shape.w * upscale + gap)
    const img = tensorToImageData(tensor, i * per, shape, upscale)
    ctx.putImageData(img, x, gap)
  }
}

/** Downscale a rendered grid canvas to a dataURL (for the progression filmstrip). */
export function canvasToDataUrl(canvas: HTMLCanvasElement, maxSize = 160): string {
  const scale = Math.min(1, maxSize / Math.max(canvas.width, canvas.height))
  if (scale >= 1) return canvas.toDataURL("image/png")
  const out = document.createElement("canvas")
  out.width = Math.max(1, Math.round(canvas.width * scale))
  out.height = Math.max(1, Math.round(canvas.height * scale))
  const ctx = out.getContext("2d")!
  ctx.imageSmoothingEnabled = false
  ctx.drawImage(canvas, 0, 0, out.width, out.height)
  return out.toDataURL("image/png")
}
