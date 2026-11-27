// ============================================================
// DiffusionLab — main-thread dataset assembly
// Real photos (bundled), user uploads → resized NCHW tensors
// for the training worker. Synthetic shapes are generated
// inside the worker itself.
// ============================================================

export interface RealImageMeta {
  id: string
  name: string
  thumb: string
  train: string
}

export interface RealManifest {
  images: RealImageMeta[]
}

let manifestCache: RealManifest | null = null

export async function loadRealManifest(): Promise<RealManifest> {
  if (manifestCache) return manifestCache
  const res = await fetch("/datasets/real/manifest.json")
  manifestCache = (await res.json()) as RealManifest
  return manifestCache
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.crossOrigin = "anonymous"
    img.onload = () => resolve(img)
    img.onerror = () => reject(new Error(`failed to load ${src}`))
    img.src = src
  })
}

/** Two-step downscale for quality (256 → intermediate → target). */
function drawResized(img: HTMLImageElement, size: number): HTMLCanvasElement {
  let w = img.naturalWidth
  let h = img.naturalHeight
  let canvas = document.createElement("canvas")
  canvas.width = w
  canvas.height = h
  let ctx = canvas.getContext("2d")!
  ctx.drawImage(img, 0, 0)
  while (w > size * 2 && h > size * 2) {
    w = Math.floor(w / 2)
    h = Math.floor(h / 2)
    const next = document.createElement("canvas")
    next.width = w
    next.height = h
    const nctx = next.getContext("2d")!
    nctx.imageSmoothingEnabled = true
    nctx.imageSmoothingQuality = "high"
    nctx.drawImage(canvas, 0, 0, w, h)
    canvas = next
    ctx = nctx
  }
  const out = document.createElement("canvas")
  out.width = size
  out.height = size
  const octx = out.getContext("2d")!
  octx.imageSmoothingEnabled = true
  octx.imageSmoothingQuality = "high"
  octx.drawImage(canvas, 0, 0, size, size)
  return out
}

/** Canvas → NCHW float32 in [-1, 1]. */
export function canvasToNCHW(canvas: HTMLCanvasElement): Float32Array {
  const { width: W, height: H } = canvas
  const data = canvas.getContext("2d")!.getImageData(0, 0, W, H).data
  const out = new Float32Array(3 * H * W)
  const n = H * W
  for (let i = 0; i < n; i++) {
    out[i] = (data[i * 4] / 127.5) - 1
    out[n + i] = (data[i * 4 + 1] / 127.5) - 1
    out[2 * n + i] = (data[i * 4 + 2] / 127.5) - 1
  }
  return out
}

/** Load the bundled real-photo set at the model's input size. */
export async function buildRealDataset(size: number): Promise<{ buffer: ArrayBuffer; count: number } | null> {
  const manifest = await loadRealManifest()
  const tensors: Float32Array[] = []
  for (const meta of manifest.images) {
    try {
      const img = await loadImage(meta.train)
      tensors.push(canvasToNCHW(drawResized(img, size)))
    } catch {
      // skip broken image
    }
  }
  if (tensors.length === 0) return null
  const per = tensors[0].length
  const all = new Float32Array(tensors.length * per)
  tensors.forEach((t, i) => all.set(t, i * per))
  return { buffer: all.buffer, count: tensors.length }
}

export interface UploadedImage {
  id: string
  name: string
  /** 256px dataURL for display */
  previewUrl: string
}

/** Resize uploaded files to the model's input size and build the tensor. */
export async function buildUploadDataset(
  files: UploadedImage[],
  size: number,
): Promise<{ buffer: ArrayBuffer; count: number } | null> {
  const tensors: Float32Array[] = []
  for (const f of files) {
    try {
      const img = await loadImage(f.previewUrl)
      tensors.push(canvasToNCHW(drawResized(img, size)))
    } catch {
      // skip
    }
  }
  if (tensors.length === 0) return null
  const per = tensors[0].length
  const all = new Float32Array(tensors.length * per)
  tensors.forEach((t, i) => all.set(t, i * per))
  return { buffer: all.buffer, count: tensors.length }
}

/** Read a File into a 256px preview dataURL (kept for display + rebuilds). */
export function fileToPreview(file: File, previewSize = 256): Promise<UploadedImage> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = async () => {
      try {
        const img = await loadImage(String(reader.result))
        const canvas = drawResized(img, previewSize)
        resolve({
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
          name: file.name,
          previewUrl: canvas.toDataURL("image/png"),
        })
      } catch (e) {
        reject(e)
      }
    }
    reader.onerror = () => reject(new Error("read failed"))
    reader.readAsDataURL(file)
  })
}
