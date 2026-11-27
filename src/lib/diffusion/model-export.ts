// ============================================================
// DiffusionLab — standalone model export
// Packages the exact design from the Design tab into ONE
// self-contained .html file: the real training engine, the
// architecture, the samplers, the dataset sources and (if a
// run exists) the current weights. Opened in any browser —
// offline — it can continue training and generate images.
// ============================================================

import { computeArchStats, type LabConfig } from "./types"

export interface ModelKitWeights {
  buffer: ArrayBuffer
  params: number
  trainedSteps: number
}

export interface ModelKitDataset {
  buffer: ArrayBuffer
  count: number
}

export interface StandaloneModelInput {
  config: LabConfig
  engineSource: string
  weights: ModelKitWeights | null
  real: ModelKitDataset | null
  uploads: ModelKitDataset | null
}

let engineSourceCache: string | null = null

/** Fetch the training engine (the same file the lab's Web Worker runs). */
export async function fetchEngineSource(): Promise<string> {
  if (engineSourceCache) return engineSourceCache
  const res = await fetch("/workers/diffusion-worker.js")
  if (!res.ok) throw new Error(`failed to load engine source (${res.status})`)
  engineSourceCache = await res.text()
  return engineSourceCache
}

/** ArrayBuffer → base64 (chunked to keep the argument list small). */
export function base64FromArrayBuffer(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer)
  let binary = ""
  const chunk = 0x8000
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk))
  }
  return btoa(binary)
}

/** JSON safe to embed inside a <script> tag (breaks out of nothing). */
function jsonForScript(value: unknown): string {
  return JSON.stringify(value).replace(/</g, "\\u003c")
}

export function suggestModelFilename(experimentName: string): string {
  const slug = (experimentName || "model")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9-_]+/g, "-")
    .replace(/^-+|-+$/g, "")
  return `diffusionlab-${slug || "model"}.html`
}

export function downloadTextFile(filename: string, content: string, mime: string): void {
  const blob = new Blob([content], { type: `${mime};charset=utf-8` })
  const url = URL.createObjectURL(blob)
  const a = document.createElement("a")
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 60_000)
}

/* ------------------------------------------------------------
 * The harness — plain JS that runs INSIDE the exported file.
 * It boots the engine on the page's main thread by handing the
 * worker source a fake `self` scope (the engine only ever uses
 * self.onmessage + self.postMessage, which works everywhere,
 * including file:// pages with no worker support).
 * NOTE: no backticks / ${ in this string — it is injected verbatim.
 * ------------------------------------------------------------ */
const HARNESS = `
(function () {
  "use strict";
  var cfg = JSON.parse(document.getElementById("model-config").textContent);
  var wjson = JSON.parse(document.getElementById("model-weights").textContent);
  var dreal = JSON.parse(document.getElementById("data-real").textContent);
  var dups = JSON.parse(document.getElementById("data-uploads").textContent);
  var meta = JSON.parse(document.getElementById("kit-meta").textContent);
  var engineSource = document.getElementById("engine-source").textContent;

  function $(id) { return document.getElementById(id); }

  /* ---------- header ---------- */
  document.title = (cfg.experimentName || "model") + " \\u2014 DiffusionLab";
  $("doc-title").textContent = cfg.experimentName || "my diffusion model";
  $("doc-meta").textContent =
    cfg.model.imgSize + "\\u00d7" + cfg.model.imgSize +
    " \\u00b7 " + (cfg.model.channels === 3 ? "RGB" : "grayscale") +
    (meta.params > 0 ? " \\u00b7 " + meta.params.toLocaleString() + " params" : "") +
    " \\u00b7 T=" + cfg.diffusion.timesteps +
    " \\u00b7 " + cfg.train.steps.toLocaleString() + " steps";
  $("st-total").textContent = cfg.train.steps.toLocaleString();
  $("cfg-pre").textContent = JSON.stringify(cfg, null, 2);
  $("kit-note").textContent = meta.note;

  /* ---------- base64 → ArrayBuffer ---------- */
  function b64ToBuf(b64) {
    var bin = atob(b64);
    var bytes = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes.buffer;
  }

  /* ---------- state ---------- */
  var ready = false, running = false, paused = false, sampling = false, poolReady = false;

  function setButtons() {
    $("btn-start").disabled = !ready || running;
    $("btn-pause").disabled = !running || paused;
    $("btn-resume").disabled = !paused;
    $("btn-stop").disabled = !running;
    $("btn-sample").disabled = !ready || sampling;
    $("btn-weights").disabled = !ready;
  }

  function setState(text) { $("st-state").textContent = text; }

  function addLog(level, text) {
    var el = $("log");
    var line = document.createElement("div");
    if (level === "error") line.className = "err";
    else if (level === "warn") line.className = "warn";
    line.textContent = text;
    el.appendChild(line);
    while (el.childNodes.length > 80) el.removeChild(el.firstChild);
    el.scrollTop = el.scrollHeight;
  }

  /* ---------- canvas rendering (NCHW [-1,1] → pixels) ---------- */
  function clamp255(v) { var x = (v + 1) * 127.5; return x < 0 ? 0 : x > 255 ? 255 : x; }
  function tensorToImageData(data, offset, c, h, w, upscale) {
    var W = w * upscale, H = h * upscale, n = h * w;
    var img = new ImageData(W, H);
    var d = img.data;
    for (var y = 0; y < H; y++) {
      var sy = Math.floor(y / upscale);
      for (var x = 0; x < W; x++) {
        var sx = Math.floor(x / upscale);
        var si = sy * w + sx;
        var di = (y * W + x) * 4;
        if (c >= 3) {
          d[di] = clamp255(data[offset + si]);
          d[di + 1] = clamp255(data[offset + n + si]);
          d[di + 2] = clamp255(data[offset + 2 * n + si]);
        } else {
          var v = clamp255(data[offset + si]);
          d[di] = v; d[di + 1] = v; d[di + 2] = v;
        }
        d[di + 3] = 255;
      }
    }
    return img;
  }
  function upscaleFor(w) { return Math.max(4, Math.min(24, Math.round(160 / Math.max(1, w)))); }
  function renderGrid(canvas, tensor, n, c, h, w) {
    if (!tensor || n <= 0) return;
    var upscale = upscaleFor(w);
    var cols = Math.ceil(Math.sqrt(n)) || 1;
    var rows = Math.ceil(n / cols);
    var gap = 2;
    canvas.width = cols * w * upscale + (cols + 1) * gap;
    canvas.height = rows * h * upscale + (rows + 1) * gap;
    var ctx = canvas.getContext("2d");
    ctx.fillStyle = "rgba(0,0,0,0.35)";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    var per = c * h * w;
    for (var i = 0; i < n; i++) {
      var x = gap + (i % cols) * (w * upscale + gap);
      var y = gap + Math.floor(i / cols) * (h * upscale + gap);
      ctx.putImageData(tensorToImageData(tensor, i * per, c, h, w, upscale), x, y);
    }
  }
  function renderStrip(canvas, tensor, points, c, h, w) {
    if (!tensor || points <= 0) { canvas.width = 1; canvas.height = 1; return; }
    var upscale = upscaleFor(w);
    var gap = 4;
    canvas.width = points * w * upscale + (points + 1) * gap;
    canvas.height = h * upscale + 2 * gap;
    var ctx = canvas.getContext("2d");
    ctx.fillStyle = "rgba(0,0,0,0.35)";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    var per = c * h * w;
    for (var i = 0; i < points; i++)
      ctx.putImageData(tensorToImageData(tensor, i * per, c, h, w, upscale), gap + i * (w * upscale + gap), gap);
  }

  /* ---------- engine on the main thread via a fake worker scope ---------- */
  var fakeSelf = { onmessage: null, postMessage: function (m) { pump(m); } };
  function send(msg) { if (fakeSelf.onmessage) fakeSelf.onmessage({ data: msg }); }

  function downloadWeights(m) {
    var blob = new Blob([m.buffer], { type: "application/octet-stream" });
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = (cfg.experimentName || "model") + "-weights.bin";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 60000);
    addLog("info", "weights downloaded \\u00b7 " + m.params.toLocaleString() + " params" +
      (m.trainedSteps > 0 ? " \\u00b7 trained " + m.trainedSteps.toLocaleString() + " steps" : ""));
  }

  function boot() {
    send({ type: "init", config: cfg });
    if (dreal) send({ type: "dataset", kind: "real", buffer: b64ToBuf(dreal.b64), count: dreal.count, channels: 3, size: cfg.model.imgSize });
    if (dups) send({ type: "dataset", kind: "uploads", buffer: b64ToBuf(dups.b64), count: dups.count, channels: 3, size: cfg.model.imgSize });
    if (wjson) send({ type: "importWeights", buffer: b64ToBuf(wjson.b64) });
    ready = true;
    setButtons();
    setState(wjson ? "weights loaded" : "ready");
    addLog("info", "engine ready \\u00b7 " + (meta.params > 0 ? meta.params.toLocaleString() + " trainable parameters \\u00b7 " : "") +
      (wjson ? "weights loaded (" + wjson.trainedSteps.toLocaleString() + " steps trained)" : "fresh random weights"));
  }

  function pump(m) {
    switch (m.type) {
      case "ready":
        setTimeout(boot, 0); // let the page paint first
        break;
      case "progress":
        $("st-step").textContent = m.step.toLocaleString();
        $("st-loss").textContent = isFinite(m.emaLoss) ? m.emaLoss.toFixed(4) : "\\u2014";
        $("st-val").textContent = m.valLoss != null ? m.valLoss.toFixed(4) : "\\u2014";
        $("st-ms").textContent = m.msPerStep > 0 ? m.msPerStep.toFixed(0) : "\\u2014";
        $("bar").style.width = Math.min(100, (100 * m.step) / Math.max(1, cfg.train.steps)).toFixed(1) + "%";
        break;
      case "preview":
        renderGrid($("cv-preview"), m.grid, m.n, m.c, m.h, m.w);
        break;
      case "prepared":
        poolReady = true;
        addLog("info", "dataset ready \\u00b7 " + m.count.toLocaleString() + " images");
        break;
      case "done":
        running = false;
        paused = false;
        setButtons();
        setState(m.reason === "completed" ? "trained" : m.reason);
        addLog("info", "run " + m.reason + " \\u00b7 final loss " +
          (isFinite(m.finalLoss) ? m.finalLoss.toFixed(4) : "?") + " \\u00b7 " + Math.round(m.seconds) + "s");
        break;
      case "samples":
        sampling = false;
        setButtons();
        if (m.n === 0) { $("sample-meta").textContent = "sampling failed \\u2014 no dataset source enabled"; break; }
        renderGrid($("cv-sample"), m.grid, m.n, m.c, m.h, m.w);
        renderStrip($("cv-traj"), m.traj, m.trajPoints, m.c, m.h, m.w);
        var t = m.n + " images \\u00b7 " + ((m.seconds * 1000) / Math.max(1, m.n)).toFixed(0) + " ms/image";
        if (m.metrics) t += " \\u00b7 Fr\\u00e9chet " + m.metrics.pixelFrechet.toFixed(2) +
          " \\u00b7 diversity " + m.metrics.diversity.toFixed(3);
        $("sample-meta").textContent = t;
        break;
      case "weights":
        downloadWeights(m);
        break;
      case "log":
        addLog(m.level, m.text);
        break;
    }
  }

  /* ---------- start the engine ---------- */
  try {
    new Function("self", engineSource)(fakeSelf);
  } catch (e) {
    addLog("error", "engine failed to start: " + e);
    return;
  }

  /* ---------- wiring ---------- */
  $("btn-start").onclick = function () {
    running = true; paused = false; poolReady = true;
    setButtons(); setState("training");
    send({ type: "start" });
  };
  $("btn-pause").onclick = function () {
    paused = true; setButtons(); setState("paused");
    send({ type: "pause" });
  };
  $("btn-resume").onclick = function () {
    paused = false; setButtons(); setState("training");
    send({ type: "resume" });
  };
  $("btn-stop").onclick = function () {
    send({ type: "stop" });
  };
  $("btn-sample").onclick = function () {
    sampling = true; setButtons();
    $("sample-meta").textContent = "denoising\\u2026";
    if (!poolReady) { send({ type: "prepare" }); poolReady = true; }
    setTimeout(function () {
      send({
        type: "sample",
        reqId: 1,
        batch: Math.max(1, Math.min(32, Number($("in-batch").value) || 8)),
        steps: Math.max(2, Math.min(200, Number($("in-steps").value) || 30)),
        sampler: $("in-sampler").value === "ddpm" ? "ddpm" : "ddim",
        eta: Math.max(0, Math.min(1, Number($("in-eta").value) || 0)),
        seed: (Number($("in-seed").value) >>> 0) || 1,
        useEMA: $("in-ema").checked,
        wantTraj: true,
        trajPoints: 6,
        wantMetrics: true,
      });
    }, 30);
  };
  $("btn-weights").onclick = function () { send({ type: "exportWeights", reqId: 2 }); };

  addLog("info", "DiffusionLab exported model \\u00b7 everything runs locally in this file \\u00b7 no server needed");
})();
`

/** Assemble the complete single-file model kit. */
export function buildStandaloneModelHTML(input: StandaloneModelInput): string {
  const { config, engineSource, weights, real, uploads } = input

  if (/<\/script/i.test(engineSource)) {
    throw new Error("engine source unexpectedly contains a script terminator")
  }

  const arch = computeArchStats(config)

  const dataSources: string[] = []
  if (config.useSynthetic)
    dataSources.push(`synthetic shape generator (${config.synthetic.count.toLocaleString()} images)`)
  if (real) dataSources.push(`bundled photo set (${real.count} images)`)
  if (uploads) dataSources.push(`your uploaded images (${uploads.count})`)

  const note =
    `${dataSources.length > 0 ? `Trains on: ${dataSources.join(" · ")}. ` : "No dataset source was enabled — re-export from DiffusionLab with one enabled to train. "}` +
    (weights
      ? `Ships with the current weights — ${weights.params.toLocaleString()} parameters trained for ${weights.trainedSteps.toLocaleString()} steps, so sampling works immediately.`
      : `Weights start fresh — press "Start training" and watch it learn to draw the dataset.`)

  const meta = {
    // when weights are bundled we know the exact count; otherwise use the estimate
    params: weights ? weights.params : arch.unetParams,
    exportedAt: new Date().toISOString(),
    note,
  }

  const weightsBlock = weights
    ? { b64: base64FromArrayBuffer(weights.buffer), params: weights.params, trainedSteps: weights.trainedSteps }
    : null
  const realBlock = real ? { b64: base64FromArrayBuffer(real.buffer), count: real.count } : null
  const uploadsBlock = uploads ? { b64: base64FromArrayBuffer(uploads.buffer), count: uploads.count } : null

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escapeHtml(config.experimentName || "model")} — DiffusionLab exported model</title>
<style>
:root { color-scheme: dark; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body { font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; background: #0b0f0e; color: #e6ebe9; }
.wrap { max-width: 1080px; margin: 0 auto; padding: 28px 16px 40px; display: flex; flex-direction: column; min-height: 100vh; }
header { margin-bottom: 18px; }
.brand { font-size: 11px; letter-spacing: 0.14em; text-transform: uppercase; color: #34d399; font-weight: 700; }
h1 { margin: 6px 0 4px; font-size: 22px; letter-spacing: -0.01em; }
.meta { font-size: 12px; color: #9aa5a1; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
main { display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 16px; flex: 1; align-items: start; }
.panel { background: #101614; border: 1px solid #1f2b27; border-radius: 12px; padding: 16px; }
.panel.wide { grid-column: 1 / -1; }
h2 { margin: 0 0 12px; font-size: 11px; text-transform: uppercase; letter-spacing: 0.12em; color: #8b9793; font-weight: 700; }
.btnrow { display: flex; gap: 8px; flex-wrap: wrap; }
.btn { font: inherit; padding: 8px 14px; border-radius: 8px; border: 1px solid #2a3a34; background: #18211d; color: #e6ebe9; cursor: pointer; font-size: 13px; transition: border-color .15s, background .15s; }
.btn:hover:not(:disabled) { border-color: #34d399; }
.btn:disabled { opacity: 0.45; cursor: not-allowed; }
.btn.primary { background: #059669; border-color: #059669; color: #fff; font-weight: 600; }
.btn.primary:hover:not(:disabled) { background: #10b981; }
.progress { height: 6px; background: #18211d; border-radius: 3px; overflow: hidden; margin: 12px 0 8px; }
#bar { height: 100%; width: 0%; background: linear-gradient(90deg, #059669, #34d399); transition: width .2s; }
.stats { display: flex; gap: 14px; flex-wrap: wrap; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: #9aa5a1; }
.stats b { color: #34d399; font-weight: 600; }
.state { display: inline-block; padding: 1px 8px; border-radius: 99px; border: 1px solid #2a3a34; font-size: 10px; text-transform: uppercase; letter-spacing: .08em; color: #9aa5a1; }
canvas { display: block; margin: 12px auto 4px; max-width: 100%; height: auto; image-rendering: pixelated; border-radius: 6px; }
.log { margin-top: 10px; max-height: 140px; overflow-y: auto; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10.5px; line-height: 1.55; color: #8b9793; background: #0b100e; border: 1px solid #1a2420; border-radius: 8px; padding: 8px 10px; }
.log .err { color: #f87171; }
.log .warn { color: #fbbf24; }
.controls { display: grid; grid-template-columns: repeat(auto-fit, minmax(104px, 1fr)); gap: 10px; }
label { display: block; font-size: 10px; text-transform: uppercase; letter-spacing: .08em; color: #8b9793; margin-bottom: 4px; }
input, select { width: 100%; padding: 7px 9px; border-radius: 7px; border: 1px solid #2a3a34; background: #0b100e; color: #e6ebe9; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; }
.chk { display: flex; align-items: center; gap: 8px; font-size: 12px; color: #c7d0cc; padding-top: 20px; }
.chk input { width: auto; }
#sample-meta { font-size: 11px; color: #9aa5a1; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; text-align: center; min-height: 16px; margin-top: 2px; }
footer { margin-top: 20px; font-size: 11px; color: #75817d; text-align: center; line-height: 1.6; }
details { margin-top: 6px; }
summary { cursor: pointer; font-size: 11px; color: #8b9793; user-select: none; }
pre { font-size: 10px; line-height: 1.5; background: #0b100e; border: 1px solid #1a2420; border-radius: 8px; padding: 10px; overflow: auto; max-height: 260px; color: #9aa5a1; margin: 8px 0 0; }
.note { font-size: 11.5px; color: #9aa5a1; line-height: 1.6; margin: 8px 0 0; }
.sub { font-size: 10px; color: #75817d; margin-top: 8px; line-height: 1.5; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">DiffusionLab &middot; exported model</div>
    <h1 id="doc-title">loading&hellip;</h1>
    <div class="meta" id="doc-meta"></div>
  </header>
  <main>
    <section class="panel">
      <h2>Train <span class="state" id="st-state">booting</span></h2>
      <div class="btnrow">
        <button class="btn primary" id="btn-start" disabled>Start training</button>
        <button class="btn" id="btn-pause" disabled>Pause</button>
        <button class="btn" id="btn-resume" disabled>Resume</button>
        <button class="btn" id="btn-stop" disabled>Stop</button>
      </div>
      <div class="progress"><div id="bar"></div></div>
      <div class="stats">
        <span>step <b id="st-step">0</b>/<span id="st-total">0</span></span>
        <span>loss <b id="st-loss">&mdash;</b></span>
        <span>val <b id="st-val">&mdash;</b></span>
        <span><b id="st-ms">&mdash;</b> ms/step</span>
      </div>
      <canvas id="cv-preview" width="1" height="1" aria-label="live preview of generated images during training"></canvas>
      <p class="sub" style="text-align:center">live samples during training &mdash; fixed noise, evolving weights</p>
      <div class="log" id="log" aria-live="polite"></div>
    </section>

    <section class="panel">
      <h2>Sample</h2>
      <div class="controls">
        <div><label for="in-batch">batch</label><input id="in-batch" type="number" min="1" max="32" value="8"></div>
        <div><label for="in-steps">steps</label><input id="in-steps" type="number" min="2" max="200" value="30"></div>
        <div><label for="in-sampler">sampler</label><select id="in-sampler"><option value="ddim">ddim</option><option value="ddpm">ddpm</option></select></div>
        <div><label for="in-eta">&eta; (ddim)</label><input id="in-eta" type="number" min="0" max="1" step="0.1" value="0"></div>
        <div><label for="in-seed">seed</label><input id="in-seed" type="number" value="1234"></div>
        <div class="chk"><input id="in-ema" type="checkbox" checked><span>use EMA weights</span></div>
      </div>
      <div class="btnrow" style="margin-top:12px">
        <button class="btn primary" id="btn-sample" disabled>Generate images</button>
        <button class="btn" id="btn-weights" disabled>Download weights (.bin)</button>
      </div>
      <canvas id="cv-sample" width="1" height="1" aria-label="generated images"></canvas>
      <div id="sample-meta"></div>
      <canvas id="cv-traj" width="1" height="1" aria-label="denoising trajectory of the first image"></canvas>
      <p class="sub" style="text-align:center">trajectory: pure noise &rarr; image, one snapshot per denoising phase</p>
    </section>

    <section class="panel wide">
      <h2>Model design</h2>
      <details>
        <summary>full configuration (JSON)</summary>
        <pre id="cfg-pre"></pre>
      </details>
      <p class="note" id="kit-note"></p>
    </section>
  </main>
  <footer>
    Generated by DiffusionLab &mdash; a real toy diffusion model (pixel-space U-Net, DDPM/DDIM samplers, hand-written backprop).<br>
    This file is fully self-contained and works offline in any modern browser.
  </footer>
</div>

<script type="application/json" id="model-config">${jsonForScript(config)}</script>
<script type="application/json" id="model-weights">${jsonForScript(weightsBlock)}</script>
<script type="application/json" id="data-real">${jsonForScript(realBlock)}</script>
<script type="application/json" id="data-uploads">${jsonForScript(uploadsBlock)}</script>
<script type="application/json" id="kit-meta">${jsonForScript(meta)}</script>
<script type="text/plain" id="engine-source">${engineSource}</script>
<script>${HARNESS}</script>
</body>
</html>
`
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
}
