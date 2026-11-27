// ============================================================
// DiffusionLab — configuration option tooltips
// Every option explains (1) what it does and (2) what happens
// when you increase or decrease it.
// ============================================================

export const TOOLTIPS = {
  imgSize:
    "Resolution of every image the model trains on and generates. Increasing it multiplies the pixels each convolution must process — 32px can be ~10× slower than 16px. Decreasing it trains in minutes and is ideal for watching how diffusion behaves; larger sizes capture finer detail.",

  channels:
    "Color representation of the data. RGB (3 channels) learns full-color images. Grayscale (1 channel) makes input layers ~3× cheaper and converges faster — pick it for shape-focused datasets where color doesn't matter.",

  baseCh:
    "Filter count of the first U-Net level — the model's main capacity dial. Increasing it gives richer features and sharper samples, but compute grows roughly with the square of this value. Decreasing it trains much faster at the cost of blurrier, less detailed generations.",

  levels:
    "Number of downsampling stages in the U-Net. Each level halves the resolution (and usually widens the channels). More levels = a larger receptive field and cheap global attention, but the deepest level loses fine detail. Fewer levels = fast and detail-preserving, but weaker global structure.",

  levelMult:
    "Channel-width multiplier for this resolution level. Increasing it gives this level more capacity for features at this scale. Deeper (lower-resolution) levels benefit most — they carry the global picture. Cost grows with the multiplier.",

  levelAttn:
    "Toggle self-attention at this level. Attention lets every pixel exchange information with every other pixel — great for global coherence — but its cost grows with resolution², so it's cheapest (and most useful) on the deeper, smaller levels.",

  resBlocks:
    "Residual blocks per U-Net level. 2 deepens the network: better quality and smoother gradients at roughly 2× the compute. 1 is the fast default that already learns well at toy scale.",

  attnHeads:
    "Parallel attention heads — each head tracks a different relationship pattern (color affinity, edges, symmetry…). More heads add expressive diversity at nearly flat cost, but the head count must evenly divide every attended level's channel width.",

  timeEmb:
    "Dimensionality of the sinusoidal vector that tells the network 'how noisy is this image'. Larger = finer awareness of the noise level (helps early convergence) at negligible cost. Too small and the network confuses noise levels, producing mixed-quality denoising steps.",

  midAttn:
    "Self-attention at the U-Net bottleneck — the lowest-resolution, cheapest place to get a global view of the image. On (recommended): better global coherence. Off: pure convolutions only — slightly faster, but generations can be less coherent.",

  dropout:
    "Randomly zeroes activations during training as a regularizer. Increasing it makes the model memorize less and vary more — useful with tiny datasets — but above ~0.2 it starts to underfit and train slower. 0 fits (and memorizes) the dataset exactly.",

  synthetic:
    "A procedural generator: circles, rings, stars, gradients and more, drawn with a seeded RNG — a perfectly reproducible dataset with infinite-looking variety and zero downloads. The cheapest way to give the diffusion objective rich data.",

  synthCount:
    "How many unique synthetic images to pre-generate. More = more variety and better generalization; 512–1024 is plenty at toy scale. Fewer = the pool is memorized within a few hundred steps (which is exactly what you want when learning to draw a fixed set).",

  synthShapes:
    "Maximum number of shapes drawn per image. More shapes = overlapping forms and busier compositions — a harder task with more diverse outputs. Fewer = clean, minimal compositions that train very fast.",

  synthSeed:
    "RNG seed for the shape generator. Same seed = the exact same dataset every time, so experiments are reproducible. Change it to resample a completely fresh dataset.",

  real:
    "16 bundled photographs, downscaled to the model's input size. They add natural color and texture statistics to the training pool. Combining them with the synthetic generator gives the model both structure and realism.",

  uploadsSrc:
    "Your own images, resized to the model's input and learned across the whole training session. With a small set (up to 24) the model memorizes them — it literally learns to draw your pictures, pixel for pixel.",

  timesteps:
    "How many noise levels the forward process is discretized into. More steps = a finer noising ladder and a higher quality ceiling, but sampling needs more denoising steps to look good. Fewer = coarser but much faster; 300–500 suits toy models.",

  betaSchedule:
    "Shape of the noise ramp β(t). cosine: perceptually even steps — the best default. linear: constant slope, the classic DDPM baseline. quadratic: gentle early, aggressive late — can destroy fine detail if the end value is high.",

  betaStart:
    "β at t=1 — the noise added by the very first diffusion step. Increasing it makes the low-noise region coarser. Only used by the linear and quadratic schedules.",

  betaEnd:
    "β at t=T — the noise added at the final step. Higher means more destruction the model must learn to undo; too high wastes model capacity, too low and the noisiest state isn't pure noise (sampling quality suffers). Only used by linear/quadratic.",

  steps:
    "Total optimizer updates for the run. More steps = lower loss and sharper samples, with runtime growing linearly. Fewer = quick experiments; watch the loss curve flatten to judge diminishing returns.",

  batchSize:
    "Images per gradient update. Larger batches give smoother, stabler gradients (and better sample quality per step) but each step is slower. Smaller batches make the loss curve jagged — that's real gradient noise — but deliver more updates per second.",

  lr:
    "Size of each weight update — the most sensitive hyperparameter. Too high (≳4e-3 with Adam) and training diverges to NaN almost immediately. Too low and progress crawls. 8e-4 … 2e-3 is the sweet spot at toy scale.",

  lrScheduler:
    "How the learning rate evolves over the run. constant: fixed LR — simplest, fine for short runs. warmup-cosine: ramp up, then decay smoothly to 0 — usually the most stable finish. warmup-linear: ramp up, then decay in a straight line — falls off faster.",

  warmup:
    "Steps spent ramping the LR from ~0 to full strength before decay begins. More warmup protects early training when gradients are wildest — helpful for bigger models. 0 applies the full LR immediately, which is fine for small networks.",

  gradClip:
    "Caps the global gradient norm each step (0 = off). When a rare batch produces a huge gradient, clipping rescales it so the weights can't explode in one step. ~1.0 is cheap insurance against divergence — keep it on.",

  optimizer:
    "adamw: Adam with decoupled weight decay — the reliable default for diffusion. adam: classic adaptive optimizer, equally good here when weight decay is 0. sgd: plain descent — needs ~100× larger LR and converges noticeably slower (but it's honest gradient descent).",

  ema:
    "Keeps an exponential moving average of all weights and samples from the averaged copy. Closer to 1 = smoother, higher-quality samples, but the average needs ~1/(1−decay) steps to warm up (0.999 ≈ 1000+ steps). 0 disables EMA and samples the raw weights.",

  holdout:
    "Fraction of images reserved for validation loss — never trained on. More holdout = a more honest overfitting signal, at the cost of training data. 0 trains on everything but you can't detect overfitting.",

  hflip:
    "Random horizontal mirroring during training — free 2× data augmentation. Enable when mirrored versions of your images are equally plausible (most scenes, shapes). Disable for asymmetric data like text or digits.",

  vflip:
    "Random vertical mirroring — same idea as h-flip but upside-down. Only enable if flipped images still make sense for your dataset (abstract shapes: yes; landscapes or faces: no).",

  seed:
    "Seed for weight initialization and batch shuffling. Same seed = bit-identical reruns of the whole experiment. Change it to roll a different random init — some inits genuinely train better than others.",

  architecture:
    "Which network family trains. U-Net: the classic convolutional DDPM — best sample efficiency at toy scale. The five hybrids each fuse two ideas INSIDE one model: TransDiff (AR semantics + flow decoder), HART (discrete tokens + residual diffusion), Hi-DiT (gated dual streams), LaTtE-Flow (timestep experts), GAD (adversarial + diffusion in one U-Net). All train with real weights and real backprop.",

  hyWidth:
    "Hidden dimension of every transformer block. Cost grows roughly with the square of this value. Wider = sharper, more coherent generations; narrower = much faster training and sampling.",

  hyDepth:
    "Number of transformer blocks stacked in the decoder/backbone. More depth = richer transformations at a linear cost increase. 3–6 suits toy images; beyond that the gains shrink.",

  hyArDepth:
    "Blocks in the autoregressive semantic encoder (TransDiff/HART). The AR stage models a small token sequence, so even 1–2 blocks work. More = better long-range structure in the generated layout.",

  hyGroups:
    "How many timestep expert groups the flow blocks are split into (LaTtE-Flow). More groups = finer timestep specialization and faster sampling (fewer active layers per step), but each group sees less training data per epoch.",

  hyTau:
    "The noise threshold below which Hi-DiT's pixel stream activates (t/T < τ). Lower τ = the fine-detail branch only wakes up for the very last denoising steps (faster training); higher = it participates more, refining more of the trajectory.",

  advWeight:
    "Weight λ of the adversarial loss relative to the diffusion loss (GAD). 0.03–0.1 sharpens outputs without destabilizing the diffusion objective. Higher values push the GAN game harder — the loss curve will wobble, that's the D/G equilibrium, not divergence.",

  exportModel:
    "Two export options. HTML: one self-contained .html file with the architecture, the real training engine, the samplers, your dataset sources and (if weights still match this design) the current weights — open in any browser, offline. Python: a .zip with the same U-Net in PyTorch plus train.py / sample.py / evaluate.py, your datasets as .npz and (if weights match) the trained weights — unzip, pip install -r requirements.txt and keep training or evaluating on a real GPU/CPU. Both kits can hand weights back to the lab.",
} as const

export type TooltipKey = keyof typeof TOOLTIPS
