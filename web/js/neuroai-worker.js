// FixelFellow NeuroAI Worker — 100% In-Browser WebGPU / WASM SIMD Neural Inference.
// Runs real ONNX models off the main thread via vendored onnxruntime-web:
//   • MEGnet (web/models/megnet.onnx)      — 4-class MEG ICA CNN (Treacher et al. 2021)
//   • ICLabel (web/models/ICLabelNet.onnx) — 7-class EEG/MEG ICA Net (Pion-Tonachini et al. 2019)
//   • Meta Universal Brain Model (UBM .onnx) — 5-modality shared neural Transformer encoder
//   • Custom ONNX foundation models (LaBraM, CBraMod, BIOT, EEGPT, etc.)

import * as ort from '../vendor/ort/ort.webgpu.min.mjs';

// Point ONNX Runtime Web to our locally vendored WebGPU + WASM SIMD binaries
ort.env.wasm.wasmPaths = new URL('../vendor/ort/', import.meta.url).href;
ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 2);
ort.env.wasm.simd = true;

const sessions = new Map(); // modelKey -> { session, provider, inputs, outputs, meta }

async function hasWebGpu() {
  try {
    if (!navigator.gpu) return false;
    const ad = await navigator.gpu.requestAdapter();
    return !!ad;
  } catch {
    return false;
  }
}

async function getSession(key, source) {
  if (sessions.has(key)) return sessions.get(key);
  const gpu = await hasWebGpu();
  const providers = gpu ? ['webgpu', 'wasm'] : ['wasm'];
  let session = null;
  let usedProvider = 'wasm';

  // Fetch bytes if URL string, or use ArrayBuffer/Uint8Array directly
  let bytes = source;
  if (typeof source === 'string') {
    const res = await fetch(source);
    if (!res.ok) throw new Error(`Failed to fetch model ${source} (HTTP ${res.status})`);
    bytes = new Uint8Array(await res.arrayBuffer());
  }

  for (const ep of providers) {
    try {
      session = await ort.InferenceSession.create(bytes, {
        executionProviders: [ep],
        graphOptimizationLevel: 'all',
      });
      usedProvider = ep;
      break;
    } catch (e) {
      if (ep === 'wasm') throw e;
      console.warn(`[NeuroAI] ${key}: WebGPU EP fallback to WASM SIMD (${e?.message || e})`);
    }
  }

  const info = {
    session,
    provider: usedProvider,
    inputNames: session.inputNames,
    outputNames: session.outputNames,
    byteLength: bytes.byteLength || 0,
  };
  sessions.set(key, info);
  return info;
}

// ================================================================ Signal Math Helpers
// Simple radix-2 FFT for Welch PSD & autocorrelation inside the worker
function fftRadix2(re, im) {
  const n = re.length;
  let j = 0;
  for (let i = 1; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wlenR = Math.cos(ang), wlenI = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wR = 1, wI = 0;
      const half = len >> 1;
      for (let k = 0; k < half; k++) {
        const uR = re[i + k], uI = im[i + k];
        const vR = re[i + k + half] * wR - im[i + k + half] * wI;
        const vI = re[i + k + half] * wI + im[i + k + half] * wR;
        re[i + k] = uR + vR; im[i + k] = uI + vI;
        re[i + k + half] = uR - vR; im[i + k + half] = uI - vI;
        const nwR = wR * wlenR - wI * wlenI;
        wI = wR * wlenI + wI * wlenR;
        wR = nwR;
      }
    }
  }
}

// Exact EEGLAB / mne-icalabel `_eeg_rpsd`: 1-sec Hamming-windowed median PSD (1..100 Hz),
// 20 * log10(median_power), 50/60 Hz notch interpolation, normalized by 0.99 / max(|psd|).
function computeIcLabelPsd(sig, sfreq) {
  const n = sig.length;
  // Scale ICA activation to typical EEGLAB microvolt scale (~10 uV RMS) so 20*log10(P) matches ICLabel training distribution
  let mean = 0;
  for (let i = 0; i < n; i++) mean += sig[i];
  mean /= Math.max(1, n);
  let varSum = 0;
  for (let i = 0; i < n; i++) { const d = sig[i] - mean; varSum += d * d; }
  const scale = 10.0 / (Math.sqrt(varSum / Math.max(1, n)) || 1);

  const winLen = Math.min(n, Math.max(64, Math.round(sfreq))); // 1-second window
  let nfft = 64;
  while (nfft < winLen) nfft <<= 1;
  const step = Math.max(1, winLen >> 1);
  const window = new Float64Array(winLen);
  let winPowSum = 0;
  for (let i = 0; i < winLen; i++) {
    const w = 0.54 - 0.46 * Math.cos((2 * Math.PI * i) / (winLen - 1)); // Hamming
    window[i] = w;
    winPowSum += w * w;
  }
  const denom = sfreq * winPowSum;
  const re = new Float64Array(nfft);
  const im = new Float64Array(nfft);
  const half = nfft >> 1;

  // Collect per-segment power spectra for median across windows
  const segPsds = [];
  for (let start = 0; start + winLen <= n; start += step) {
    re.fill(0); im.fill(0);
    for (let i = 0; i < winLen; i++) re[i] = (sig[start + i] - mean) * scale * window[i];
    fftRadix2(re, im);
    const p = new Float32Array(half);
    for (let k = 0; k < half; k++) p[k] = (2.0 * (re[k] * re[k] + im[k] * im[k])) / denom;
    segPsds.push(p);
  }
  if (!segPsds.length) {
    re.fill(0); im.fill(0);
    for (let i = 0; i < Math.min(nfft, n); i++) re[i] = (sig[i] - mean) * scale;
    fftRadix2(re, im);
    const p = new Float32Array(half);
    for (let k = 0; k < half; k++) p[k] = (2.0 * (re[k] * re[k] + im[k] * im[k])) / Math.max(1, denom);
    segPsds.push(p);
  }

  // Median power at each integer frequency 1..100 Hz
  const df = sfreq / nfft;
  const nyq = Math.floor(sfreq / 2);
  const nFreqs = Math.min(100, Math.max(1, nyq));
  const out = new Float32Array(100);
  const tmp = new Float32Array(segPsds.length);

  for (let hz = 1; hz <= nFreqs; hz++) {
    const bin = Math.min(half - 1, Math.max(1, Math.round(hz / df)));
    for (let s = 0; s < segPsds.length; s++) tmp[s] = segPsds[s][bin];
    tmp.sort();
    const med = tmp[tmp.length >> 1];
    out[hz - 1] = 20.0 * Math.log10(Math.max(1e-12, med));
  }
  for (let hz = nFreqs; hz < 100; hz++) out[hz] = out[nFreqs - 1];

  // Undo 50 / 60 Hz notch dips (> 5 dB below both neighbors), matching mne-icalabel
  for (const lf of [50, 60]) {
    const idx = lf - 1;
    if (idx > 0 && idx < 99 && out[idx - 1] - out[idx] > 5 && out[idx + 1] - out[idx] > 5) {
      out[idx] = 0.5 * (out[idx - 1] + out[idx + 1]);
    }
  }

  // Normalize by max(|psd|) * 0.99 (WITHOUT subtracting max!)
  let maxAbs = 1e-6;
  for (let i = 0; i < 100; i++) if (Math.abs(out[i]) > maxAbs) maxAbs = Math.abs(out[i]);
  for (let i = 0; i < 100; i++) out[i] = Math.max(-0.99, Math.min(0.99, (out[i] / maxAbs) * 0.99));
  return out;
}

// Exact EEGLAB / mne-icalabel `_eeg_autocorr_welch`: 1.0-second autocorrelation resampled to 100 lags (10ms..1000ms)
function computeIcLabelAutocorr(sig, sfreq) {
  const n = sig.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += sig[i];
  mean /= Math.max(1, n);

  // Use 3-second Welch segments (matching mne-icalabel) via FFT autocorrelation
  const segLen = Math.min(n, Math.max(64, Math.round(sfreq * 3)));
  let nfft = 128;
  while (nfft < 2 * segLen - 1) nfft <<= 1;
  const step = Math.max(1, segLen >> 1);
  const re = new Float64Array(nfft);
  const im = new Float64Array(nfft);
  const powAcc = new Float64Array(nfft);
  let nSeg = 0;

  for (let start = 0; start + segLen <= n; start += step) {
    re.fill(0); im.fill(0);
    for (let i = 0; i < segLen; i++) re[i] = sig[start + i] - mean;
    fftRadix2(re, im);
    for (let k = 0; k < nfft; k++) powAcc[k] += re[k] * re[k] + im[k] * im[k];
    nSeg++;
    if (nSeg >= 24) break;
  }
  if (!nSeg) {
    re.fill(0); im.fill(0);
    for (let i = 0; i < Math.min(segLen, n); i++) re[i] = sig[i] - mean;
    fftRadix2(re, im);
    for (let k = 0; k < nfft; k++) powAcc[k] = re[k] * re[k] + im[k] * im[k];
    nSeg = 1;
  }

  // Inverse FFT of power spectrum = autocorrelation
  for (let k = 0; k < nfft; k++) { re[k] = powAcc[k] / nSeg; im[k] = 0; }
  fftRadix2(re, im);
  const maxLag = Math.min(segLen - 1, Math.round(sfreq));
  const ac0 = re[0] > 0 ? re[0] : 1e-30;
  const acRaw = new Float64Array(maxLag + 1);
  for (let lag = 0; lag <= maxLag; lag++) {
    const unbiased = Math.max(1, segLen - lag) / segLen;
    acRaw[lag] = re[lag] / (ac0 * unbiased);
  }

  // Resample 0..1.0 s to 100 exact lags (10 ms .. 1000 ms), scaled by 0.99
  const out = new Float32Array(100);
  for (let k = 0; k < 100; k++) {
    const fLag = ((k + 1) / 100) * maxLag;
    const i0 = Math.floor(fLag), i1 = Math.min(maxLag, i0 + 1), f = fLag - i0;
    const v = acRaw[i0] * (1 - f) + acRaw[i1] * f;
    out[k] = Math.max(-0.99, Math.min(0.99, v * 0.99));
  }
  return out;
}

// Resample 2D topomap grid (N×N) with Y-flip (nose at TOP), optional sensor-hull zoom, & circular head clipping
function resampleGridCircle(grid, srcN, dstN, scaleFactor = 0.99, radiusLimit = 1.0, zoom = 1.0) {
  const out = new Float32Array(dstN * dstN);
  let maxAbs = 0;
  // First compute maxAbs strictly INSIDE the active sensor disk (r <= zoom) so extrapolated corners never skew normalization!
  // Must start at 0 (not 1e-12!) because MEG magnetometer topomaps are in SI Tesla (~1e-14 .. 1e-12 T)!
  for (let y = 0; y < srcN; y++) {
    const ny = (y / (srcN - 1)) * 2 - 1;
    for (let x = 0; x < srcN; x++) {
      const nx = (x / (srcN - 1)) * 2 - 1;
      if (nx * nx + ny * ny > zoom * zoom) continue;
      const v = grid[y * srcN + x];
      if (Number.isFinite(v) && Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
    }
  }
  if (!(maxAbs > 0)) maxAbs = 1;
  for (let y = 0; y < dstN; y++) {
    // Flip Y: row 0 = anterior (nose at top, ny = +1), matching matplotlib / BrainStorm / EEGLAB!
    const ny = 1 - (y / (dstN - 1)) * 2;
    for (let x = 0; x < dstN; x++) {
      const nx = (x / (dstN - 1)) * 2 - 1;
      if (nx * nx + ny * ny > radiusLimit * radiusLimit) {
        out[y * dstN + x] = NaN; // mark outside head
        continue;
      }
      // Map normalized disk (nx, ny) into source grid [-zoom, +zoom] (where gy = srcN-1 is anterior)
      const sx = Math.max(0, Math.min(srcN - 1, ((nx * zoom + 1) * 0.5) * (srcN - 1)));
      const sy = Math.max(0, Math.min(srcN - 1, ((ny * zoom + 1) * 0.5) * (srcN - 1)));
      const x0 = Math.floor(sx), x1 = Math.min(srcN - 1, x0 + 1), fx = sx - x0;
      const y0 = Math.floor(sy), y1 = Math.min(srcN - 1, y0 + 1), fy = sy - y0;
      const g00 = Number.isFinite(grid[y0 * srcN + x0]) ? grid[y0 * srcN + x0] : 0;
      const g10 = Number.isFinite(grid[y0 * srcN + x1]) ? grid[y0 * srcN + x1] : 0;
      const g01 = Number.isFinite(grid[y1 * srcN + x0]) ? grid[y1 * srcN + x0] : 0;
      const g11 = Number.isFinite(grid[y1 * srcN + x1]) ? grid[y1 * srcN + x1] : 0;
      const val = (1 - fy) * ((1 - fx) * g00 + fx * g10) + fy * ((1 - fx) * g01 + fx * g11);
      out[y * dstN + x] = Math.max(-1, Math.min(1, val / maxAbs)) * scaleFactor;
    }
  }
  return out;
}

// Exact MEGnet 120x120x3 RGB spatial input:
// Pure black background (0, 0, 0) outside r = 0.985, matplotlib 'bwr' colormap [0.0 .. 255.0] inside head,
// zoomed by 0.92 (1/1.08) so outermost magnetometer hull reaches the circular edge — NO white ring/nose —
// matching `mne_icalabel/megnet/features.py` (`facecolor='black', cmap='bwr', contours=0, uint8 -> float32`).
function gridToRgb120(grid, srcN) {
  const g120 = resampleGridCircle(grid, srcN, 120, 1.0, 0.985, 0.92);
  const rgb = new Float32Array(120 * 120 * 3);
  for (let i = 0; i < 120 * 120; i++) {
    const v = g120[i];
    if (!Number.isFinite(v)) {
      rgb[i * 3] = 0; rgb[i * 3 + 1] = 0; rgb[i * 3 + 2] = 0;
      continue;
    }
    // Exact matplotlib `bwr` colormap scaled to [0.0 .. 255.0]
    if (v >= 0) {
      rgb[i * 3] = 255.0;
      rgb[i * 3 + 1] = 255.0 * (1.0 - v);
      rgb[i * 3 + 2] = 255.0 * (1.0 - v);
    } else {
      const k = -v;
      rgb[i * 3] = 255.0 * (1.0 - k);
      rgb[i * 3 + 1] = 255.0 * (1.0 - k);
      rgb[i * 3 + 2] = 255.0;
    }
  }
  return rgb;
}

// Format 250 Hz ICA source trace to exact 15,000 samples (60 s @ 250 Hz) with unit variance for MEGnet.
// Do NOT clip high-kurtosis blink/QRS peaks (real blinks reach ±12..18 SD and are key features for MEGnet!).
function formatMegnetTemporal(sig) {
  const target = 15000;
  const out = new Float32Array(target);
  const n = sig.length;
  if (!n) return out;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += sig[i];
  mean /= n;
  let sd = 0;
  for (let i = 0; i < n; i++) { const d = sig[i] - mean; sd += d * d; }
  sd = Math.sqrt(sd / n) || 1;

  // Direct 1:1 250 Hz samples (tile periodically only if recording < 60 s so heartbeat/blink rate is never warped)
  for (let i = 0; i < target; i++) {
    const v = (sig[i % n] - mean) / sd;
    out[i] = Number.isFinite(v) ? v : 0;
  }
  return out;
}

// ================================================================ Model Runners
const ICLABEL_CLASSES = ['Brain', 'Muscle', 'Eye', 'Heart', 'Line Noise', 'Channel Noise', 'Other'];
const MEGNET_CLASSES = ['Brain / Other', 'Eye Blink', 'Heartbeat', 'Eye Movement'];

async function runIcLabel(payload) {
  const t0 = performance.now();
  const { components, gridN, sfreq } = payload;
  const { session, provider } = await getSession('iclabel', new URL('../models/ICLabelNet.onnx', import.meta.url).href);

  const results = [];
  for (const comp of components) {
    const rawT32 = resampleGridCircle(comp.topo, gridN, 32, 0.99, 1.0);
    const t32 = new Float32Array(1024);
    for (let i = 0; i < 1024; i++) t32[i] = Number.isFinite(rawT32[i]) ? rawT32[i] : 0;
    const psd = computeIcLabelPsd(comp.trace, sfreq);
    const ac = computeIcLabelAutocorr(comp.trace, sfreq);

    // Exact 4-way EEGLAB / mne-icalabel test-time augmentation: [t, -t, flipLR(t), flipLR(-t)]
    const topoBatch = new Float32Array(4 * 32 * 32);
    const psdBatch = new Float32Array(4 * 100);
    const acBatch = new Float32Array(4 * 100);

    for (let y = 0; y < 32; y++) {
      for (let x = 0; x < 32; x++) {
        const v = t32[y * 32 + x];
        const vf = t32[y * 32 + (31 - x)];
        topoBatch[0 * 1024 + y * 32 + x] = v;
        topoBatch[1 * 1024 + y * 32 + x] = -v;
        topoBatch[2 * 1024 + y * 32 + x] = vf;
        topoBatch[3 * 1024 + y * 32 + x] = -vf;
      }
    }
    for (let b = 0; b < 4; b++) {
      psdBatch.set(psd, b * 100);
      acBatch.set(ac, b * 100);
    }

    const feeds = {
      topo: new ort.Tensor('float32', topoBatch, [4, 1, 32, 32]),
      psds: new ort.Tensor('float32', psdBatch, [4, 1, 1, 100]),
      autocorr: new ort.Tensor('float32', acBatch, [4, 1, 1, 100]),
    };
    const out = await session.run(feeds);
    const raw = out.labels.data; // ICLabelNet.onnx includes internal ReduceMean across the 4 symmetries -> [1, 7] (7 floats)

    // Handle both internally-reduced [1, 7] and unreduced [4, 7] outputs safely
    const nRows = Math.max(1, Math.floor(raw.length / 7));
    const probs = new Array(7).fill(0);
    for (let b = 0; b < nRows; b++) {
      for (let c = 0; c < 7; c++) {
        const v = raw[b * 7 + c];
        probs[c] += (Number.isFinite(v) ? v : 0) / nRows;
      }
    }
    const pSum = probs.reduce((a, b) => a + b, 0);
    if (pSum > 0) for (let c = 0; c < 7; c++) probs[c] /= pSum;
    let best = 0;
    for (let c = 1; c < 7; c++) if (probs[c] > probs[best]) best = c;
    results.push({
      probs,
      label: ICLABEL_CLASSES[best],
      confidence: probs[best],
      isArtifact: best !== 0 && best !== 6 && probs[best] >= 0.5,
      eogProb: probs[2],
      ecgProb: probs[3],
      muscleProb: probs[1],
      brainProb: probs[0],
    });
  }

  return {
    model: 'ICLabel',
    classes: ICLABEL_CLASSES,
    provider,
    ms: performance.now() - t0,
    results,
  };
}

async function runMegNet(payload) {
  const t0 = performance.now();
  const { components, gridN } = payload;
  const { session, provider, inputNames, outputNames } = await getSession('megnet', new URL('../models/megnet.onnx', import.meta.url).href);

  const results = [];
  for (const comp of components) {
    const sp = gridToRgb120(comp.topo, gridN);
    const tp = formatMegnetTemporal(comp.trace);
    const feeds = {
      [inputNames[0]]: new ort.Tensor('float32', sp, [1, 120, 120, 3]),
      [inputNames[1]]: new ort.Tensor('float32', tp, [1, 15000, 1]),
    };
    const out = await session.run(feeds);
    const raw = Array.from(out[outputNames[0]].data).slice(0, 4);
    const sum = raw.reduce((a, b) => a + b, 0) || 1;
    const probs = raw.map(v => v / sum);
    let best = 0;
    for (let c = 1; c < 4; c++) if (probs[c] > probs[best]) best = c;
    results.push({
      probs,
      label: MEGNET_CLASSES[best],
      confidence: probs[best],
      isArtifact: best !== 0 && probs[best] >= 0.5,
      eogProb: probs[1] + probs[3],
      ecgProb: probs[2],
      muscleProb: 0,
      brainProb: probs[0],
    });
  }

  return {
    model: 'MEGnet',
    classes: MEGNET_CLASSES,
    provider,
    ms: performance.now() - t0,
    results,
  };
}

// Universal Brain Model (Meta FAIR) / Custom ONNX Foundation Encoder runner
async function loadCustomModel(payload) {
  const t0 = performance.now();
  const { key, name, bytes, url } = payload;
  sessions.delete(key);
  const info = await getSession(key, bytes || url);
  return {
    key,
    name,
    provider: info.provider,
    inputNames: info.inputNames,
    outputNames: info.outputNames,
    sizeMB: +(info.byteLength / 1e6).toFixed(2),
    ms: performance.now() - t0,
  };
}

// Compute 2D PCA & Window Cosine Similarity Matrix from arbitrary neural foundation embeddings [W, D]
function analyzeEmbeddings(embFlat, nWin, dim) {
  // Center embeddings
  const mean = new Float64Array(dim);
  for (let w = 0; w < nWin; w++) for (let d = 0; d < dim; d++) mean[d] += embFlat[w * dim + d] / nWin;
  const X = new Float64Array(nWin * dim);
  const norms = new Float64Array(nWin);
  for (let w = 0; w < nWin; w++) {
    let s = 0;
    for (let d = 0; d < dim; d++) {
      const v = embFlat[w * dim + d] - mean[d];
      X[w * dim + d] = v;
      s += v * v;
    }
    norms[w] = Math.sqrt(s) || 1;
  }

  // Centered Pearson RSM [nWin x nWin] for representational structure,
  // and raw cosine distance to recording centroid `1 - cos(emb[i], mean)` for clean non-negative anomaly scores
  const sim = new Float32Array(nWin * nWin);
  const anomaly = new Float32Array(nWin);
  let meanNorm = 0;
  for (let d = 0; d < dim; d++) meanNorm += mean[d] * mean[d];
  meanNorm = Math.sqrt(meanNorm) || 1;
  for (let i = 0; i < nWin; i++) {
    let rawDot = 0, rawNorm2 = 0;
    for (let d = 0; d < dim; d++) {
      const rv = embFlat[i * dim + d];
      rawDot += rv * mean[d];
      rawNorm2 += rv * rv;
    }
    const cosToCentroid = rawDot / ((Math.sqrt(rawNorm2) || 1) * meanNorm);
    anomaly[i] = Math.max(0, 1 - cosToCentroid);
    for (let j = 0; j < nWin; j++) {
      let dot = 0;
      for (let d = 0; d < dim; d++) dot += X[i * dim + d] * X[j * dim + d];
      sim[i * nWin + j] = dot / (norms[i] * norms[j]);
    }
  }

  // Power iteration for top 2 principal components (fast, zero deps)
  const powerPc = (deflate = null) => {
    const v = new Float64Array(dim);
    for (let d = 0; d < dim; d++) v[d] = Math.sin(d * 1.618 + (deflate ? 2.1 : 0.3));
    for (let it = 0; it < 18; it++) {
      const proj = new Float64Array(nWin);
      for (let w = 0; w < nWin; w++) {
        let s = 0;
        for (let d = 0; d < dim; d++) s += X[w * dim + d] * v[d];
        proj[w] = s;
      }
      v.fill(0);
      for (let w = 0; w < nWin; w++) for (let d = 0; d < dim; d++) v[d] += X[w * dim + d] * proj[w];
      if (deflate) {
        let dot = 0;
        for (let d = 0; d < dim; d++) dot += v[d] * deflate[d];
        for (let d = 0; d < dim; d++) v[d] -= dot * deflate[d];
      }
      let nrm = 0;
      for (let d = 0; d < dim; d++) nrm += v[d] * v[d];
      nrm = Math.sqrt(nrm) || 1;
      for (let d = 0; d < dim; d++) v[d] /= nrm;
    }
    const coords = new Float32Array(nWin);
    for (let w = 0; w < nWin; w++) {
      let s = 0;
      for (let d = 0; d < dim; d++) s += X[w * dim + d] * v[d];
      coords[w] = s;
    }
    return { v, coords };
  };

  const pc1 = powerPc(null);
  const pc2 = powerPc(pc1.v);
  return { pc1: Array.from(pc1.coords), pc2: Array.from(pc2.coords), sim: Array.from(sim), anomaly: Array.from(anomaly), nWin, dim };
}

async function runFoundationEncode(payload) {
  const t0 = performance.now();
  const { key, device, windows, nWin, nCh, nPatches, nSamp, chPos } = payload;

  // Auto-load bundled official Meta FAIR UBM-XTiny (MEG or EEG) if not already loaded!
  let info = sessions.get(key);
  if (!info && (key === 'ubm-meg' || key === 'ubm-eeg')) {
    const url = new URL(`../models/ubm-xtiny-${device === 'eeg' ? 'eeg' : 'meg'}.onnx`, import.meta.url).href;
    info = await getSession(key, url);
  }
  if (!info) throw new Error(`Model "${key}" is not loaded yet.`);

  const feeds = {};
  const names = info.inputNames;
  const isBundledUbm = key === 'ubm-meg' || key === 'ubm-eeg';

  if (isBundledUbm) {
    // Exact Meta FAIR UBM-XTiny tensor contract: y [B, C, P, 100], channel_positions [C, 8|3]
    const P = nPatches || Math.max(1, Math.floor(nSamp / 100));
    const posDim = device === 'eeg' ? 3 : 8;
    feeds[names[0]] = new ort.Tensor('float32', windows, [nWin, nCh, P, 100]);
    feeds[names[1]] = new ort.Tensor('float32', chPos, [nCh, posDim]);
  } else {
    feeds[names[0]] = new ort.Tensor('float32', windows, [nWin, nCh, nSamp]);
    if (names.length > 1 && chPos) {
      feeds[names[1]] = new ort.Tensor('float32', chPos, [nCh, Math.floor(chPos.length / nCh)]);
    }
  }

  const out = await info.session.run(feeds);
  // Prefer UBM's 4 global summary register tokens [B, 4, 128] -> [B, 512] when available!
  const regOut = out.registers || out[info.outputNames[0]];
  const tokOut = out.tokens || null;
  const dims = regOut.dims;
  const flat = regOut.data;
  const outWin = dims[0] || nWin;

  let emb;
  let embDim;
  if (out.registers && dims.length === 3) {
    // Flatten the 4 Meta UBM register tokens per window -> [B, 512]
    embDim = dims[1] * dims[2];
    emb = new Float32Array(flat);
  } else if (dims.length === 3) {
    const T = dims[1], D = dims[2];
    emb = new Float32Array(outWin * D);
    for (let w = 0; w < outWin; w++) {
      for (let t = 0; t < T; t++) {
        for (let d = 0; d < D; d++) emb[w * D + d] += flat[(w * T + t) * D + d] / T;
      }
    }
    embDim = D;
  } else {
    embDim = Math.max(1, Math.floor(flat.length / outWin));
    emb = new Float32Array(flat);
  }

  // Per-channel UBM token deviation score (identifies outlier/artifact sensors in UBM latent space!)
  let chOutlier = null;
  if (tokOut && tokOut.dims.length === 3) {
    const P = nPatches || Math.max(1, Math.floor(tokOut.dims[1] / nCh));
    const D = tokOut.dims[2];
    const tData = tokOut.data;
    const chMean = new Float64Array(nCh * D);
    for (let w = 0; w < outWin; w++) {
      for (let c = 0; c < nCh; c++) {
        for (let p = 0; p < P; p++) {
          const base = (w * nCh * P + c * P + p) * D;
          for (let d = 0; d < D; d++) chMean[c * D + d] += tData[base + d] / (outWin * P);
        }
      }
    }
    const globalMean = new Float64Array(D);
    for (let c = 0; c < nCh; c++) for (let d = 0; d < D; d++) globalMean[d] += chMean[c * D + d] / nCh;
    chOutlier = Array.from({ length: nCh }, (_, c) => {
      let s = 0;
      for (let d = 0; d < D; d++) { const dv = chMean[c * D + d] - globalMean[d]; s += dv * dv; }
      return Math.sqrt(s / D);
    });
  }

  const stats = analyzeEmbeddings(emb, outWin, embDim);
  return {
    key,
    provider: info.provider,
    outputDims: dims,
    tokenDims: tokOut ? tokOut.dims : null,
    chOutlier,
    ms: performance.now() - t0,
    ...stats,
  };
}

// ================================================================ Message Loop
self.onmessage = async (e) => {
  const { id, cmd, payload } = e.data;
  try {
    let res;
    if (cmd === 'probe') {
      const gpu = await hasWebGpu();
      res = { webgpu: gpu, threads: ort.env.wasm.numThreads, ortVersion: '1.21.0' };
    } else if (cmd === 'iclabel') {
      res = await runIcLabel(payload);
    } else if (cmd === 'megnet') {
      res = await runMegNet(payload);
    } else if (cmd === 'load_model') {
      res = await loadCustomModel(payload);
    } else if (cmd === 'encode') {
      res = await runFoundationEncode(payload);
    } else {
      throw new Error(`Unknown NeuroAI command: ${cmd}`);
    }
    self.postMessage({ id, ok: true, res });
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err?.message || err) });
  }
};
