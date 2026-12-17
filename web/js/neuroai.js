// FixelFellow NeuroAI — In-Browser WebGPU / ONNX Foundation Model Engine.
// Integrates bundled MEGnet (MEG ICA CNN) & ICLabel (7-class EEG/MEG ICA Net) directly into
// Step 2 Preprocessing (automated EOG/ECG/Muscle/Line artifact rejection without auxiliary channels),
// plus native browser WebGPU support for Meta FAIR's Universal Brain Model (UBM .onnx) and custom ONNX models.

import { $, S, eng, toast, fmtMs, kv, esc, job, busy, markDone, table, csvRows } from './core.js';
import * as P from './plots.js';
import { Figure, bus } from './fig.js';

// ================================================================ Worker RPC Client
let worker = null;
let reqSeq = 0;
const pending = new Map();

function ensureWorker() {
  if (worker) return worker;
  worker = new Worker(new URL('./neuroai-worker.js', import.meta.url), { type: 'module' });
  worker.onmessage = (e) => {
    const { id, ok, res, error } = e.data;
    const p = pending.get(id);
    if (!p) return;
    pending.delete(id);
    if (ok) p.resolve(res);
    else p.reject(new Error(error || 'NeuroAI worker error'));
  };
  worker.onerror = (e) => {
    console.error('[NeuroAI worker]', e);
    toast('NeuroAI worker error: ' + (e.message || e), true);
  };
  return worker;
}

function aiCall(cmd, payload = {}, transfer = []) {
  const w = ensureWorker();
  const id = ++reqSeq;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    w.postMessage({ id, cmd, payload }, transfer);
  });
}

// Shared NeuroAI state
const AI = {
  probe: null,
  icaPred: null,     // { model, classes, provider, ms, results: [...] }
  ubmModel: null,    // { key, name, provider, inputNames, outputNames, sizeMB }
  ubmResult: null,   // { pc1, pc2, sim, anomaly, nWin, dim, outputDims, provider, ms, times }
};
S.neuroai = AI;

// ================================================================ 1. AI ICA Artifact Classification (MEGnet + ICLabel)
function chooseAutoModel() {
  if (!S.info) return 'iclabel';
  const hasMeg = S.info.channels?.some(c => c.kind === 'mag' || c.kind === 'grad');
  return hasMeg ? 'megnet' : 'iclabel';
}

export async function runAiIcaClassify(opts = {}) {
  if (!S.ica || !S.info) throw new Error('Fit FastICA first (Step 2) before running AI artifact classification.');
  const requested = opts.model || $('pre-ai-model')?.value || $('ai-ica-model')?.value || 'auto';
  const model = requested === 'auto' ? chooseAutoModel() : requested;
  const thr = opts.threshold ?? parseFloat($('pre-ai-thr')?.value || $('ai-ica-thr')?.value || '0.65');

  const nComp = S.ica.n_comp;
  const lay = S.topo.find(t => t.kind === 'mag') || S.topo.find(t => t.kind === 'eeg') || S.topo[0];
  if (!lay) throw new Error('No sensor topography layout available for ICA components.');

  // Pull real ICA component time courses at EXACT 250 Hz (15,000 samples for 60 s — exact MEGnet & ICLabel Nyquist rate!)
  const targetFs = 250;
  const dur = Math.min(S.info.duration, 60.0);
  const nPts = Math.max(500, Math.round(dur * targetFs));
  const mm = await eng.call('ica_sources_window', [0, dur, nPts]);
  const effSfreq = nPts / Math.max(0.5, dur);

  const components = [];
  for (let c = 0; c < nComp; c++) {
    let topo = S.icaTopos?.[c];
    if (!topo) topo = await eng.call('topomap', [lay.kind, -(c + 1), 0]);
    const trace = new Float32Array(nPts);
    for (let o = 0; o < nPts; o++) {
      const lo = mm[(c * nPts + o) * 2];
      const hi = mm[(c * nPts + o) * 2 + 1];
      trace[o] = 0.5 * (lo + hi);
    }
    components.push({ topo: new Float32Array(topo), trace });
  }

  const res = await job(`AI ICA (${model.toUpperCase()})`, () =>
    aiCall(model, { components, gridN: lay.grid, sfreq: effSfreq })
  );

  AI.icaPred = res;

  // Auto-flag high-confidence non-Brain artifact components in S.icaEx (EOG, ECG, Muscle, Line, Channel)
  const autoApply = ($('pre-ai-autoflag')?.checked ?? true);
  let flagged = [];
  res.results.forEach((r, c) => {
    const isBrainOrOther = r.label === 'Brain' || r.label === 'Brain / Other' || r.label === 'Other';
    const artProb = res.model === 'MEGnet'
      ? Math.max(r.eogProb, r.ecgProb)
      : Math.max(r.eogProb, r.ecgProb, r.muscleProb, r.probs[4] || 0, r.probs[5] || 0);
    if ((!isBrainOrOther && r.confidence >= thr) || artProb >= thr) flagged.push(c);
  });

  if (autoApply) {
    S.icaEx = new Set(flagged);
  }

  // Upgrade every ICA card in Step 2 (#ica-grid) with live AI classification pills!
  decorateIcaGrid(res, thr);

  // Redraw ICA time courses & Foundation AI figures
  const summary = `${res.model} (${res.provider.toUpperCase()}) · ${nComp} ICs in ${fmtMs(res.ms)} · AI flagged: ${flagged.map(c => 'IC' + String(c).padStart(2, '0')).join(', ') || 'none'}`;
  if ($('pre-ai-out')) $('pre-ai-out').textContent = summary;
  if ($('ica-out')) $('ica-out').textContent = summary;
  if ($('ai-ica-out')) $('ai-ica-out').textContent = summary;

  markDone('ai');
  fAiIca.redraw();
  renderAiTable();
  window.dispatchEvent(new CustomEvent('fx-ica-updated'));
  window.dispatchEvent(new CustomEvent('fx-ai-ica-done'));
  toast(`${res.model} classified ${nComp} components on ${res.provider.toUpperCase()} (${fmtMs(res.ms)})`, 'ok');
  return res;
}

const CLASS_COLORS = {
  'Brain': '#2DD48C',
  'Brain / Other': '#2DD48C',
  'Eye': '#FA4616',
  'Eye Blink': '#FA4616',
  'Eye Movement': '#FF7A45',
  'Heart': '#F25767',
  'Heartbeat': '#F25767',
  'Muscle': '#F5B922',
  'Line Noise': '#A855F7',
  'Channel Noise': '#06B6D4',
  'Other': '#95A4CC',
};

function decorateIcaGrid(res, thr) {
  const cards = document.querySelectorAll('#ica-grid .icacomp');
  cards.forEach((card, c) => {
    const r = res.results[c];
    if (!r) return;
    card.classList.toggle('ex', S.icaEx.has(c));
    let badge = card.querySelector('.ai-ic-badge');
    if (!badge) {
      badge = document.createElement('div');
      badge.className = 'ai-ic-badge';
      card.appendChild(badge);
    }
    const col = CLASS_COLORS[r.label] || '#5284FF';
    const pct = Math.round(r.confidence * 100);
    badge.innerHTML = `<span class="ai-dot" style="background:${col}"></span><b>${esc(r.label)}</b><span class="mono">${pct}%</span>`;
    badge.style.borderColor = r.confidence >= thr && r.label !== 'Brain' && r.label !== 'Brain / Other' ? col : 'var(--stroke)';
  });
}

// ================================================================ 2. Universal Brain (UBM) & Custom ONNX Loading
export async function loadFoundationOnnxFile(file, key = 'ubm') {
  const bytes = new Uint8Array(await file.arrayBuffer());
  const info = await job(`Load ONNX (${file.name})`, () =>
    aiCall('load_model', { key, name: file.name, bytes }, [bytes.buffer])
  );
  AI.ubmModel = info;
  updateModelHubUI();
  if ($('ai-ubm-run')) $('ai-ubm-run').disabled = false;
  toast(`Loaded ${file.name} (${info.sizeMB} MB) on ${info.provider.toUpperCase()}`, 'ok');
  return info;
}

// RobustScaler matching Meta FAIR UBM pretraining (median/IQR, clipped at ±20)
function robustScaleClip(arr, out, offset) {
  const sorted = Float32Array.from(arr).sort();
  const n = sorted.length;
  const med = sorted[n >> 1];
  const q25 = sorted[Math.floor(n * 0.25)];
  const q75 = sorted[Math.floor(n * 0.75)];
  const rawIqr = q75 - q25;
  const iqr = rawIqr > 1e-30 ? rawIqr : 1;
  for (let i = 0; i < n; i++) {
    out[offset + i] = Math.max(-20, Math.min(20, (arr[i] - med) / iqr));
  }
}

export async function runUniversalBrainEncode() {
  if (!S.info) throw new Error('Load a MEG or EEG recording in Step 1 first.');

  const hasMeg = S.info.channels?.some(c => !c.bad && (c.kind === 'mag' || c.kind === 'grad'));
  const hasEeg = S.info.channels?.some(c => !c.bad && c.kind === 'eeg');
  const devPref = $('ai-ubm-dev')?.value || 'auto';
  const device = devPref === 'auto' ? (hasMeg ? 'meg' : 'eeg') : devPref;
  const modelKey = AI.ubmModel ? AI.ubmModel.key : (device === 'eeg' ? 'ubm-eeg' : 'ubm-meg');

  // Exact Meta FAIR UBM-XTiny patch geometry: 200 Hz -> 0.5 s = 100 samples per patch!
  const nPatches = Math.max(2, Math.min(16, parseInt($('ai-ubm-patches')?.value || '4', 10)));
  const winSec = nPatches * 0.5;
  const nSamp = nPatches * 100;
  const maxWin = Math.max(2, Math.min(32, parseInt($('ai-ubm-nwin')?.value || '16', 10)));

  let picks = S.info.channels
    .map((c, i) => [c, i])
    .filter(([c]) => !c.bad && (device === 'meg' ? (c.kind === 'mag' || c.kind === 'grad') : c.kind === 'eeg'))
    .map(([, i]) => i);
  if (!picks.length) {
    // Fallback to whichever modality is present
    picks = S.info.channels.map((c, i) => [c, i]).filter(([c]) => !c.bad && (c.kind === 'mag' || c.kind === 'grad' || c.kind === 'eeg')).map(([, i]) => i);
  }
  if (!picks.length) throw new Error('No good MEG or EEG channels found.');
  // Keep up to 32 spatially distributed channels so WebGPU self-attention (C*P tokens) stays lightning fast!
  if (picks.length > 32) {
    const stride = Math.ceil(picks.length / 32);
    picks = picks.filter((_, k) => k % stride === 0).slice(0, 32);
  }
  const nCh = picks.length;
  const pickNames = picks.map(i => S.info.channels[i].name);

  const totalDur = S.info.duration;
  const nWin = Math.max(2, Math.min(maxWin, Math.floor(totalDur / winSec)));
  const windows = new Float32Array(nWin * nCh * nSamp);
  const times = [];

  for (let w = 0; w < nWin; w++) {
    const t0 = w * winSec;
    times.push(t0 + winSec * 0.5);
    const mm = await eng.call('raw_window', [new Uint32Array(picks), t0, winSec, nSamp]);
    for (let c = 0; c < nCh; c++) {
      const tmp = new Float32Array(nSamp);
      for (let s = 0; s < nSamp; s++) tmp[s] = 0.5 * (mm[(c * nSamp + s) * 2] + mm[(c * nSamp + s) * 2 + 1]);
      robustScaleClip(tmp, windows, (w * nCh + c) * nSamp);
    }
  }

  // Exact Meta UBM channel_positions: MEG [C, 8] (xyz m, normal, [is_mag, is_grad]) | EEG [C, 3] (xyz m)
  const posDim = device === 'eeg' ? 3 : 8;
  const chPos = new Float32Array(nCh * posDim);
  try {
    const sd = JSON.parse(await eng.call('sensors_and_dig'));
    if (sd?.sensors?.length) {
      const byName = new Map(sd.sensors.map(s => [s.name, s]));
      for (let c = 0; c < nCh; c++) {
        const ch = S.info.channels[picks[c]];
        const s = byName.get(ch.name) || sd.sensors[c % sd.sensors.length];
        chPos[c * posDim] = (s.r[0] || 0) * 0.001;
        chPos[c * posDim + 1] = (s.r[1] || 0) * 0.001;
        chPos[c * posDim + 2] = (s.r[2] || 0) * 0.001;
        if (posDim === 8) {
          chPos[c * 8 + 3] = s.n?.[0] || 0;
          chPos[c * 8 + 4] = s.n?.[1] || 0;
          chPos[c * 8 + 5] = s.n?.[2] || 1;
          chPos[c * 8 + 6] = ch.kind === 'mag' ? 1 : 0;
          chPos[c * 8 + 7] = ch.kind === 'grad' ? 1 : 0;
        }
      }
    }
  } catch { /* zeros trigger Meta UBM's learned unknown-position embedding! */ }

  const res = await job(`Meta UBM-XTiny (${device.toUpperCase()})`, () =>
    aiCall('encode', { key: modelKey, device, windows, nWin, nCh, nPatches, nSamp, chPos }, [windows.buffer, chPos.buffer])
  );
  res.times = times;
  res.pickNames = pickNames;
  res.device = device;
  AI.ubmResult = res;

  // Summarize top anomalous window & outlier channel
  let maxAnomIdx = 0;
  res.anomaly.forEach((v, i) => { if (v > res.anomaly[maxAnomIdx]) maxAnomIdx = i; });
  let topOutlierCh = '';
  if (res.chOutlier?.length) {
    let bestC = 0;
    res.chOutlier.forEach((v, i) => { if (v > res.chOutlier[bestC]) bestC = i; });
    topOutlierCh = ` · top outlier ch: ${pickNames[bestC]}`;
  }
  const msg = `UBM-XTiny (${device.toUpperCase()}, ${res.provider.toUpperCase()}) · ${nWin} wins × ${nCh} ch (${nPatches * 0.5}s, ${res.dim}D) in ${fmtMs(res.ms)} · peak anomaly @ ${times[maxAnomIdx].toFixed(1)}s${topOutlierCh}`;
  if ($('ai-ubm-out')) $('ai-ubm-out').textContent = msg;
  if ($('pre-ai-out')) $('pre-ai-out').textContent = msg;

  markDone('ai');
  fAiEmb.redraw();
  fAiSim.redraw();
  fAiAnom.redraw();
  renderAiTable();
  window.dispatchEvent(new CustomEvent('fx-ubm-updated'));
  toast(`Meta Universal Brain encoded ${nWin} windows on ${res.provider.toUpperCase()} (${fmtMs(res.ms)})`, 'ok');
  return res;
}

// Benchmark ALL 4 bundled WebGPU ONNX models (ICLabel, MEGnet, Meta UBM-XTiny MEG & EEG)
async function runEngineSelfCheck() {
  const b = $('ai-bench-btn');
  busy(b, true);
  try {
    const p = await aiCall('probe');
    AI.probe = p;
    const t0 = performance.now();
    const ic = await aiCall('load_model', { key: 'iclabel', name: 'ICLabelNet.onnx', url: new URL('../models/ICLabelNet.onnx', import.meta.url).href });
    const mg = await aiCall('load_model', { key: 'megnet', name: 'megnet.onnx', url: new URL('../models/megnet.onnx', import.meta.url).href });
    const um = await aiCall('load_model', { key: 'ubm-meg', name: 'ubm-xtiny-meg.onnx', url: new URL('../models/ubm-xtiny-meg.onnx', import.meta.url).href });
    const ue = await aiCall('load_model', { key: 'ubm-eeg', name: 'ubm-xtiny-eeg.onnx', url: new URL('../models/ubm-xtiny-eeg.onnx', import.meta.url).href });
    const totalMs = performance.now() - t0;
    const msg = `All 4 WebGPU models ready (ORT ${p.ortVersion}, ${fmtMs(totalMs)}) · UBM-MEG (${um.provider.toUpperCase()}, ${um.sizeMB} MB) · UBM-EEG (${ue.provider.toUpperCase()}, ${ue.sizeMB} MB) · ICLabel (${ic.provider.toUpperCase()}) · MEGnet (${mg.provider.toUpperCase()})`;
    if ($('ai-bench-out')) $('ai-bench-out').textContent = msg;
    updateModelHubUI(ic, mg, um, ue);
    toast(`All 4 bundled ONNX models compiled on WebGPU (${fmtMs(totalMs)})`, 'ok');
  } catch (e) {
    toast('NeuroAI engine check failed: ' + (e.message || e), true);
  } finally {
    busy(b, false);
  }
}

// ================================================================ 3. Interactive Foundation AI Figures
const fAiIca = new Figure($('f-ai-ica'), {
  id: 'ai-ica', section: 'ai', title: 'AI ICA Component Probabilities', subtitle: 'MEGnet / ICLabel artifact vs. neural breakdown · click any bar to toggle ICA exclusion', zoom: false, height: 380,
  empty: 'Fit FastICA in Step 2, then click "Classify ICA with AI" (MEGnet / ICLabel).',
  ready: () => !!AI.icaPred,
  render(ctx, w, h, f, pal) {
    const r = AI.icaPred;
    const n = r.results.length;
    const padL = 48, padR = 16, padT = 30, padB = 34;
    const pw = w - padL - padR, ph = h - padT - padB;
    const bw = Math.max(8, (pw / n) * 0.72), gap = pw / n;

    // Legend
    let lx = padL;
    ctx.font = `600 10.5px ${pal.font}`;
    r.classes.forEach(cls => {
      ctx.fillStyle = CLASS_COLORS[cls] || pal.acc2;
      ctx.fillRect(lx, 10, 9, 9);
      ctx.fillStyle = pal.dim;
      ctx.fillText(cls, lx + 13, 18);
      lx += ctx.measureText(cls).width + 24;
    });

    // Stacked bars per IC
    const hiIc = bus.get('icaComp');
    r.results.forEach((ic, idx) => {
      const x = padL + idx * gap + (gap - bw) / 2;
      let yCur = padT + ph;
      ic.probs.forEach((prob, ci) => {
        const bh = prob * ph;
        ctx.fillStyle = CLASS_COLORS[r.classes[ci]] || pal.acc2;
        ctx.fillRect(x, yCur - bh, bw, bh);
        yCur -= bh;
      });
      if (S.icaEx?.has(idx)) {
        ctx.strokeStyle = pal.bad;
        ctx.lineWidth = 2;
        ctx.strokeRect(x - 1, padT - 1, bw + 2, ph + 2);
      }
      if (hiIc === idx) {
        ctx.strokeStyle = pal.fg || '#ece6da';
        ctx.lineWidth = 2.4;
        ctx.strokeRect(x - 2, padT - 2, bw + 4, ph + 4);
      }
      ctx.fillStyle = hiIc === idx ? (pal.fg || '#ece6da') : S.icaEx?.has(idx) ? pal.bad : pal.dim;
      ctx.font = `600 10px ${pal.mono || 'monospace'}`;
      ctx.textAlign = 'center';
      ctx.fillText(`IC${idx}`, x + bw / 2, h - 12);
    });
    ctx.textAlign = 'left';
    return { x: padL, y: padT, w: pw, h: ph, gap, n };
  },
  hover(px, py, f) {
    const L = f.L, r = AI.icaPred;
    if (!L || !r || px < L.x) return null;
    const idx = Math.floor((px - L.x) / L.gap);
    if (idx < 0 || idx >= r.results.length) return null;
    const ic = r.results[idx];
    const lines = r.classes.map((cls, ci) => `${cls}: ${(ic.probs[ci] * 100).toFixed(1)}%`).join('<br>');
    return {
      html: `<b>IC${String(idx).padStart(2, '0')} · ${esc(ic.label)} (${(ic.confidence * 100).toFixed(1)}%)</b><br>${lines}`,
      anchor: { space: 'px', x: px, y: py },
      onHover: () => bus.set('icaComp', idx, 'ai-ica'),
    };
  },
  click(px, py, hit, f) {
    const L = f.L, r = AI.icaPred;
    if (!L || !r) return;
    const idx = Math.floor((px - L.x) / L.gap);
    if (idx >= 0 && idx < r.results.length) {
      S.icaEx.has(idx) ? S.icaEx.delete(idx) : S.icaEx.add(idx);
      decorateIcaGrid(r, parseFloat($('pre-ai-thr')?.value || '0.65'));
      fAiIca.redraw();
      renderAiTable();
    }
  },
  csv() {
    const r = AI.icaPred;
    return csvRows(['component', 'label', 'confidence', ...r.classes], r.results.map((ic, i) => [`IC${i}`, ic.label, ic.confidence.toFixed(4), ...ic.probs.map(v => v.toFixed(4))]));
  },
});

const fAiEmb = new Figure($('f-ai-emb'), {
  id: 'ai-emb', section: 'ai', title: 'Universal Brain Latent Manifold (PCA)', subtitle: 'brain-state trajectory, drift & outlier windows (blue → orange = time)', zoom: 'xy', height: 380,
  empty: 'Click "Encode with Meta UBM" to map brain-state trajectories, recording drift, and outlier windows in 2D latent space.',
  ready: () => !!AI.ubmResult,
  render(ctx, w, h, f, pal) {
    const r = AI.ubmResult;
    const padL = 48, padR = 24, padT = 30, padB = 38;
    const pw = w - padL - padR, ph = h - padT - padB;
    const minX = Math.min(...r.pc1), maxX = Math.max(...r.pc1);
    const minY = Math.min(...r.pc2), maxY = Math.max(...r.pc2);
    const X = (v) => padL + ((v - minX) / (maxX - minX || 1)) * pw;
    const Y = (v) => padT + ph - ((v - minY) / (maxY - minY || 1)) * ph;

    // Subtle axes crosshair at origin if inside range
    ctx.strokeStyle = pal.grid || 'rgba(140,160,210,0.14)';
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, pw, ph);

    // Time legend (Start -> End)
    ctx.font = `600 10.5px ${pal.font}`;
    ctx.fillStyle = 'rgb(60,120,255)';
    ctx.beginPath(); ctx.arc(padL + 6, 15, 4, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = pal.dim;
    ctx.fillText(`start (${r.times[0].toFixed(1)}s)`, padL + 14, 19);
    ctx.fillStyle = 'rgb(250,70,25)';
    ctx.beginPath(); ctx.arc(padL + 106, 15, 4, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = pal.dim;
    ctx.fillText(`end (${r.times[r.nWin - 1].toFixed(1)}s)`, padL + 114, 19);

    // Trajectory line
    ctx.strokeStyle = 'rgba(82,132,255,0.45)';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    const pts = r.pc1.map((v, i) => [X(v), Y(r.pc2[i])]);
    pts.forEach(([x, y], i) => { i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); });
    ctx.stroke();

    // Window nodes colored by time progression (UF Blue -> UF Orange) + synchronized highlight ring
    const hiWin = bus.get('aiWin');
    pts.forEach(([x, y], i) => {
      const t = i / Math.max(1, r.nWin - 1);
      ctx.fillStyle = `rgb(${Math.round(60 + t * 190)}, ${Math.round(120 - t * 50)}, ${Math.round(255 - t * 230)})`;
      ctx.beginPath();
      ctx.arc(x, y, hiWin === i ? 8 : 5.5, 0, Math.PI * 2);
      ctx.fill();
      if (hiWin === i) {
        ctx.strokeStyle = pal.fg || '#ece6da';
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.arc(x, y, 11.5, 0, Math.PI * 2);
        ctx.stroke();
      }
    });

    // Axis labels
    ctx.fillStyle = pal.dim;
    ctx.font = `11px ${pal.font}`;
    ctx.textAlign = 'center';
    ctx.fillText('PC 1 (Primary UBM Latent Axis)', padL + pw / 2, h - 10);
    ctx.save();
    ctx.translate(15, padT + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('PC 2 (Secondary Axis)', 0, 0);
    ctx.restore();
    ctx.textAlign = 'left';
    return { x: padL, y: padT, w: pw, h: ph, pts };
  },
  hover(px, py, f) {
    const L = f.L, r = AI.ubmResult;
    if (!L?.pts || !r) return null;
    let best = -1, bestD = 18;
    L.pts.forEach(([x, y], i) => {
      const d = Math.hypot(px - x, py - y);
      if (d < bestD) { bestD = d; best = i; }
    });
    if (best < 0) return null;
    return {
      html: `<b>Window ${best + 1} · ${r.times[best].toFixed(1)} s</b><br>PC1: ${r.pc1[best].toFixed(3)} · PC2: ${r.pc2[best].toFixed(3)}<br>Anomaly (1 − cos): ${r.anomaly[best].toFixed(4)}<br><span class="dim">Click to sync raw signal time</span>`,
      anchor: { space: 'px', x: L.pts[best][0], y: L.pts[best][1] },
      onHover: () => bus.set('aiWin', best, 'ai-emb'),
    };
  },
  click(px, py, hit, f) {
    const L = f.L, r = AI.ubmResult;
    if (!L?.pts || !r) return;
    let best = -1, bestD = 22;
    L.pts.forEach(([x, y], i) => { const d = Math.hypot(px - x, py - y); if (d < bestD) { bestD = d; best = i; } });
    if (best >= 0) {
      bus.set('aiWin', best, 'ai-emb-click');
      bus.set('rawTime', r.times[best], 'ai-emb-click');
    }
  },
});

const fAiSim = new Figure($('f-ai-sim'), {
  id: 'ai-sim', section: 'ai', title: 'Representational Similarity (RSM)', subtitle: 'recurring neural states (warm blocks) vs. transitions & artifacts (cool stripes)', zoom: false, height: 380,
  empty: 'Encode recording windows with Meta UBM to inspect recurring brain states, stationarity, and state transitions.',
  ready: () => !!AI.ubmResult,
  render(ctx, w, h, f, pal) {
    const r = AI.ubmResult, n = r.nWin;
    const Z = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => r.sim[i * n + j]));
    const xs = r.times.map(t => +t.toFixed(1));
    const L = P.heatmap(ctx, w, h, pal, { xs, ys: xs, Z, view: f.view, xlabel: 'window time (s)', ylabel: 'window time (s)', unit: 'cos', signed: true, cmap: 'ufdiv' });
    const hiWin = bus.get('aiWin');
    if (L && hiWin != null && hiWin >= 0 && hiWin < n) {
      const cw = L.w / n, ch = L.h / n;
      const rx = L.x + hiWin * cw;
      const ry = L.y + (n - 1 - hiWin) * ch;
      ctx.save();
      ctx.strokeStyle = pal.fg || '#ece6da';
      ctx.lineWidth = 1.6;
      ctx.strokeRect(rx, L.y, cw, L.h);
      ctx.strokeRect(L.x, ry, L.w, ch);
      ctx.restore();
    }
    return L;
  },
  hover(px, py, f) {
    const L = f.L, r = AI.ubmResult;
    if (!L || !r || px < L.x || px > L.x + L.w || py < L.y || py > L.y + L.h) return null;
    const n = r.nWin;
    const j = Math.max(0, Math.min(n - 1, Math.floor(((px - L.x) / L.w) * n)));
    const i = Math.max(0, Math.min(n - 1, Math.floor((1 - (py - L.y) / L.h) * n)));
    const c = r.sim[i * n + j];
    const interp = i === j ? 'same window' : c > 0.35 ? 'similar neural state' : c < -0.35 ? 'divergent / transition state' : 'weakly related';
    return {
      html: `<b>${r.times[i].toFixed(1)} s × ${r.times[j].toFixed(1)} s</b><br>Similarity: <b>${c.toFixed(3)}</b> (${interp})`,
      anchor: { space: 'px', x: px, y: py },
      onHover: () => bus.set('aiWin', j, 'ai-sim'),
    };
  },
  click(px, py, hit, f) {
    const L = f.L, r = AI.ubmResult;
    if (!L || !r || px < L.x || px > L.x + L.w) return;
    const j = Math.max(0, Math.min(r.nWin - 1, Math.floor(((px - L.x) / L.w) * r.nWin)));
    bus.set('aiWin', j, 'ai-sim-click');
    bus.set('rawTime', r.times[j], 'ai-sim-click');
  },
});

const fAiAnom = new Figure($('f-ai-anom'), {
  id: 'ai-anom', section: 'ai', title: 'Neural Anomaly / Artifact Score', subtitle: 'transient bursts, head jolts & non-stationary artifacts (1 − cos from UBM centroid)', zoom: 'x', height: 340,
  empty: 'Encode windows with Meta UBM to flag transient bursts, head jolts, SQUID jumps, and outlier channels for QC.',
  ready: () => !!AI.ubmResult,
  render(ctx, w, h, f, pal) {
    const r = AI.ubmResult;
    const mean = r.anomaly.reduce((a, b) => a + b, 0) / Math.max(1, r.nWin);
    const sd = Math.sqrt(r.anomaly.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, r.nWin));
    const thr = mean + 2 * sd;
    const L = P.lines(ctx, w, h, pal, { xs: r.times, ys: [r.anomaly], colors: [pal.acc], lw: 2.2, view: f.view, xlabel: 'time (s)', ylabel: 'anomaly (1 - cos)' });
    if (L && L.Y) {
      const yThr = L.Y(thr);
      if (yThr >= L.y && yThr <= L.y + L.h) {
        ctx.save();
        ctx.strokeStyle = pal.bad || '#f25767';
        ctx.setLineDash([5, 4]);
        ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.moveTo(L.x, yThr); ctx.lineTo(L.x + L.w, yThr); ctx.stroke();
        ctx.fillStyle = pal.bad || '#f25767';
        ctx.font = `600 10px ${pal.mono || 'monospace'}`;
        ctx.fillText(`+2 SD outlier threshold (${thr.toFixed(4)})`, L.x + 8, Math.max(L.y + 12, yThr - 5));
        ctx.restore();
      }
      const hiWin = bus.get('aiWin');
      if (hiWin != null && hiWin >= 0 && hiWin < r.nWin && L.X) {
        const hx = L.X(r.times[hiWin]);
        const hy = L.Y(r.anomaly[hiWin]);
        ctx.save();
        ctx.strokeStyle = pal.fg || '#ece6da';
        ctx.setLineDash([3, 3]);
        ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.moveTo(hx, L.y); ctx.lineTo(hx, L.y + L.h); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = pal.acc;
        ctx.beginPath(); ctx.arc(hx, hy, 5.5, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = pal.fg || '#ece6da';
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.restore();
      }
    }
    return { ...L, mean, sd, thr };
  },
  hover(px, py, f) {
    const L = f.L, r = AI.ubmResult;
    if (!L || !r || !L.X || px < L.x || px > L.x + L.w) return null;
    let best = 0, bestD = Infinity;
    r.times.forEach((t, i) => {
      const d = Math.abs(px - L.X(t));
      if (d < bestD) { bestD = d; best = i; }
    });
    const val = r.anomaly[best];
    const z = L.sd > 0 ? (val - L.mean) / L.sd : 0;
    const flag = val >= L.thr ? '<b style="color:var(--bad)">Outlier burst (&gt; +2 SD)</b>' : '<span style="color:var(--ok)">Within typical manifold</span>';
    return {
      html: `<b>Window ${best + 1} · ${r.times[best].toFixed(1)} s</b><br>Anomaly (1 − cos): <b>${val.toFixed(4)}</b> (z = ${z >= 0 ? '+' : ''}${z.toFixed(2)})<br>${flag}`,
      anchor: { space: 'px', x: L.X(r.times[best]), y: L.Y(val) },
      onHover: () => bus.set('aiWin', best, 'ai-anom'),
    };
  },
  click(px, py, hit, f) {
    const L = f.L, r = AI.ubmResult;
    if (!L || !r || !L.X) return;
    let best = 0, bestD = Infinity;
    r.times.forEach((t, i) => { const d = Math.abs(px - L.X(t)); if (d < bestD) { bestD = d; best = i; } });
    bus.set('aiWin', best, 'ai-anom-click');
    bus.set('rawTime', r.times[best], 'ai-anom-click');
  },
});

// Live 4-way cross-figure synchronization for Step 13 UBM & ICA
bus.on('aiWin', (idx) => {
  if (AI.ubmResult) {
    fAiEmb.redraw();
    fAiSim.redraw();
    fAiAnom.redraw();
    if (!AI.icaPred) {
      $('ai-table')?.querySelectorAll('tbody tr').forEach((tr, i) => tr.classList.toggle('hl-sync', i === idx));
    }
  }
});

bus.on('icaComp', (idx) => {
  if (AI.icaPred) {
    fAiIca.redraw();
    $('ai-table')?.querySelectorAll('tbody tr').forEach((tr, i) => tr.classList.toggle('hl-sync', i === idx));
  }
  document.querySelectorAll('#ica-grid .icacomp').forEach((card, i) => card.classList.toggle('hl-sync', i === idx));
});

// ================================================================ 4. Tables & Hub Status
function renderAiTable() {
  const el = $('ai-table');
  if (!el) return;
  if (AI.icaPred) {
    const r = AI.icaPred;
    el.innerHTML = table(
      ['IC', 'AI Label', 'Conf.', 'EOG', 'ECG', 'Brain', 'Action'],
      r.results.map((ic, i) => [
        `IC${String(i).padStart(2, '0')}`,
        `<span class="swatch" style="background:${CLASS_COLORS[ic.label] || '#5284FF'}"></span><b>${esc(ic.label)}</b>`,
        `${(ic.confidence * 100).toFixed(1)}%`,
        `${(ic.eogProb * 100).toFixed(0)}%`,
        `${(ic.ecgProb * 100).toFixed(0)}%`,
        `${(ic.brainProb * 100).toFixed(0)}%`,
        S.icaEx?.has(i) ? '<b style="color:var(--bad)">Exclude</b>' : '<span style="color:var(--ok)">Keep</span>',
      ]),
      { num: [2, 3, 4, 5] }
    );
    if ($('ai-note')) $('ai-note').textContent = `${r.model} · ${r.provider.toUpperCase()} · ${fmtMs(r.ms)}`;
    el.querySelectorAll('tbody tr').forEach((tr, i) => {
      tr.style.cursor = 'pointer';
      tr.onmouseenter = () => bus.set('icaComp', i, 'ai-table');
      tr.onclick = () => {
        S.icaEx.has(i) ? S.icaEx.delete(i) : S.icaEx.add(i);
        decorateIcaGrid(r, parseFloat($('pre-ai-thr')?.value || '0.65'));
        fAiIca.redraw();
        renderAiTable();
      };
    });
  } else if (AI.ubmResult) {
    const r = AI.ubmResult;
    el.innerHTML = table(
      ['Window', 'Time (s)', 'PC1', 'PC2', 'Anomaly'],
      r.times.map((t, i) => [i + 1, t.toFixed(1), r.pc1[i].toFixed(3), r.pc2[i].toFixed(3), r.anomaly[i].toFixed(3)]),
      { num: [0, 1, 2, 3, 4] }
    );
    el.querySelectorAll('tbody tr').forEach((tr, i) => {
      tr.style.cursor = 'pointer';
      tr.onmouseenter = () => bus.set('aiWin', i, 'ai-table');
      tr.onclick = () => { bus.set('aiWin', i, 'ai-table'); bus.set('rawTime', r.times[i], 'ai-table'); };
    });
  }
}

function updateModelHubUI(ic, mg, um, ue) {
  const ubmPill = $('ai-ubm-status');
  if (ubmPill) {
    if (AI.ubmModel) {
      ubmPill.textContent = `${AI.ubmModel.name} · ${AI.ubmModel.provider.toUpperCase()} (${AI.ubmModel.sizeMB} MB)`;
      ubmPill.classList.add('on');
    } else if (um && ue) {
      ubmPill.textContent = `Ready · ${um.provider.toUpperCase()} · ${um.sizeMB} MB (MEG + EEG)`;
      ubmPill.classList.add('on');
    }
  }
  if (ic && $('ai-iclabel-status')) {
    $('ai-iclabel-status').textContent = `Ready · ${ic.provider.toUpperCase()} · ${ic.sizeMB} MB`;
    $('ai-iclabel-status').classList.add('on');
  }
  if (mg && $('ai-megnet-status')) {
    $('ai-megnet-status').textContent = `Ready · ${mg.provider.toUpperCase()} · ${mg.sizeMB} MB`;
    $('ai-megnet-status').classList.add('on');
  }
}

// ================================================================ Init Wiring
export function initNeuroAI() {
  // Probe WebGPU availability immediately on startup (non-blocking)
  aiCall('probe').then(p => {
    AI.probe = p;
    if ($('ai-runtime-badge')) {
      $('ai-runtime-badge').textContent = `ONNX Runtime Web ${p.ortVersion} · ${p.webgpu ? 'WebGPU ✓' : 'WASM SIMD ✓'} (${p.threads}t)`;
      $('ai-runtime-badge').classList.add('on');
    }
  }).catch(() => {});

  // Wire Step 2 Preprocessing AI Artifact Classifier button
  const bindClassify = (btnId, modelOverride) => {
    const b = $(btnId);
    if (!b) return;
    b.onclick = async () => {
      busy(b, true);
      try { await runAiIcaClassify(modelOverride ? { model: modelOverride } : {}); }
      catch (e) { toast(String(e.message || e), true); }
      finally { busy(b, false); }
    };
  };
  bindClassify('pre-ai-run');
  bindClassify('ai-ica-run');
  bindClassify('ai-quick-megnet', 'megnet');
  bindClassify('ai-quick-iclabel', 'iclabel');

  // Wire Meta Universal Brain / Custom ONNX file upload + drag-drop
  const onFile = async (f) => {
    if (!f) return;
    try { await loadFoundationOnnxFile(f, 'ubm'); }
    catch (e) { toast('ONNX load failed: ' + (e.message || e), true); }
  };
  $('in-ubm-onnx')?.addEventListener('change', (e) => { onFile(e.target.files?.[0]); e.target.value = ''; });
  const drop = $('drop-ubm');
  if (drop) {
    drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
    drop.addEventListener('dragleave', () => drop.classList.remove('over'));
    drop.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('over'); onFile(e.dataTransfer.files?.[0]); });
  }

  ['ai-ubm-run', 'ai-quick-ubm', 'pre-ubm-scan'].forEach(id => {
    $(id)?.addEventListener('click', async () => {
      const b = $(id);
      busy(b, true);
      try { await runUniversalBrainEncode(); }
      catch (e) { toast(String(e.message || e), true); }
      finally { busy(b, false); }
    });
  });

  $('ai-bench-btn')?.addEventListener('click', runEngineSelfCheck);

  // Copy exporter CLI command button
  $('ai-copy-export')?.addEventListener('click', () => {
    const cmd = 'python tools/export_ubm_onnx.py --size xtiny --device meg --fp16';
    navigator.clipboard?.writeText(cmd);
    toast('Copied Meta Universal Brain ONNX export command', 'ok');
  });
}
