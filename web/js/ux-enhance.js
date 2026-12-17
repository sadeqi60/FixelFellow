// FixelFellow UI Ergonomics, Section Sub-Tabs, brainMAT Info Popover & Live Cross-Link Bar.
// Preserves 100% of the Rust/WASM/WebGPU neuroimaging engine while eliminating repeated plot clutter
// and synchronizing every figure interactively via the shared `bus`.

import { S, esc } from './core.js';
import { bus, figures } from './fig.js';

const rail = document.getElementById('steps');
const pinBtn = document.getElementById('drawer-pin');
const drawerToggle = document.getElementById('btn-drawer-toggle');
const railToggle = document.getElementById('btn-rail-toggle');
const cmdTrigger = document.getElementById('btn-cmd-k');
const progFill = document.getElementById('rail-prog-fill');
const progPct = document.getElementById('rail-prog-pct');

// 1. Default-open pinned controls drawer on wide viewports (first visit)
try {
  const savedPin = localStorage.getItem('ff-drawer-pin');
  if (savedPin === null && window.innerWidth >= 1260 && pinBtn && !document.body.classList.contains('drawer-pinned')) {
    pinBtn.click();
    localStorage.setItem('ff-drawer-pin', '1');
  }
  pinBtn?.addEventListener('click', () => {
    setTimeout(() => {
      localStorage.setItem('ff-drawer-pin', document.body.classList.contains('drawer-pinned') ? '1' : '0');
    }, 20);
  });
} catch (e) { /* ignore storage errors */ }

drawerToggle?.addEventListener('click', () => {
  if (pinBtn) pinBtn.click();
  else document.body.classList.toggle('drawer-pinned');
});

// 2. Collapsible left sidebar
try {
  if (localStorage.getItem('ff-rail-compact') === '1' || window.innerWidth < 1180) {
    document.body.classList.add('rail-compact');
  }
} catch (e) { /* ignore */ }

railToggle?.addEventListener('click', () => {
  document.body.classList.toggle('rail-compact');
  try {
    localStorage.setItem('ff-rail-compact', document.body.classList.contains('rail-compact') ? '1' : '0');
  } catch (e) { /* ignore */ }
  window.dispatchEvent(new Event('resize'));
});

// 2.5 Collapsible Inputs Readiness card on Step 1 so Raw/PSD/Sensors are immediately visible
const inpWrap = document.getElementById('inputs-card-wrap');
const inpBtn = document.getElementById('btn-toggle-inputs');
inpBtn?.addEventListener('click', (e) => {
  e.stopPropagation();
  const collapsed = inpWrap.classList.toggle('is-collapsed');
  inpBtn.textContent = collapsed ? 'Show details ▾' : 'Hide details ▴';
});

// 3. Live step progress indicator in sidebar header
const updateProgress = () => {
  if (!rail || !progFill || !progPct) return;
  const btns = [...rail.querySelectorAll('button[data-view]')];
  const done = btns.filter(b => b.classList.contains('done')).length;
  const pct = btns.length ? Math.round((done / btns.length) * 100) : 0;
  progFill.style.width = `${pct}%`;
  progPct.textContent = `${done}/${btns.length}`;
};
if (rail) {
  updateProgress();
  new MutationObserver(updateProgress).observe(rail, { attributes: true, subtree: true, attributeFilter: ['class'] });
}

// 4. brainMAT-Style Topbar Info ▾ Provenance Popover
const infoBtn = document.getElementById('btn-info-pop');
const infoPop = document.getElementById('ff-info-popover');
const infoClose = document.getElementById('ff-info-close');
const infoSummary = document.getElementById('ff-info-summary');

function refreshInfoSummary() {
  if (!infoSummary) return;
  const parts = [];
  if (S.info) {
    parts.push(`${S.info.n_channels} ch · ${S.info.sfreq?.toFixed(0)} Hz · ${S.info.duration?.toFixed(1)} s`);
  } else {
    parts.push('No recording loaded');
  }
  if (S.atlases?.[S.curAtlas]?.name) parts.push(`Atlas: ${S.atlases[S.curAtlas].name}`);
  parts.push(S.neuroai?.probe?.webgpu ? 'WebGPU ONNX ✓' : 'WASM SIMD ✓');
  infoSummary.textContent = parts.join('  ·  ');
}

infoBtn?.addEventListener('click', (e) => {
  e.stopPropagation();
  refreshInfoSummary();
  const next = !infoPop.hidden;
  infoPop.hidden = next;
  infoBtn.textContent = next ? 'Info ▾' : 'Info ▴';
});
infoClose?.addEventListener('click', () => {
  if (infoPop) infoPop.hidden = true;
  if (infoBtn) infoBtn.textContent = 'Info ▾';
});
document.addEventListener('click', (e) => {
  if (infoPop && !infoPop.hidden && !infoPop.contains(e.target) && e.target !== infoBtn) {
    infoPop.hidden = true;
    if (infoBtn) infoBtn.textContent = 'Info ▾';
  }
});

// 5. Zero-Redundancy Section Sub-Tab Engine
// Organizes multi-mode sections into crisp, non-overlapping sub-views while keeping every DOM figure intact.
const SECTION_TABS = {
  mri: {
    default: 'slices',
    tabs: [
      { id: 'slices', label: 'Slices & Segmentation', areas: ['sl', 'lab'], ready: () => !!(S.mri || S.anatReady) },
      { id: 'cortex', label: '3D Cortex, Deep Nuclei & Atlas', areas: ['a3', 'dp', 'gg', 'at'], ready: () => !!(S.surf?.lh || S.atlases?.length) },
      { id: 'fs', label: 'FreeSurfer Morphometry', areas: ['fs', 'fst'], ready: () => !!S.fs },
    ],
  },
  source: {
    default: 'evoked',
    tabs: [
      { id: 'evoked', label: 'Evoked Source Activity', areas: ['s3', 'tc', 'gs', 'roi'], ready: () => !!S.stc },
      { id: 'spectra', label: 'Spectral & Band Power', areas: ['bm', 'rp', 'sp'], ready: () => !!(S.srcSpec || S.rpsd) },
    ],
  },
  conn: {
    default: 'connectome',
    tabs: [
      { id: 'connectome', label: 'Connectome & Hubs', areas: ['mx', 'c3', 'ch', 'tab'], ready: () => !!S.conn },
      { id: 'dynamics', label: 'Dynamic & Regional Strength', areas: ['dyn', 'gg', 'st'], ready: () => !!S.conn },
    ],
  },
  hmm: {
    default: 'timeline',
    tabs: [
      { id: 'timeline', label: 'State Timeline & Transitions', areas: ['tc', 'tr', 'st', 'tab'], ready: () => !!S.hmm },
      { id: 'spatial', label: 'Topography & Coherence', areas: ['pw', 'coh', 'psd'], ready: () => !!S.hmm },
    ],
  },
  sleep: {
    default: 'macro',
    tabs: [
      { id: 'macro', label: 'Hypnogram & Spectrogram', areas: ['hy', 'sg', 'st'], ready: () => !!S.sleep },
      { id: 'micro', label: 'Band Power, Spindles & Slow Waves', areas: ['bp', 'sa', 'sw'], ready: () => !!S.sleep },
    ],
  },
  ana: {
    default: 'tfr',
    tabs: [
      { id: 'tfr', label: 'Time–Frequency (TFR & ITC)', areas: ['tf', 'itc'], ready: () => !!S.tfr },
      { id: 'dec', label: 'Multivariate Decoding', areas: ['dec', 'tab'], ready: () => !!S.dec },
      { id: 'cluster', label: 'Cluster Permutation', areas: ['cs', 'ct', 'tab'], ready: () => !!S.cluster },
      { id: 'group', label: 'Group Analysis', areas: ['gr', 'gd', 'tab'], ready: () => !!S.group },
    ],
  },
  fmri: {
    default: 'glm',
    tabs: [
      { id: 'glm', label: 'Activation & GLM Design', areas: ['sl', 'tc', 'dm', 'tab'], ready: () => !!S.fmri?.glm },
      { id: 'qc', label: 'QC, Carpet & Connectivity', areas: ['mo', 'cp', 'cm'], ready: () => !!S.fmri?.info },
    ],
  },
  mm: {
    default: 'prior',
    tabs: [
      { id: 'prior', label: 'fMRI-Informed Source', areas: ['pr', 'pl', 'wt', 'tc'], ready: () => !!S.mm?.prior },
      { id: 'fusion', label: 'Network Fusion & Null Test', areas: ['mx', 'sc', 'nu', 'tab'], ready: () => !!S.mm?.net },
    ],
  },
  ai: {
    default: 'ica',
    tabs: [
      { id: 'ica', label: 'ICA Artifact Classifier', areas: ['hub', 'ica', 'tab'], ready: () => !!S.neuroai?.icaPred },
      { id: 'ubm', label: 'Universal Brain (PCA · RSM · Anomaly)', areas: ['hub', 'guide', 'emb', 'sim', 'ano'], ready: () => !!S.neuroai?.ubmResult },
    ],
  },
};

const activeSubtab = {};

function getArea(el) {
  const s = el.getAttribute('style') || '';
  const m = s.match(/grid-area\s*:\s*([a-zA-Z0-9_-]+)/);
  return m ? m[1] : '';
}

function redrawSectionFigures(sec) {
  requestAnimationFrame(() => {
    window.dispatchEvent(new Event('resize'));
    sec.querySelectorAll('.fig').forEach(el => {
      if (el.classList.contains('sub-hidden')) return;
      for (const fig of figures.values()) {
        if (fig.host === el) { try { fig.resize(); fig.draw(); } catch { /* ignore */ } }
      }
    });
  });
}

function selectSubtab(viewId, tabId) {
  const cfg = SECTION_TABS[viewId];
  const sec = document.getElementById(`view-${viewId}`);
  const dash = sec?.querySelector(':scope > .dash');
  if (!cfg || !sec || !dash) return;
  const tab = cfg.tabs.find(t => t.id === tabId) || cfg.tabs[0];
  activeSubtab[viewId] = tab.id;
  dash.dataset.st = tab.id;

  const allow = new Set(tab.areas);
  [...dash.children].forEach(ch => {
    const area = getArea(ch);
    if (!area) return;
    ch.classList.toggle('sub-hidden', !allow.has(area));
  });

  sec.querySelectorAll('.sec-subtab').forEach(b => {
    b.classList.toggle('active', b.dataset.st === tab.id);
    const tDef = cfg.tabs.find(t => t.id === b.dataset.st);
    b.classList.toggle('has-data', !!tDef?.ready?.());
  });

  redrawSectionFigures(sec);
}

window.ffSelectSubtab = selectSubtab;

function refreshSubtabDots() {
  Object.entries(SECTION_TABS).forEach(([viewId, cfg]) => {
    const sec = document.getElementById(`view-${viewId}`);
    if (!sec) return;
    sec.querySelectorAll('.sec-subtab').forEach(b => {
      const tDef = cfg.tabs.find(t => t.id === b.dataset.st);
      b.classList.toggle('has-data', !!tDef?.ready?.());
    });
  });
}

// Mount sub-tab bars cleanly inside each multi-mode section
Object.entries(SECTION_TABS).forEach(([viewId, cfg]) => {
  const sec = document.getElementById(`view-${viewId}`);
  const dash = sec?.querySelector(':scope > .dash');
  if (!sec || !dash) return;
  const bar = document.createElement('div');
  bar.className = 'sec-subtabs';
  bar.setAttribute('role', 'tablist');
  bar.innerHTML = cfg.tabs.map(t =>
    `<button type="button" class="sec-subtab" role="tab" data-st="${t.id}"><span class="st-dot"></span><span>${esc(t.label)}</span></button>`
  ).join('') + `<span class="sec-subtab-meta">Linked view</span>`;
  dash.parentNode.insertBefore(bar, dash);
  bar.querySelectorAll('.sec-subtab').forEach(btn => {
    btn.addEventListener('click', () => selectSubtab(viewId, btn.dataset.st));
  });
  selectSubtab(viewId, cfg.default);
});

// Refresh dots when navigating between steps
rail?.addEventListener('click', () => setTimeout(refreshSubtabDots, 60));
window.addEventListener('fx-ica-updated', refreshSubtabDots);
window.addEventListener('fx-ubm-updated', () => { refreshSubtabDots(); selectSubtab('ai', 'ubm'); });
window.addEventListener('fx-ai-ica-done', () => { refreshSubtabDots(); selectSubtab('ai', 'ica'); });

// 6. Live Cross-Link Context Bar (visualizes real-time synchronization across all figures!)
const linkBar = document.getElementById('fx-link-bar');
const linkChips = document.getElementById('fx-link-chips');
const linkClear = document.getElementById('fx-link-clear');

const linkState = { time: null, channel: null, roi: null, edge: null, icaComp: null, aiWin: null, hmmState: null };

function renderLinkBar() {
  if (!linkBar || !linkChips) return;
  const chips = [];
  if (linkState.time != null && Number.isFinite(linkState.time)) {
    chips.push({ k: 'time', col: '#4F7BFF', lbl: 'Time', val: `${(linkState.time * 1000).toFixed(0)} ms`, go: 'evoked' });
  }
  if (linkState.channel) {
    chips.push({ k: 'channel', col: '#5284FF', lbl: 'Sensor', val: String(linkState.channel), go: 'data' });
  }
  if (linkState.roi) {
    const a = S.atlases?.[linkState.roi.atlas];
    const nm = a?.labels?.[linkState.roi.p] || `ROI #${linkState.roi.p}`;
    chips.push({ k: 'roi', col: '#FA4616', lbl: 'ROI', val: nm, go: 'source' });
  }
  if (linkState.edge) {
    const c = S.conn;
    const n1 = c?.labels?.[linkState.edge.i] || `#${linkState.edge.i}`;
    const n2 = c?.labels?.[linkState.edge.j] || `#${linkState.edge.j}`;
    chips.push({ k: 'edge', col: '#38d399', lbl: 'Edge', val: `${n1} ↔ ${n2}`, go: 'conn' });
  }
  if (linkState.icaComp != null) {
    const ic = `IC${String(linkState.icaComp).padStart(2, '0')}`;
    const pred = S.neuroai?.icaPred?.results?.[linkState.icaComp];
    chips.push({ k: 'icaComp', col: '#f0656f', lbl: 'ICA', val: pred ? `${ic} · ${pred.label}` : ic, go: 'pre' });
  }
  if (linkState.aiWin != null && S.neuroai?.ubmResult) {
    const r = S.neuroai.ubmResult;
    const t = r.times?.[linkState.aiWin];
    const an = r.anomaly?.[linkState.aiWin];
    chips.push({ k: 'aiWin', col: '#a78bfa', lbl: 'UBM Win', val: `#${linkState.aiWin + 1} (${t != null ? t.toFixed(1) + 's' : ''}${an != null ? ' · ' + an.toFixed(4) : ''})`, go: 'ai' });
  }
  if (linkState.hmmState != null) {
    chips.push({ k: 'hmmState', col: '#f0b653', lbl: 'State', val: `HMM #${linkState.hmmState + 1}`, go: 'hmm' });
  }

  linkBar.classList.toggle('has-links', chips.length > 0);
  linkChips.innerHTML = chips.map(c =>
    `<button type="button" class="fx-lchip" data-go="${c.go}" title="Jump to ${c.go} view"><i style="background:${c.col}"></i><em>${esc(c.lbl)}</em><span>${esc(c.val)}</span></button>`
  ).join('');
  linkChips.querySelectorAll('.fx-lchip').forEach(btn => {
    btn.addEventListener('click', () => {
      const target = rail?.querySelector(`button[data-view="${btn.dataset.go}"]`);
      if (target) target.click();
    });
  });
}

['time', 'channel', 'roi', 'edge', 'icaComp', 'aiWin', 'hmmState'].forEach(k => {
  bus.on(k, (v) => { linkState[k] = v ?? null; renderLinkBar(); });
});

linkClear?.addEventListener('click', () => {
  Object.keys(linkState).forEach(k => { linkState[k] = null; bus.set(k, null, 'clear'); });
  renderLinkBar();
});

// 7. Quick Command Palette (Ctrl/Cmd+K)
const overlay = document.getElementById('ff-cmd-overlay');
const input = document.getElementById('ff-cmd-input');
const list = document.getElementById('ff-cmd-list');
if (overlay && input && list && rail) {
  const getItems = () => {
    const stepBtns = [...rail.querySelectorAll('button[data-view]')];
    const steps = stepBtns.map((b, idx) => {
      const viewId = b.dataset.view;
      const sec = document.getElementById(`view-${viewId}`);
      const title = sec?.dataset.title || b.querySelector('span')?.textContent || viewId;
      return { num: String(idx + 1).padStart(2, '0'), label: title, sub: `Step ${idx + 1}`, run: () => b.click() };
    });
    const actions = [
      { num: '⚙', label: 'Toggle Controls & Inspector Panel', sub: 'Layout', run: () => pinBtn?.click() },
      { num: '◧', label: 'Toggle Compact / Expanded Sidebar', sub: 'Layout', run: () => railToggle?.click() },
      { num: '◐', label: 'Switch Light / Dark Theme', sub: 'Theme', run: () => document.getElementById('theme-toggle')?.click() },
      { num: 'ℹ', label: 'Workspace Info & Shortcuts', sub: 'Guide', run: () => infoBtn?.click() },
      { num: '⇩', label: 'Save Session (.json)', sub: 'Session', run: () => document.getElementById('btn-save-session')?.click() },
    ];
    return [...steps, ...actions];
  };

  let selIdx = 0;
  let filtered = [];

  const renderList = () => {
    const q = input.value.trim().toLowerCase();
    filtered = getItems().filter(it => !q || it.label.toLowerCase().includes(q) || it.sub.toLowerCase().includes(q));
    selIdx = Math.min(selIdx, Math.max(0, filtered.length - 1));
    list.innerHTML = filtered.map((it, i) => `
      <button type="button" class="ff-cmd-item${i === selIdx ? ' sel' : ''}" data-i="${i}">
        <span class="ff-cmd-num">${it.num}</span>
        <span>${it.label}</span>
        <span class="ff-cmd-sub">${it.sub}</span>
      </button>`).join('');
    list.querySelectorAll('.ff-cmd-item').forEach(btn => {
      btn.addEventListener('click', () => {
        const item = filtered[+btn.dataset.i];
        closeCmd();
        item?.run();
      });
    });
  };

  const openCmd = () => {
    overlay.classList.add('show');
    input.value = '';
    selIdx = 0;
    renderList();
    setTimeout(() => input.focus(), 10);
  };
  const closeCmd = () => overlay.classList.remove('show');

  cmdTrigger?.addEventListener('click', openCmd);
  overlay.addEventListener('click', (e) => { if (e.target === overlay) closeCmd(); });
  input.addEventListener('input', () => { selIdx = 0; renderList(); });
  input.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown') { e.preventDefault(); selIdx = (selIdx + 1) % Math.max(1, filtered.length); renderList(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); selIdx = (selIdx - 1 + filtered.length) % Math.max(1, filtered.length); renderList(); }
    else if (e.key === 'Enter' && filtered[selIdx]) { e.preventDefault(); const it = filtered[selIdx]; closeCmd(); it.run(); }
    else if (e.key === 'Escape') { e.preventDefault(); closeCmd(); }
  });

  window.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      if (overlay.classList.contains('show')) closeCmd(); else openCmd();
    }
  });
}
