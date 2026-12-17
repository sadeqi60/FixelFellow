// FixelFellow Final Results — Centered Multi-Layer 3D Coregistered Synthesis Studio.
// Museum-grade Three.js anatomical head + MEG/EEG sensor helmet + BEM skull + dual-hemisphere
// parcellated cortex + 3D connectome + deep subcortical nuclei.
// EVERY individual sensor coil, cortical ROI parcel, connectome hub, deep nucleus, and fiducial
// is directly hoverable, highlightable, and clickable — morphing rapidly into comprehensive
// live telemetry & real portaled FixelFellow plots, with instant animated return to the centered 3D head.

import * as THREE from 'three';
import { OrbitControls } from '../vendor/OrbitControls.js';
import { $, S, eng, esc, onLog } from './core.js';
import { figures, bus } from './fig.js';
import { meshFrom, atlasColors, sourceColors, points, glyphs, label3d, connectome } from './brain3d.js';

// ================================================================ Layer Definitions
const LAYERS = [
  {
    id: 'sensors',
    num: '01',
    name: 'Sensor Array & Signal Space',
    short: 'Sensors',
    color: '#5284FF',
    step: 'data',
    stepLabel: 'Steps 1–3 · 9–10',
    camPos: [0, 310, 260],
    camTarget: [0, 0, 18],
    desc: 'Individual MEG magnetometers/gradiometers & EEG electrodes, raw recordings, Welch PSD, FastICA, evoked butterfly & scalp topographies, TFR, decoding, and sleep.',
    tabs: [
      { id: 'all', label: 'All Sensor Views', figs: ['f-raw', 'f-psd', 'f-sensors', 'f-ai-ica', 'f-butterfly', 'f-topo', 'f-gfp', 'f-an-tf', 'f-an-dec', 'f-sl-hyp'] },
      { id: 'raw', label: 'Raw & Preprocess', figs: ['f-raw', 'f-psd', 'f-sensors', 'f-ica', 'f-ai-ica', 'f-psd2'] },
      { id: 'evoked', label: 'Evoked & Topo', figs: ['f-butterfly', 'f-topo', 'f-toposeries', 'f-gfp'] },
      { id: 'ana', label: 'TFR & Decoding', figs: ['f-an-tf', 'f-an-itc', 'f-an-dec', 'f-an-cl'] },
      { id: 'sleep', label: 'Sleep', figs: ['f-sl-hyp', 'f-sl-spec', 'f-sl-band', 'f-sl-sp', 'f-sl-sw'] },
    ],
    readyCheck: () => !!S.info,
    metrics: () => {
      if (!S.info) return [['Status', 'Awaiting recording'], ['Pipeline', 'Load Step 1']];
      const m = [['Channels', `${S.info.n_channels} ch`], ['Sampling', `${S.info.sfreq.toFixed(0)} Hz`], ['Duration', `${S.info.duration.toFixed(1)} s`]];
      if (S.evSummary?.length) m.push(['Conditions', `${S.evSummary.length}`]);
      return m;
    },
  },
  {
    id: 'coreg',
    num: '02',
    name: 'Head, Scalp & Coregistration',
    short: 'Head & Coreg',
    color: '#F5B922',
    step: 'coreg',
    stepLabel: 'Step 5 · Coreg',
    camPos: [-350, 240, 120],
    camTarget: [0, 0, 8],
    desc: 'MRI scalp surface, inner-skull BEM shell, digitized Polhemus head shape, LPA/NAS/RPA fiducials, and ICP fit quality.',
    tabs: [{ id: 'all', label: 'Coregistration & Fit', figs: ['f-coreg3d'], tables: ['coreg-table'] }],
    readyCheck: () => !!(S.trans && S.surf?.head),
    metrics: () => {
      if (!S.coreg) return [['Status', 'Awaiting ICP'], ['Pipeline', 'Run Step 5']];
      return [
        ['Method', S.coreg.method || 'ICP'],
        ['Median Err', S.coreg.median_mm != null ? `${S.coreg.median_mm.toFixed(2)} mm` : '–'],
        ['RMS Inliers', S.coreg.rms_mm != null ? `${S.coreg.rms_mm.toFixed(2)} mm` : '–'],
        ['Dig Points', `${S.coreg.n_points ?? S.info?.n_dig ?? '–'}`],
      ];
    },
  },
  {
    id: 'cortex',
    num: '03',
    name: 'Cortical Surface & Source ROIs',
    short: 'Cortex & ROIs',
    color: '#FA4616',
    step: 'source',
    stepLabel: 'Step 6 · Source',
    camPos: [-310, 115, 115],
    camTarget: [0, -6, 12],
    desc: 'Clickable left & right cortical parcels (ROIs), BEM forward + MNE/dSPM/sLORETA/eLORETA/LCMV inverse estimates, region time courses, and source spectra.',
    tabs: [
      { id: 'all', label: 'Source & Spectra', figs: ['f-src3d', 'f-srctc', 'f-ggseg-src', 'f-bandmap', 'f-rpsd'], tables: ['roi-table'] },
      { id: 'activity', label: 'Inverse Activity', figs: ['f-src3d', 'f-srctc', 'f-ggseg-src'], tables: ['roi-table'] },
      { id: 'spectra', label: 'Spectral Power', figs: ['f-bandmap', 'f-rpsd'], tables: ['sp-table'] },
    ],
    readyCheck: () => !!(S.stc || S.surf?.lh),
    metrics: () => {
      if (!S.stc) return [['Cortex', S.surf?.lh ? 'Reconstructed' : 'Awaiting MRI'], ['Inverse', 'Run Step 6']];
      return [
        ['Method', S.stc.req?.method || 'dSPM'],
        ['SNR', `${S.stc.req?.snr ?? 3}`],
        ['Sources', `${S.stc.n_src ?? '–'}`],
        ['Timepoints', `${S.stc.nt ?? '–'}`],
      ];
    },
  },
  {
    id: 'network',
    num: '04',
    name: 'Functional Connectome & Hubs',
    short: 'Connectome',
    color: '#2DD48C',
    step: 'conn',
    stepLabel: 'Step 7 · Network',
    camPos: [-265, -210, 235],
    camTarget: [0, -8, 12],
    desc: 'Clickable connectome hub nodes, spectral/envelope coupling (wPLI, Coherence, PLV, orthogonalized AEC, PDC, Granger), chord diagram, and graph metrics.',
    tabs: [
      { id: 'all', label: 'Full Connectome', figs: ['f-matrix', 'f-chord', 'f-cn3d', 'f-ggseg-conn', 'f-dyn', 'f-strength'], tables: ['cn-graph'] },
      { id: 'topology', label: 'Matrix & 3D', figs: ['f-matrix', 'f-chord', 'f-cn3d'] },
      { id: 'graph', label: 'Graph & Dynamics', figs: ['f-ggseg-conn', 'f-dyn', 'f-strength'], tables: ['cn-graph'] },
    ],
    readyCheck: () => !!S.conn,
    metrics: () => {
      if (!S.conn) return [['Status', 'Awaiting Network'], ['Pipeline', 'Run Step 7']];
      const g = S.conn.graph || {};
      return [
        ['Metric', S.conn.req?.method || 'wPLI'],
        ['Band', `${S.conn.req?.fmin ?? ''}–${S.conn.req?.fmax ?? ''} Hz`],
        ['Parcels', `${S.conn.n}`],
        ['Modularity Q', g.modularity != null ? g.modularity.toFixed(3) : '–'],
      ];
    },
  },
  {
    id: 'anatomy',
    num: '05',
    name: 'MRI, Deep Nuclei & Atlases',
    short: 'MRI & Deep',
    color: '#06B6D4',
    step: 'mri',
    stepLabel: 'Step 4 · MRI',
    camPos: [0, 300, 55],
    camTarget: [0, -10, -4],
    desc: 'Clickable subcortical & cerebellar structures (thalamus, hippocampus, basal ganglia, brainstem, cerebellum), 256³ 1mm T1 MRI slices, brainchop MeshNet, and atlases.',
    tabs: [
      { id: 'all', label: 'MRI & Subcortical', figs: ['f-slices', 'f-deep', 'f-anat3d', 'f-ggseg-atlas', 'f-fs3d'], tables: ['atlas-table'] },
      { id: 'slices', label: 'Slices & Atlas', figs: ['f-slices', 'f-ggseg-atlas'], tables: ['atlas-table'] },
      { id: 'deep', label: 'Deep & FreeSurfer', figs: ['f-deep', 'f-anat3d', 'f-fs3d'], tables: ['fs-table'] },
    ],
    readyCheck: () => !!(S.mri || S.anatReady || S.surf?.deep?.length),
    metrics: () => {
      if (!S.anatReady && !S.mri) return [['Status', 'Awaiting T1 MRI'], ['Pipeline', 'Run Step 4']];
      return [['MeshNet', S.segModel || 'Loaded'], ['Deep Meshes', `${S.surf?.deep?.length ?? 0}`], ['Atlases', `${S.atlases?.length ?? 0}`]];
    },
  },
  {
    id: 'multimodal',
    num: '06',
    name: 'Brain States (HMM), fMRI & Fusion',
    short: 'States & fMRI',
    color: '#A855F7',
    step: 'mm',
    stepLabel: 'Steps 8 · 11 · 12',
    camPos: [250, -210, 195],
    camTarget: [0, -8, 10],
    desc: 'Hidden Markov Model brain states, BOLD fMRI GLM & resting connectivity, fMRI-weighted MEG priors, and Mantel network geometry.',
    tabs: [
      { id: 'all', label: 'States, fMRI & AI', figs: ['f-hmm-tc', 'f-hmm-pow', 'f-hmm-coh', 'f-fm-slices', 'f-fm-tc', 'f-mm-wt', 'f-mm-sc', 'f-ai-emb', 'f-ai-sim', 'f-ai-anom'] },
      { id: 'hmm', label: 'HMM States', figs: ['f-hmm-tc', 'f-hmm-pow', 'f-hmm-coh', 'f-hmm-trans', 'f-hmm-stats'] },
      { id: 'fmri', label: 'fMRI BOLD', figs: ['f-fm-slices', 'f-fm-tc', 'f-fm-conn', 'f-fm-design'] },
      { id: 'fusion', label: 'MEG + fMRI Fusion', figs: ['f-mm-prior', 'f-mm-plain', 'f-mm-wt', 'f-mm-sc', 'f-mm-null'] },
      { id: 'ubm', label: 'Universal Brain AI', figs: ['f-ai-emb', 'f-ai-sim', 'f-ai-anom', 'f-ai-ica'] },
    ],
    readyCheck: () => !!(S.hmm || S.fmri?.info || S.mm?.prior || S.mm?.net),
    metrics: () => {
      const m = [];
      if (S.hmm) m.push(['HMM States', `${S.hmm.k ?? S.hmm.n_states ?? 'ready'}`]);
      if (S.fmri?.info) m.push(['fMRI TR', `${S.fmri.info.tr} s`]);
      if (S.mm?.net) m.push(['Mantel r', `${S.mm.net.pearson.toFixed(3)}`]);
      if (!m.length) return [['Status', 'Awaiting HMM / fMRI'], ['Pipeline', 'Steps 8 · 11 · 12']];
      return m;
    },
  },
];

// Reference anatomical cortical ROIs (Desikan-Killiany lobes & canonical centroids in mm)
// Used for per-ROI picking when no subject atlas is loaded yet.
const REF_ROIS = [
  { name: 'Superior Frontal (SFG)', lobe: 'Frontal', c: [250, 70, 22], pos: [26, 48, 42] },
  { name: 'Precentral (M1 Motor)', lobe: 'Frontal', c: [255, 118, 64], pos: [42, 8, 52] },
  { name: 'Inferior Frontal (Broca / IFG)', lobe: 'Frontal', c: [245, 158, 11], pos: [50, 32, 14] },
  { name: 'Postcentral (S1 Somatosensory)', lobe: 'Parietal', c: [82, 132, 255], pos: [44, -18, 52] },
  { name: 'Superior Parietal (SPL)', lobe: 'Parietal', c: [56, 102, 235], pos: [28, -52, 54] },
  { name: 'Precuneus (DMN Hub)', lobe: 'Parietal', c: [99, 102, 241], pos: [12, -56, 36] },
  { name: 'Superior Temporal (A1 Auditory)', lobe: 'Temporal', c: [45, 212, 140], pos: [58, -16, 8] },
  { name: 'Middle Temporal (MTG)', lobe: 'Temporal', c: [20, 184, 166], pos: [56, -30, -10] },
  { name: 'Lateral Occipital (V1 Visual)', lobe: 'Occipital', c: [168, 85, 247], pos: [26, -78, 8] },
  { name: 'Anterior Cingulate (ACC)', lobe: 'Limbic', c: [236, 72, 153], pos: [10, 32, 24] },
];

// ================================================================ State
let UI = { showView: () => {} };
let renderer, scene, camera, controls, raycaster;
let stageEl, canvasWrapEl;
let rootGroup, pedestalGroup, highlightBeacon;
let layerGroups = {};
let layerVisible = { sensors: true, coreg: true, cortex: true, network: true, anatomy: true, multimodal: true };
let explodeAmt = 0;
let splitMode = 'stacked'; // 'stacked' | 'horizontal' | 'vertical' | 'triad'
let lensMode = 'luminous'; // 'luminous' | 'contours' | 'glass' | 'thermal'
let splitGuideLine = null;
let splitPillEls = [];
let autoSpin = true;
let paintMode = 'auto';
let hoveredInfo = null; // { layerId, kind, label, sub, color, point, meta }
let activeLayer = null;
let activeEntity = null; // Specific clicked ROI / sensor / hub / deep nucleus / fiducial!
let activeSubTab = 'all';
let builtSignature = '';
let isRealSubject = false;

// Per-scene pickable metadata registries
let sensorList = [];       // [{ name, kind, r, n, bad }]
let sensorInstMesh = null;
let fiducialList = [];     // [{ name, r, errMm }]
let fidInstMesh = null;
let cortexMeshes = [];     // [lhMesh, rhMesh] with userData.parcels, userData.roiMeta, userData.baseColors
let hubList = [];          // [{ idx, name, pos, color, strength }]
let hubInstMesh = null;
let deepMeshes = [];       // [mesh] with userData.deepMeta

// Camera flight & centered hero target
let camAnim = null;
let heroCenter = new THREE.Vector3(0, -6, 12);
let heroPos = new THREE.Vector3(-355, 235, 138);

const portaled = [];

// ================================================================ Museum-Grade Procedural 3D Geometries
// Realistic contoured human head shell (cranium + brow + nose bridge + jaw + subtle ear contours)
function buildAnatomicalHeadGeometry() {
  const geo = new THREE.SphereGeometry(96, 56, 42);
  const pos = geo.attributes.position;
  const v = new THREE.Vector3();
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    // Normalize direction
    const r0 = v.length() || 1;
    const nx = v.x / r0, ny = v.y / r0, nz = v.z / r0; // Y = anterior (+nose), Z = superior (+top)

    // Cranium proportions: narrower L-R, elongated A-P, taller S-I
    let x = nx * 79;
    let y = ny * 98;
    let z = nz * 102;

    // Taper lower face / jawline smoothly
    if (nz < -0.05) {
      const k = Math.min(1, (-nz - 0.05) / 0.85);
      x *= 1 - k * 0.28;
      if (ny < 0) y *= 1 - k * 0.22; // occipital base curves inward into neck
      if (ny > 0.15) {
        // Chin & jaw projection forward-downward
        const chin = Math.exp(-Math.pow((nx) / 0.36, 2)) * Math.exp(-Math.pow((nz + 0.62) / 0.28, 2));
        y += chin * 12;
        z -= chin * 10;
      }
    }

    // Subtle brow ridge & nasal bridge (anterior +Y)
    if (ny > 0.45) {
      const nose = Math.exp(-Math.pow(nx / 0.13, 2)) * Math.exp(-Math.pow((nz + 0.06) / 0.19, 2));
      y += nose * 16;
      const brow = Math.exp(-Math.pow(nx / 0.48, 2)) * Math.exp(-Math.pow((nz - 0.18) / 0.11, 2));
      y += brow * 4.5;
      // Eye sockets subtle recess
      const eyeL = Math.exp(-Math.pow((nx + 0.26) / 0.13, 2)) * Math.exp(-Math.pow((nz - 0.04) / 0.10, 2));
      const eyeR = Math.exp(-Math.pow((nx - 0.26) / 0.13, 2)) * Math.exp(-Math.pow((nz - 0.04) / 0.10, 2));
      y -= (eyeL + eyeR) * 5.5;
    }

    // Subtle ear contour at LPA / RPA
    const ear = Math.exp(-Math.pow((Math.abs(nx) - 0.96) / 0.12, 2)) * Math.exp(-Math.pow((ny + 0.05) / 0.14, 2)) * Math.exp(-Math.pow((nz + 0.10) / 0.18, 2));
    x += Math.sign(nx) * ear * 7.5;

    pos.setXYZ(i, x, y - 4, z + 6);
  }
  geo.computeVertexNormals();
  return geo;
}

// High-resolution gyrally folded cortical hemisphere with per-vertex ROI parcellation!
function buildParcellatedRefHemisphere(side) {
  const geo = new THREE.SphereGeometry(62, 56, 42);
  const pos = geo.attributes.position;
  const v = new THREE.Vector3();
  const parcels = new Uint16Array(pos.count);
  const colors = new Float32Array(pos.count * 3);
  const hemiLabel = side < 0 ? 'L' : 'R';

  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    let x = v.x * 0.56;
    let y = v.y * 1.24;
    let z = v.z * 0.84;

    if (side === -1 && x > 2) x *= 0.20;
    if (side === 1 && x < -2) x *= 0.20;

    // Temporal lobe protrusion & Sylvian fissure indentation
    const temp = Math.exp(-Math.pow((y + 6) / 36, 2) - Math.pow((z + 20) / 26, 2));
    x += side * temp * 13.5;
    z -= temp * 6.5;

    // Multi-octave cortical gyri & sulci folding
    const fold =
      2.4 * Math.sin(x * 0.23 + y * 0.17) * Math.cos(z * 0.21 - y * 0.13) +
      1.4 * Math.sin(z * 0.31 + y * 0.25 + side * 1.1) +
      0.85 * Math.cos(x * 0.35 - z * 0.29);

    const len = Math.hypot(x, y, z) || 1;
    x += (x / len) * fold + side * 25;
    y += (y / len) * fold - 8;
    z += (z / len) * fold + 14;
    pos.setXYZ(i, x, y, z);

    // Assign nearest anatomical ROI parcel by 3D Voronoi proximity
    let bestR = 0, bd = Infinity;
    for (let r = 0; r < REF_ROIS.length; r++) {
      const rp = REF_ROIS[r].pos;
      const dx = x - side * rp[0], dy = y - rp[1], dz = z - rp[2];
      const d = dx * dx + dy * dy + dz * dz;
      if (d < bd) { bd = d; bestR = r; }
    }
    parcels[i] = bestR;
    const sulc = 0.72 + 0.26 * (fold / 4.2);
    const col = REF_ROIS[bestR].c;
    // Blend tasteful cortical ivory with subtle parcel tint
    const tint = 0.44;
    colors[i * 3] = ((1 - tint) * 0.78 + tint * (col[0] / 255)) * sulc;
    colors[i * 3 + 1] = ((1 - tint) * 0.80 + tint * (col[1] / 255)) * sulc;
    colors[i * 3 + 2] = ((1 - tint) * 0.86 + tint * (col[2] / 255)) * sulc;
  }

  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  const mat = new THREE.MeshPhysicalMaterial({
    vertexColors: true,
    roughness: 0.46,
    metalness: 0.04,
    clearcoat: 0.22,
    clearcoatRoughness: 0.48,
    transparent: true,
    opacity: 0.90,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.userData.hemi = side < 0 ? 0 : 1;
  mesh.userData.hemiLabel = hemiLabel;
  mesh.userData.parcels = parcels;
  mesh.userData.baseColors = new Float32Array(colors);
  mesh.userData.roiMeta = REF_ROIS.map((r, idx) => ({
    idx,
    name: `${hemiLabel} ${r.name}`,
    lobe: r.lobe,
    color: `rgb(${r.c.join(',')})`,
    pos: [side * r.pos[0], r.pos[1], r.pos[2]],
  }));
  return mesh;
}

// ================================================================ Scene Builders
function resetRegistries() {
  sensorList = []; sensorInstMesh = null;
  fiducialList = []; fidInstMesh = null;
  cortexMeshes = [];
  hubList = []; hubInstMesh = null;
  deepMeshes = [];
}

function buildReferenceScene() {
  isRealSubject = false;
  clearLayers();
  resetRegistries();

  // 1. MEG Whole-Head Sensor Helmet (102 clickable magnetometer/gradiometer locations)
  const gSens = makeLayerGroup('sensors');
  const sPts = [], sNrm = [], sCol = [];
  let chCode = 111;
  for (let ring = 0; ring < 5; ring++) {
    const phi = 0.24 + ring * 0.265;
    const cnt = 10 + ring * 5;
    for (let k = 0; k < cnt; k++) {
      const th = (k / cnt) * Math.PI * 2;
      const sx = Math.sin(phi) * Math.cos(th) * 106;
      const sy = Math.sin(phi) * Math.sin(th) * 122 - 4;
      const sz = Math.cos(phi) * 112 + 16;
      if (sz < -16 && sy > 34) continue; // open face window
      const n = new THREE.Vector3(sx, sy + 4, sz - 16).normalize();
      const isMag = k % 2 === 0;
      const name = `MEG ${String(chCode).padStart(4, '0')}`;
      chCode += 20;
      sensorList.push({ name, kind: isMag ? 'mag' : 'grad', r: [sx, sy, sz], n: [n.x, n.y, n.z], bad: false });
      sPts.push([sx, sy, sz]);
      sNrm.push([n.x, n.y, n.z]);
      sCol.push(isMag ? [0.22, 0.50, 0.99] : [0.72, 0.78, 0.90]);
    }
  }
  sensorInstMesh = glyphs(sPts, sNrm, sCol, 5.2, 1.9);
  sensorInstMesh.userData.baseColors = sCol;
  sensorInstMesh.userData.partKind = 'sensor';
  tagLayer(sensorInstMesh, 'sensors');
  gSens.add(sensorInstMesh);

  // 2. Contoured Anatomical Glass Head + Inner Skull BEM + Fiducials (LPA, NAS, RPA)
  const gCoreg = makeLayerGroup('coreg');
  const headMat = new THREE.MeshPhysicalMaterial({
    color: 0xeed0ba,
    roughness: 0.26,
    metalness: 0.02,
    clearcoat: 0.35,
    transparent: true,
    opacity: 0.20,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const headMesh = new THREE.Mesh(buildAnatomicalHeadGeometry(), headMat);
  headMesh.renderOrder = 10;
  headMesh.userData.partKind = 'head';
  headMesh.userData.partName = 'MRI Scalp Surface';
  tagLayer(headMesh, 'coreg');
  gCoreg.add(headMesh);

  const skullGeo = new THREE.IcosahedronGeometry(78, 2);
  skullGeo.scale(0.84, 1.03, 0.92);
  skullGeo.translate(0, -6, 14);
  const skullMesh = new THREE.Mesh(skullGeo, new THREE.MeshBasicMaterial({ color: 0x5284ff, wireframe: true, transparent: true, opacity: 0.13 }));
  skullMesh.userData.partKind = 'skull';
  skullMesh.userData.partName = 'Inner Skull BEM Shell';
  tagLayer(skullMesh, 'coreg');
  gCoreg.add(skullMesh);

  fiducialList = [
    { name: 'LPA (Left Preauricular)', short: 'LPA', r: [-81, -4, -6], errMm: null },
    { name: 'NAS (Nasion)', short: 'NAS', r: [0, 99, 1], errMm: null },
    { name: 'RPA (Right Preauricular)', short: 'RPA', r: [81, -4, -6], errMm: null },
  ];
  fidInstMesh = points(fiducialList.map(f => Object.assign([...f.r], { color: [0.98, 0.27, 0.09] })), 0xffffff, 4.6);
  fidInstMesh.userData.partKind = 'fiducial';
  tagLayer(fidInstMesh, 'coreg');
  gCoreg.add(fidInstMesh);
  fiducialList.forEach(f => gCoreg.add(label3d(f.short, f.r, { dz: 13, size: 8.5, color: '#FA4616' })));

  // 3. Parcellated Dual-Hemisphere Cortex (20 clickable cortical ROIs!)
  const gCortex = makeLayerGroup('cortex');
  const lh = buildParcellatedRefHemisphere(-1);
  const rh = buildParcellatedRefHemisphere(1);
  lh.userData.partKind = 'cortex';
  rh.userData.partKind = 'cortex';
  tagLayer(lh, 'cortex');
  tagLayer(rh, 'cortex');
  cortexMeshes = [lh, rh];
  gCortex.add(lh, rh);

  // 4. 3D Functional Connectome with Clickable Hub Nodes
  const gNet = makeLayerGroup('network');
  hubList = [
    { idx: 0, name: 'L Superior Frontal', pos: [-30, 48, 38], c: [250, 70, 22] },
    { idx: 1, name: 'R Superior Frontal', pos: [30, 48, 38], c: [250, 70, 22] },
    { idx: 2, name: 'L Precentral (M1)', pos: [-44, 10, 46], c: [255, 118, 64] },
    { idx: 3, name: 'R Precentral (M1)', pos: [44, 10, 46], c: [255, 118, 64] },
    { idx: 4, name: 'L Superior Temporal (A1)', pos: [-54, -14, 10], c: [45, 212, 140] },
    { idx: 5, name: 'R Superior Temporal (A1)', pos: [54, -14, 10], c: [45, 212, 140] },
    { idx: 6, name: 'L Precuneus (DMN)', pos: [-16, -54, 38], c: [82, 132, 255] },
    { idx: 7, name: 'R Precuneus (DMN)', pos: [16, -54, 38], c: [82, 132, 255] },
    { idx: 8, name: 'L Lateral Occipital (V1)', pos: [-26, -74, 8], c: [168, 85, 247] },
    { idx: 9, name: 'R Lateral Occipital (V1)', pos: [26, -74, 8], c: [168, 85, 247] },
    { idx: 10, name: 'L Thalamus', pos: [-13, -12, 8], c: [6, 182, 212] },
    { idx: 11, name: 'R Thalamus', pos: [13, -12, 8], c: [6, 182, 212] },
  ];
  const nH = hubList.length;
  const M = new Float32Array(nH * nH);
  for (let i = 0; i < nH; i++) for (let j = i + 1; j < nH; j++) {
    const homo = Math.floor(i / 2) === Math.floor(j / 2) ? 0.85 : 0.35;
    M[i * nH + j] = M[j * nH + i] = homo * Math.exp(-Math.abs(i - j) * 0.14) + 0.12;
  }
  const connObj = connectome(hubList.map(h => h.pos), M, nH, hubList.map(h => h.c), hubList.map(() => 1), 24, false, -1);
  connObj.traverse(o => { if (o.userData.nodes) { hubInstMesh = o; o.userData.partKind = 'hub'; } });
  tagLayer(connObj, 'network');
  gNet.add(connObj);

  // 5. Individually Clickable Deep Subcortical & Cerebellar Structures
  const gAnat = makeLayerGroup('anatomy');
  const deepSpecs = [
    { name: 'Left Thalamus', pos: [-14, -12, 6], sc: [11, 16, 11], col: '#06B6D4', id: 10 },
    { name: 'Right Thalamus', pos: [14, -12, 6], sc: [11, 16, 11], col: '#06B6D4', id: 49 },
    { name: 'Left Putamen & Caudate', pos: [-24, 4, 8], sc: [8, 15, 9], col: '#38BDF8', id: 12 },
    { name: 'Right Putamen & Caudate', pos: [24, 4, 8], sc: [8, 15, 9], col: '#38BDF8', id: 51 },
    { name: 'Left Hippocampus', pos: [-24, -18, -10], sc: [7, 15, 7], col: '#EC4899', id: 17 },
    { name: 'Right Hippocampus', pos: [24, -18, -10], sc: [7, 15, 7], col: '#EC4899', id: 53 },
    { name: 'Cerebellum', pos: [0, -55, -34], sc: [42, 24, 21], col: '#14B8A6', id: 8 },
    { name: 'Brainstem', pos: [0, -21, -42], sc: [11, 12, 26], col: '#64748B', id: 16 },
  ];
  deepSpecs.forEach(d => {
    const g = new THREE.SphereGeometry(1, 20, 16);
    g.scale(...d.sc);
    const m = new THREE.Mesh(g, new THREE.MeshPhysicalMaterial({
      color: d.col, emissive: d.col, emissiveIntensity: 0.16, roughness: 0.35, clearcoat: 0.3, transparent: true, opacity: 0.92,
    }));
    m.position.set(...d.pos);
    m.userData.partKind = 'deep';
    m.userData.deepMeta = d;
    tagLayer(m, 'anatomy');
    deepMeshes.push(m);
    gAnat.add(m);
  });

  // 6. Multimodal / Brain-State Dynamics Aura Rings
  const gMM = makeLayerGroup('multimodal');
  const ringGeo = new THREE.TorusGeometry(45, 1.35, 12, 72);
  const r1 = new THREE.Mesh(ringGeo, new THREE.MeshBasicMaterial({ color: 0xa855f7, transparent: true, opacity: 0.48 }));
  r1.position.set(0, -8, 12); r1.rotation.x = Math.PI * 0.38;
  r1.userData.partKind = 'multimodal'; r1.userData.partName = 'HMM Brain-State & fMRI Dynamics';
  const r2 = new THREE.Mesh(ringGeo.clone(), new THREE.MeshBasicMaterial({ color: 0xfa4616, transparent: true, opacity: 0.30 }));
  r2.position.set(0, -8, 12); r2.rotation.y = Math.PI * 0.42;
  r2.userData.partKind = 'multimodal'; r2.userData.partName = 'MEG–fMRI Cross-Modal Coupling';
  tagLayer(r1, 'multimodal'); tagLayer(r2, 'multimodal');
  gMM.add(r1, r2);

  centerAndFrameHero(false);
  applyExplode();
  applyLensMode();
  updateStatusBanner();
}

// Real Subject Assembly (uses exact S.surf, sensors_and_dig, S.atlasCache, S.stc, S.conn, S.surf.deep!)
async function buildSubjectScene() {
  const hasRealHead = !!(S.surf?.['head-hd'] || S.surf?.head);
  const hasRealCortex = !!(S.surf?.lh && S.surf?.rh);
  if (!hasRealHead && !hasRealCortex) {
    buildReferenceScene();
    return;
  }

  isRealSubject = true;
  clearLayers();
  resetRegistries();

  const gSens = makeLayerGroup('sensors');
  const gCoreg = makeLayerGroup('coreg');

  if (S.trans && S.info) {
    try {
      const sd = JSON.parse(await eng.call('sensors_and_dig'));
      if (sd.sensors?.length) {
        const seen = new Map();
        for (const s of sd.sensors) {
          const key = s.r.map(x => x.toFixed(1)).join(',');
          if (!seen.has(key) || s.kind === 'mag') seen.set(key, s);
        }
        const ss = [...seen.values()];
        const badSet = new Set(S.info.bads || []);
        sensorList = ss.map((s, idx) => ({
          name: s.name || `${(s.kind || 'MEG').toUpperCase()} ${idx + 1}`,
          kind: s.kind || 'mag',
          r: s.r,
          n: s.n,
          bad: badSet.has(s.name),
        }));
        const sCol = sensorList.map(s => s.bad ? [0.95, 0.32, 0.38] : s.kind === 'mag' ? [0.18, 0.46, 0.99] : [0.68, 0.74, 0.84]);
        sensorInstMesh = glyphs(sensorList.map(s => s.r), sensorList.map(s => s.n), sCol, 5.2, 1.7);
        sensorInstMesh.userData.baseColors = sCol;
        sensorInstMesh.userData.partKind = 'sensor';
        tagLayer(sensorInstMesh, 'sensors');
        gSens.add(sensorInstMesh);
      }
      if (sd.dig?.length) {
        const kc = { 1: [0.98, 0.27, 0.09], 2: [0.15, 0.85, 0.45], 3: [0.95, 0.8, 0.15], 4: [0.31, 0.48, 1] };
        const hsp = sd.dig.filter(d => d.kind !== 1);
        if (hsp.length) {
          const pm = points(hsp.map(d => Object.assign([...d.r], { color: kc[d.kind] || [1, 1, 1] })), 0xffffff, 1.8);
          pm.userData.partKind = 'head'; pm.userData.partName = 'Digitized Head Shape Points';
          tagLayer(pm, 'coreg');
          gCoreg.add(pm);
        }
        const fid = sd.dig.filter(d => d.kind === 1);
        if (fid.length) {
          const names = ['LPA (Left Preauricular)', 'NAS (Nasion)', 'RPA (Right Preauricular)'];
          const shorts = ['LPA', 'NAS', 'RPA'];
          fiducialList = fid.map((d, i) => ({
            name: names[i] || `Fiducial ${i + 1}`,
            short: shorts[i] || `F${i + 1}`,
            r: d.r,
            errMm: S.coreg?.fiducial_error_mm?.[i] ?? null,
          }));
          fidInstMesh = points(fid.map(d => Object.assign([...d.r], { color: kc[1] })), 0xffffff, 4.5);
          fidInstMesh.userData.partKind = 'fiducial';
          tagLayer(fidInstMesh, 'coreg');
          gCoreg.add(fidInstMesh);
          fiducialList.forEach(f => gCoreg.add(label3d(f.short, f.r, { dz: 12, size: 8.5, color: '#FA4616' })));
        }
      }
    } catch (e) { console.warn('results sensors_and_dig:', e); }
  }

  // Real Head & Skull
  const head = S.surf['head-hd'] || S.surf.head;
  if (head) {
    const hm = meshFrom(head.pos, head.nrm, head.idx, { color: 0xf0c9ae, opacity: 0.22, shininess: 28, side: THREE.DoubleSide });
    hm.renderOrder = 10;
    hm.userData.partKind = 'head'; hm.userData.partName = 'MRI Scalp Surface';
    tagLayer(hm, 'coreg');
    gCoreg.add(hm);
  }
  if (S.surf.skull) {
    const sk = meshFrom(S.surf.skull.pos, S.surf.skull.nrm, S.surf.skull.idx, { color: 0x5284ff, opacity: 0.12 });
    sk.userData.partKind = 'skull'; sk.userData.partName = 'Inner Skull BEM Shell';
    tagLayer(sk, 'coreg');
    gCoreg.add(sk);
  }

  // Real Cortex with per-vertex atlas ROI lookup!
  const gCortex = makeLayerGroup('cortex');
  if (hasRealCortex) {
    const useSource = (paintMode === 'auto' || paintMode === 'source') && !!S.stc && S.surf.lh.map;
    const atlasKeys = Object.keys(S.atlasCache || {});
    const atlasKey = S.stc?.req?.atlas != null && S.atlasCache[S.stc.req.atlas] ? S.stc.req.atlas : atlasKeys[0];
    const atlas = atlasKey != null ? S.atlasCache[atlasKey] : null;
    const useAtlas = !useSource && (paintMode === 'auto' || paintMode === 'atlas') && !!atlas;

    ['lh', 'rh'].forEach((h, k) => {
      const sf = S.surf[h];
      const n = sf.conv.length;
      let colBuf;
      if (useSource) {
        colBuf = new Float32Array(n * 3);
        const t = Math.min(S.stc.nt - 1, Math.max(0, S.stc.tPeak ?? Math.floor(S.stc.nt / 2)));
        sourceColors(colBuf, sf.conv, sf.map, S.stc.data, S.stc.nt, t, S.stc.vmax || 1, 0.25, !!S.stc.signed);
      } else if (useAtlas) {
        colBuf = atlasColors(sf.conv, atlas.vp[k], atlas.colors, 0.72, -1);
      } else {
        colBuf = atlasColors(sf.conv, new Uint32Array(n), [[214, 208, 200]], 0);
      }
      const m = meshFrom(sf.pos, sf.nrm, sf.idx, { colors: colBuf, opacity: S.conn ? 0.80 : 0.94, shininess: 24 });
      m.userData.hemi = k;
      m.userData.hemiLabel = k ? 'R' : 'L';
      m.userData.partKind = 'cortex';
      m.userData.baseColors = new Float32Array(colBuf);
      if (atlas) {
        m.userData.atlasKey = atlasKey;
        m.userData.parcels = atlas.vp[k];
        m.userData.roiMeta = atlas.labels.map((nm, idx) => ({
          idx,
          name: nm,
          lobe: atlas.name || 'Atlas ROI',
          color: atlas.colors[idx] ? `rgb(${atlas.colors[idx].join(',')})` : '#FA4616',
          pos: atlas.centroids?.[idx] || [0, 0, 0],
        }));
      }
      tagLayer(m, 'cortex');
      cortexMeshes.push(m);
      gCortex.add(m);
    });
  }

  // Real Connectome with Clickable Hubs
  const gNet = makeLayerGroup('network');
  if (S.conn && S.conn.centroids?.length) {
    const c = S.conn;
    const mat = c.win != null && c.sliding?.mats ? c.sliding.mats[c.win] : c.matrix;
    hubList = c.labels.map((name, idx) => ({
      idx,
      name,
      pos: c.centroids[idx],
      c: c.colors[idx] || [250, 70, 22],
      strength: c.graph?.strength?.[idx] ?? 0,
    }));
    const cnObj = connectome(c.centroids, mat, c.n, c.colors, c.graph.strength, Math.min(60, Math.max(12, Math.floor(c.n * 1.4))), !!c.directed, -1);
    cnObj.traverse(o => { if (o.userData.nodes) { hubInstMesh = o; o.userData.partKind = 'hub'; } });
    tagLayer(cnObj, 'network');
    gNet.add(cnObj);
  }

  // Real 19 Deep Subcortical & Cerebellar Meshes (each individually clickable!)
  const gAnat = makeLayerGroup('anatomy');
  if (S.surf.deep?.length) {
    for (const d of S.surf.deep) {
      const col = new THREE.Color(d.color[0] / 255, d.color[1] / 255, d.color[2] / 255);
      const dm = meshFrom(d.pos, d.nrm, d.idx, { color: col, opacity: 0.92, shininess: 32 });
      dm.geometry.computeBoundingSphere();
      const c = dm.geometry.boundingSphere.center;
      dm.userData.partKind = 'deep';
      dm.userData.deepMeta = {
        name: d.name,
        id: d.label,
        col: `rgb(${d.color.join(',')})`,
        pos: [c.x, c.y, c.z],
        verts: d.pos.length / 3,
      };
      tagLayer(dm, 'anatomy');
      deepMeshes.push(dm);
      gAnat.add(dm);
    }
  }

  // Multimodal Ring
  const gMM = makeLayerGroup('multimodal');
  const ringGeo = new THREE.TorusGeometry(48, 1.4, 10, 64);
  const r1 = new THREE.Mesh(ringGeo, new THREE.MeshBasicMaterial({ color: 0xa855f7, transparent: true, opacity: (S.hmm || S.fmri?.info || S.mm?.net) ? 0.62 : 0.22 }));
  r1.position.set(0, -10, 12); r1.rotation.x = Math.PI * 0.36;
  r1.userData.partKind = 'multimodal'; r1.userData.partName = 'HMM Brain-State & fMRI Dynamics';
  tagLayer(r1, 'multimodal');
  gMM.add(r1);

  centerAndFrameHero(false);
  applyExplode();
  applyLensMode();
  updateStatusBanner();
}

// Compute exact bounding center of the loaded 3D head/brain & frame it dead-center in the viewport!
function centerAndFrameHero(animate = false) {
  const box = new THREE.Box3().setFromObject(rootGroup);
  if (!box.isEmpty()) {
    const c = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const radius = Math.max(size.x, size.y, size.z) * 0.5 || 120;
    const aspect = (canvasWrapEl?.clientWidth || 900) / Math.max(300, canvasWrapEl?.clientHeight || 650);
    const vFov = (camera.fov * Math.PI) / 180;
    const hFov = 2 * Math.atan(Math.tan(vFov / 2) * aspect);
    const limFov = Math.min(vFov, hFov);
    // Slight downward shift on target keeps the full head + helmet centered cleanly above the bottom tabs
    heroCenter.set(c.x, c.y, c.z - radius * 0.14);
    const dist = (radius * 1.38) / Math.tan(limFov / 2);
    heroPos.set(c.x - dist * 0.68, c.y + dist * 0.56, c.z + dist * 0.24);
    if (pedestalGroup) {
      pedestalGroup.position.set(c.x, c.y, box.min.z - 12);
    }
  }
  if (animate) flyCameraTo(heroPos.toArray(), heroCenter.toArray(), 320);
  else {
    camera.position.copy(heroPos);
    controls.target.copy(heroCenter);
    controls.update();
  }
}

function makeLayerGroup(id) {
  const g = new THREE.Group();
  g.userData.layerId = id;
  g.visible = layerVisible[id];
  layerGroups[id] = g;
  rootGroup.add(g);
  return g;
}

function tagLayer(obj, id) {
  obj.traverse(o => {
    o.userData.layerId = id;
    if (o.material) {
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      mats.forEach(m => {
        if (m.userData.baseOpacity == null) m.userData.baseOpacity = m.opacity;
        if (m.emissive && !m.userData.baseEmissive) m.userData.baseEmissive = m.emissive.clone();
      });
    }
  });
}

function clearLayers() {
  Object.values(layerGroups).forEach(g => {
    rootGroup.remove(g);
    g.traverse(o => {
      if (o.geometry) o.geometry.dispose();
      if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach(m => m.dispose());
    });
  });
  layerGroups = {};
}

// ================================================================ Per-Part 3D Highlighting & Picking
function clearPartHighlights() {
  // Restore cortex vertex colors
  cortexMeshes.forEach(m => {
    if (m.userData.baseColors && m.geometry.attributes.color) {
      m.geometry.attributes.color.array.set(m.userData.baseColors);
      m.geometry.attributes.color.needsUpdate = true;
    }
  });
  // Restore sensor instance colors
  if (sensorInstMesh && sensorInstMesh.userData.baseColors) {
    const c = new THREE.Color();
    sensorInstMesh.userData.baseColors.forEach((rgb, i) => { c.setRGB(rgb[0], rgb[1], rgb[2]); sensorInstMesh.setColorAt(i, c); });
    if (sensorInstMesh.instanceColor) sensorInstMesh.instanceColor.needsUpdate = true;
  }
  if (highlightBeacon) highlightBeacon.visible = false;
}

function highlightPickedPart(info) {
  clearPartHighlights();
  if (!info) return;

  // Place luminous 3D pulsing beacon at the exact picked part's center!
  if (highlightBeacon && info.point) {
    highlightBeacon.position.set(info.point[0], info.point[1], info.point[2]);
    highlightBeacon.visible = true;
  }

  // Highlight exact cortical ROI parcel across its entire gyral surface!
  if (info.kind === 'roi' && info.meta?.mesh) {
    const m = info.meta.mesh;
    const targetP = info.meta.parcelIdx;
    const base = m.userData.baseColors;
    const col = m.geometry.attributes.color;
    const parcels = m.userData.parcels;
    if (base && col && parcels) {
      const arr = col.array;
      for (let i = 0; i < parcels.length; i++) {
        if (parcels[i] === targetP) {
          arr[i * 3] = 1.0;
          arr[i * 3 + 1] = 0.34;
          arr[i * 3 + 2] = 0.12;
        } else {
          arr[i * 3] = base[i * 3] * 0.55;
          arr[i * 3 + 1] = base[i * 3 + 1] * 0.55;
          arr[i * 3 + 2] = base[i * 3 + 2] * 0.55;
        }
      }
      col.needsUpdate = true;
    }
  }

  // Highlight exact MEG/EEG sensor coil in glowing UF Orange!
  if (info.kind === 'sensor' && sensorInstMesh && info.meta?.idx != null) {
    const c = new THREE.Color(1.0, 0.30, 0.08);
    sensorInstMesh.setColorAt(info.meta.idx, c);
    if (sensorInstMesh.instanceColor) sensorInstMesh.instanceColor.needsUpdate = true;
  }
}

// Smart Raycaster: prioritizes specific interactive parts (Sensors, Fiducials, Connectome Hubs,
// Deep Nuclei, Cortical ROIs) right through the translucent glass scalp so you can click ANY part effortlessly!
function pickPartAt(nx, ny) {
  raycaster.setFromCamera(new THREE.Vector2(nx, ny), camera);
  const objs = Object.values(layerGroups).filter(g => g.visible);
  const rawHits = raycaster.intersectObjects(objs, true).filter(h => h.object.visible && h.object.userData.layerId);
  if (!rawHits.length) return null;

  // Prefer specific anatomical/sensor hits over the outer translucent scalp shell
  const hit = rawHits.find(h => h.object.userData.partKind !== 'head' && h.object.userData.partKind !== 'skull') || rawHits[0];
  const o = hit.object;
  const kind = o.userData.partKind;

  if (kind === 'sensor' && hit.instanceId != null && sensorList[hit.instanceId]) {
    const s = sensorList[hit.instanceId];
    return {
      layerId: 'sensors',
      kind: 'sensor',
      label: s.name,
      sub: `${s.kind.toUpperCase()} Sensor · (${s.r.map(x => x.toFixed(1)).join(', ')} mm)${s.bad ? ' · BAD' : ''}`,
      color: s.bad ? '#F25767' : '#5284FF',
      point: s.r,
      meta: { idx: hit.instanceId, sensor: s },
    };
  }

  if (kind === 'fiducial' && hit.instanceId != null && fiducialList[hit.instanceId]) {
    const f = fiducialList[hit.instanceId];
    return {
      layerId: 'coreg',
      kind: 'fiducial',
      label: f.name,
      sub: `Anatomical Fiducial · (${f.r.map(x => x.toFixed(1)).join(', ')} mm)${f.errMm != null ? ` · Err ${f.errMm.toFixed(1)} mm` : ''}`,
      color: '#FA4616',
      point: f.r,
      meta: { idx: hit.instanceId, fid: f },
    };
  }

  if (kind === 'hub' && hit.instanceId != null && hubList[hit.instanceId]) {
    const h = hubList[hit.instanceId];
    return {
      layerId: 'network',
      kind: 'hub',
      label: h.name,
      sub: `Connectome Hub #${h.idx + 1} · (${h.pos.map(x => x.toFixed(1)).join(', ')} mm)`,
      color: '#2DD48C',
      point: h.pos,
      meta: { idx: hit.instanceId, hub: h },
    };
  }

  if (kind === 'deep' && o.userData.deepMeta) {
    const d = o.userData.deepMeta;
    return {
      layerId: 'anatomy',
      kind: 'deep',
      label: d.name,
      sub: `Subcortical / Deep Structure · Label #${d.id}`,
      color: d.col || '#06B6D4',
      point: d.pos,
      meta: { deep: d, mesh: o },
    };
  }

  if (kind === 'cortex') {
    const f = hit.face;
    const vIdx = f ? f.a : 0;
    const parcels = o.userData.parcels;
    const pIdx = parcels ? parcels[vIdx] : -1;
    const roi = pIdx >= 0 && o.userData.roiMeta?.[pIdx] ? o.userData.roiMeta[pIdx] : null;
    const pt = [hit.point.x, hit.point.y, hit.point.z];
    return {
      layerId: 'cortex',
      kind: 'roi',
      label: roi ? roi.name : `${o.userData.hemiLabel || ''} Cortical Surface`,
      sub: roi ? `${roi.lobe} ROI · (${pt.map(x => x.toFixed(1)).join(', ')} mm)` : `Cortical vertex #${vIdx}`,
      color: roi?.color || '#FA4616',
      point: pt,
      meta: { mesh: o, hemi: o.userData.hemi, vertex: vIdx, parcelIdx: pIdx, roi, atlasKey: o.userData.atlasKey },
    };
  }

  const l = LAYERS.find(x => x.id === o.userData.layerId) || LAYERS[0];
  return {
    layerId: l.id,
    kind: kind || 'layer',
    label: o.userData.partName || l.name,
    sub: l.stepLabel,
    color: l.color,
    point: [hit.point.x, hit.point.y, hit.point.z],
    meta: {},
  };
}

// ================================================================ brainMAT Split Layers, Alignment Guide & Shader Lenses
function getSplitOffsets() {
  const e = explodeAmt;
  if (splitMode === 'horizontal') {
    return {
      anatomy:  [-195 * e, 0, 0],
      network:  [-195 * e, 0, 0],
      cortex:   [0, 0, 0],
      sensors:  [195 * e, 0, 0],
      coreg:    [195 * e, 0, 0],
      hemiSep:  0,
    };
  }
  if (splitMode === 'vertical') {
    return {
      anatomy:  [0, 0, -165 * e],
      network:  [0, 0, -165 * e],
      cortex:   [0, 0, 0],
      sensors:  [0, 0, 165 * e],
      coreg:    [0, 0, 165 * e],
      hemiSep:  0,
    };
  }
  if (splitMode === 'triad') {
    return {
      anatomy:  [-168 * e, 0, -68 * e],
      network:  [-168 * e, 0, -68 * e],
      cortex:   [0, 0, 108 * e],
      sensors:  [168 * e, 0, -68 * e],
      coreg:    [168 * e, 0, -68 * e],
      hemiSep:  0,
    };
  }
  // Stacked concentric peel
  return {
    anatomy:  [0, 0, -46 * e],
    network:  [0, -40 * e, 18 * e],
    cortex:   [0, 0, 0],
    sensors:  [0, 0, 72 * e],
    coreg:    [0, 58 * e, 0],
    hemiSep:  38 * e,
  };
}

function applyExplode() {
  const off = getSplitOffsets();
  if (layerGroups.sensors) layerGroups.sensors.position.set(...off.sensors);
  if (layerGroups.coreg) layerGroups.coreg.position.set(...off.coreg);
  if (layerGroups.cortex) {
    layerGroups.cortex.position.set(...off.cortex);
    layerGroups.cortex.children.forEach(m => {
      const side = m.userData.hemi === 0 ? -1 : m.userData.hemi === 1 ? 1 : 0;
      m.position.set(side * off.hemiSep, 0, 0);
    });
  }
  if (layerGroups.network) layerGroups.network.position.set(...off.network);
  if (layerGroups.anatomy) layerGroups.anatomy.position.set(...off.anatomy);
  if (layerGroups.multimodal) {
    layerGroups.multimodal.scale.setScalar(1 + explodeAmt * 0.18);
    layerGroups.multimodal.visible = layerVisible.multimodal && (splitMode === 'stacked' || explodeAmt < 0.2);
  }

  // Update 3D centroid alignment guide line connecting separated modalities (brainMAT style)
  if (splitGuideLine) {
    const showGuide = splitMode !== 'stacked' && explodeAmt > 0.12 && !activeLayer;
    splitGuideLine.visible = showGuide;
    if (showGuide) {
      const c = heroCenter;
      const pA = [c.x + off.anatomy[0], c.y + off.anatomy[1], c.z + off.anatomy[2]];
      const pB = [c.x + off.cortex[0],  c.y + off.cortex[1],  c.z + off.cortex[2]];
      const pC = [c.x + off.sensors[0], c.y + off.sensors[1], c.z + off.sensors[2]];
      const arr = splitGuideLine.geometry.attributes.position.array;
      arr.set([...pA, ...pB, ...pC]);
      splitGuideLine.geometry.attributes.position.needsUpdate = true;
    }
  }
}

function applyLensMode() {
  cortexMeshes.forEach(m => {
    const mat = m.material;
    if (!mat) return;
    mat.wireframe = false;
    if (lensMode === 'glass') {
      mat.transparent = true;
      mat.opacity = 0.24;
      mat.userData.baseOpacity = 0.24;
      mat.roughness = 0.18;
      mat.metalness = 0.15;
      if (mat.emissive) mat.emissive.setHex(0x18263b);
      mat.emissiveIntensity = 0.25;
    } else if (lensMode === 'contours') {
      mat.transparent = true;
      mat.opacity = 0.92;
      mat.userData.baseOpacity = 0.92;
      mat.wireframe = true;
      mat.roughness = 0.4;
      if (mat.emissive) mat.emissive.setHex(0x20150d);
      mat.emissiveIntensity = 0.2;
    } else if (lensMode === 'thermal') {
      mat.transparent = true;
      mat.opacity = 0.98;
      mat.userData.baseOpacity = 0.98;
      mat.roughness = 0.25;
      mat.metalness = 0.05;
      if (mat.emissive) mat.emissive.setHex(0x3a1406);
      mat.emissiveIntensity = 0.42;
    } else {
      // Luminous PBR default
      mat.transparent = true;
      mat.opacity = 0.92;
      mat.userData.baseOpacity = 0.92;
      mat.roughness = 0.42;
      mat.metalness = 0.06;
      if (mat.emissive) mat.emissive.setHex(0x000000);
      mat.emissiveIntensity = 0;
    }
    mat.needsUpdate = true;
  });
}

function updateSplitPills() {
  const wrap = $('fr-split-pills');
  if (!wrap || !camera || !renderer) return;
  const show = splitMode !== 'stacked' && explodeAmt > 0.15 && !activeLayer;
  wrap.style.display = show ? 'block' : 'none';
  if (!show) return;

  const off = getSplitOffsets();
  const rect = renderer.domElement.getBoundingClientRect();
  const zDrop = splitMode === 'triad' ? 76 : 84;
  const specs = [
    { layer: 'network', color: '#2DD48C', label: 'Connectome & Deep', pt: [heroCenter.x + off.anatomy[0], heroCenter.y + off.anatomy[1], heroCenter.z + off.anatomy[2] - zDrop] },
    { layer: 'cortex',  color: '#FA4616', label: 'Cortical Source',   pt: [heroCenter.x + off.cortex[0],  heroCenter.y + off.cortex[1],  heroCenter.z + off.cortex[2]  - zDrop] },
    { layer: 'sensors', color: '#4F7BFF', label: 'MEG / EEG Sensors', pt: [heroCenter.x + off.sensors[0], heroCenter.y + off.sensors[1], heroCenter.z + off.sensors[2] - zDrop] },
  ];

  if (splitPillEls.length !== specs.length) {
    wrap.innerHTML = specs.map((s, idx) =>
      `<button type="button" class="fr-sp-pill" data-sp-idx="${idx}" style="--pc:${s.color}"><i></i><span>${s.label}</span></button>`
    ).join('');
    splitPillEls = [...wrap.querySelectorAll('.fr-sp-pill')];
    splitPillEls.forEach((btn, idx) => {
      btn.addEventListener('click', (e) => enterLayer(specs[idx].layer, e, null));
      btn.addEventListener('mouseenter', () => applyLayerSpotlight(specs[idx].layer));
      btn.addEventListener('mouseleave', () => applyLayerSpotlight(null));
    });
  }

  const v = new THREE.Vector3();
  specs.forEach((s, idx) => {
    v.set(...s.pt).project(camera);
    const x = (v.x * 0.5 + 0.5) * rect.width;
    const y = (-v.y * 0.5 + 0.5) * rect.height;
    const el = splitPillEls[idx];
    el.style.left = `${Math.max(82, Math.min(rect.width - 82, x))}px`;
    el.style.top = `${Math.max(52, Math.min(rect.height - 148, y))}px`;
  });
}

function applyLayerSpotlight(targetLayerId) {
  Object.entries(layerGroups).forEach(([id, grp]) => {
    const isHit = targetLayerId === id;
    const dimOthers = !!targetLayerId && !isHit;
    grp.traverse(o => {
      if (!o.material) return;
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      mats.forEach(m => {
        const baseOp = m.userData.baseOpacity ?? 1;
        m.transparent = true;
        m.opacity = isHit ? Math.min(1, baseOp + 0.16) : dimOthers ? Math.max(0.05, baseOp * 0.24) : baseOp;
      });
    });
  });
  document.querySelectorAll('.fr-orb-btn').forEach(b => b.classList.toggle('hovering', b.dataset.layer === targetLayerId));
}

function flyCameraTo(posArr, tgtArr, durationMs = 260) {
  camAnim = {
    t0: performance.now(),
    dur: durationMs,
    p0: camera.position.clone(),
    p1: new THREE.Vector3(...posArr),
    g0: controls.target.clone(),
    g1: new THREE.Vector3(...tgtArr),
  };
}

// ================================================================ Specific Clicked Part Deep-Dive Card
function renderEntitySpotlight(entity, layer) {
  const host = $('fr-entity-card');
  if (!host) return;
  if (!entity || entity.kind === 'layer') {
    host.classList.remove('show');
    host.innerHTML = '';
    return;
  }

  const rows = [];
  let extraHtml = '';

  // 1. Specific MEG/EEG Sensor Info (pulls real data from S.info, S.psd, S.evData!)
  if (entity.kind === 'sensor' && entity.meta?.sensor) {
    const s = entity.meta.sensor;
    rows.push(['Sensor', s.name], ['Type', s.kind.toUpperCase()], ['Coords (mm)', s.r.map(x => x.toFixed(1)).join(', ')], ['Normal', s.n.map(x => x.toFixed(2)).join(', ')]);

    if (S.info) {
      bus.set('channel', s.name, 'results');
      const chInfo = S.info.channels?.find(c => c.name === s.name);
      rows.push(['Status', chInfo?.bad ? 'Marked BAD' : 'Good']);
    }
    if (S.psd) {
      const idx = S.psd.names.indexOf(s.name);
      if (idx >= 0) {
        const ys = S.psd.ys[idx];
        let pk = -Infinity, pf = 0;
        ys.forEach((v, k) => { if (S.psd.freqs[k] >= 2 && S.psd.freqs[k] <= 45 && v > pk) { pk = v; pf = S.psd.freqs[k]; } });
        rows.push(['Peak PSD', `${pk.toFixed(1)} dB @ ${pf.toFixed(1)} Hz`]);
      }
    }
    // Quick sensor neighbor picker
    const neighbors = sensorList.slice(Math.max(0, entity.meta.idx - 3), entity.meta.idx + 4);
    extraHtml = `<div class="fr-ent-chips"><span>Nearby sensors:</span>${neighbors.map(nb => `<button type="button" class="btn tiny ghost" data-pick-sensor="${esc(nb.name)}">${esc(nb.name)}</button>`).join('')}</div>`;
  }

  // 2. Specific Cortical ROI Parcel Info (pulls real S.stc, S.conn, S.atlasCache!)
  if (entity.kind === 'roi') {
    const m = entity.meta || {};
    rows.push(['Cortical ROI', entity.label], ['Region Group', m.roi?.lobe || 'Cortex'], ['Coordinates', entity.point.map(x => x.toFixed(1)).join(', ') + ' mm']);
    if (m.atlasKey != null && m.parcelIdx >= 0) {
      bus.set('roi', { atlas: m.atlasKey, p: m.parcelIdx }, 'results');
    }
    if (S.stc && S.surf?.[m.hemi ? 'rh' : 'lh']?.map) {
      const h = m.hemi ? 'rh' : 'lh';
      const src = S.surf[h].map[m.vertex] ?? 0;
      const tPeak = S.stc.tPeak ?? Math.floor(S.stc.nt / 2);
      const val = S.stc.data[src * S.stc.nt + tPeak];
      rows.push([`Source (${S.stc.req?.method || 'STC'})`, `${val.toFixed(3)} @ ${(S.stc.time(tPeak) * 1000).toFixed(0)} ms`]);
    }
    if (S.conn && m.parcelIdx >= 0 && m.parcelIdx < S.conn.n) {
      const i = m.parcelIdx;
      const g = S.conn.graph || {};
      rows.push(['Node Strength', g.strength?.[i] != null ? g.strength[i].toFixed(3) : '–']);
      rows.push(['Clustering', g.clustering?.[i] != null ? g.clustering[i].toFixed(3) : '–']);
      // Top 4 connected regions for this exact ROI
      const edges = [];
      for (let j = 0; j < S.conn.n; j++) if (j !== i) edges.push([S.conn.matrix[i * S.conn.n + j], S.conn.labels[j]]);
      edges.sort((a, b) => b[0] - a[0]);
      extraHtml = `<div class="fr-ent-chips"><span>Strongest links:</span>${edges.slice(0, 4).map(([v, nm]) => `<span class="chip">${esc(nm)} (${v.toFixed(2)})</span>`).join('')}</div>`;
    } else if (m.mesh?.userData?.roiMeta) {
      // Quick ROI switcher chips
      const peers = m.mesh.userData.roiMeta.slice(0, 6);
      extraHtml = `<div class="fr-ent-chips"><span>Jump to ROI:</span>${peers.map(r => `<button type="button" class="btn tiny ghost" data-pick-roi="${r.idx}" data-pick-hemi="${m.hemi ?? 0}">${esc(r.name)}</button>`).join('')}</div>`;
    }
  }

  // 3. Specific Connectome Hub Node Info
  if (entity.kind === 'hub' && entity.meta?.hub) {
    const h = entity.meta.hub;
    rows.push(['Connectome Hub', h.name], ['Hub Index', `#${h.idx + 1}`], ['Centroid (mm)', h.pos.map(x => x.toFixed(1)).join(', ')]);
    if (S.conn && h.idx < S.conn.n) {
      const i = h.idx, g = S.conn.graph || {};
      bus.set('roi', { atlas: S.conn.req?.atlas, p: i }, 'results');
      rows.push(['Strength', g.strength?.[i]?.toFixed(3) ?? '–'], ['Betweenness', g.betweenness?.[i]?.toFixed(3) ?? '–']);
      const edges = [];
      for (let j = 0; j < S.conn.n; j++) if (j !== i) edges.push([S.conn.matrix[i * S.conn.n + j], S.conn.labels[j]]);
      edges.sort((a, b) => b[0] - a[0]);
      extraHtml = `<div class="fr-ent-chips"><span>Top coupled partners:</span>${edges.slice(0, 5).map(([v, nm]) => `<span class="chip">${esc(nm)} · ${v.toFixed(2)}</span>`).join('')}</div>`;
    }
  }

  // 4. Specific Deep Subcortical / Cerebellar Structure
  if (entity.kind === 'deep' && entity.meta?.deep) {
    const d = entity.meta.deep;
    rows.push(['Structure', d.name], ['Atlas Label ID', `#${d.id}`], ['Centroid (mm)', d.pos.map(x => x.toFixed(1)).join(', ')]);
    if (d.verts) rows.push(['Mesh Vertices', `${d.verts.toLocaleString()}`]);
    extraHtml = `<div class="fr-ent-chips"><span>Deep structures:</span>${deepMeshes.slice(0, 6).map((dm, idx) => `<button type="button" class="btn tiny ghost" data-pick-deep="${idx}">${esc(dm.userData.deepMeta.name)}</button>`).join('')}</div>`;
  }

  // 5. Specific Fiducial / Head / Skull
  if (entity.kind === 'fiducial' && entity.meta?.fid) {
    const f = entity.meta.fid;
    rows.push(['Landmark', f.name], ['MRI Frame (mm)', f.r.map(x => x.toFixed(1)).join(', ')], ['Fiducial Error', f.errMm != null ? `${f.errMm.toFixed(2)} mm` : 'Awaiting coreg']);
  } else if (entity.kind === 'head' || entity.kind === 'skull') {
    rows.push(['Surface', entity.label], ['Point (mm)', entity.point.map(x => x.toFixed(1)).join(', ')], ['Median ICP Error', S.coreg?.median_mm != null ? `${S.coreg.median_mm.toFixed(2)} mm` : 'Awaiting Step 5']);
  }

  host.innerHTML = `
    <div class="fr-ent-top">
      <span class="fr-ent-dot" style="background:${entity.color}"></span>
      <div class="fr-ent-title">
        <b>${esc(entity.label)}</b>
        <small>${esc(entity.sub)}</small>
      </div>
      <span class="fr-ent-tag mono">${esc(entity.kind.toUpperCase())}</span>
    </div>
    <div class="fr-ent-grid">${rows.map(([k, v]) => `<div class="fr-ent-kv"><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join('')}</div>
    ${extraHtml}
  `;
  host.classList.add('show');

  // Wire quick-switcher chips inside the entity card!
  host.querySelectorAll('[data-pick-sensor]').forEach(b => {
    b.onclick = () => {
      const idx = sensorList.findIndex(x => x.name === b.dataset.pickSensor);
      if (idx >= 0) {
        const s = sensorList[idx];
        enterLayer('sensors', null, { layerId: 'sensors', kind: 'sensor', label: s.name, sub: `${s.kind.toUpperCase()} Sensor · (${s.r.map(x => x.toFixed(1)).join(', ')} mm)`, color: '#5284FF', point: s.r, meta: { idx, sensor: s } });
      }
    };
  });
  host.querySelectorAll('[data-pick-roi]').forEach(b => {
    b.onclick = () => {
      const hemi = +b.dataset.pickHemi, pIdx = +b.dataset.pickRoi;
      const mesh = cortexMeshes[hemi];
      const roi = mesh?.userData?.roiMeta?.[pIdx];
      if (mesh && roi) {
        enterLayer('cortex', null, { layerId: 'cortex', kind: 'roi', label: roi.name, sub: `${roi.lobe} ROI`, color: roi.color, point: roi.pos, meta: { mesh, hemi, vertex: 0, parcelIdx: pIdx, roi, atlasKey: mesh.userData.atlasKey } });
      }
    };
  });
  host.querySelectorAll('[data-pick-deep]').forEach(b => {
    b.onclick = () => {
      const dm = deepMeshes[+b.dataset.pickDeep];
      if (dm) {
        const d = dm.userData.deepMeta;
        enterLayer('anatomy', null, { layerId: 'anatomy', kind: 'deep', label: d.name, sub: `Subcortical Structure · #${d.id}`, color: d.col, point: d.pos, meta: { deep: d, mesh: dm } });
      }
    };
  });
}

// ================================================================ Live Figure Portaling
function restorePortals() {
  while (portaled.length) {
    const item = portaled.pop();
    if (item.placeholder.parentNode) {
      item.el.style.gridArea = item.origGridArea;
      item.el.classList.remove('fr-portaled');
      item.placeholder.parentNode.insertBefore(item.el, item.placeholder);
      item.placeholder.remove();
    }
  }
}

function portalFiguresInto(layer, subTabId) {
  restorePortals();
  const grid = $('fr-detail-grid');
  if (!grid) return;
  grid.innerHTML = '';

  const tab = layer.tabs.find(t => t.id === subTabId) || layer.tabs[0];
  const figIds = tab.figs || [];
  const tableIds = tab.tables || [];

  const readyIds = [], pendingIds = [];
  figIds.forEach(id => {
    const figObj = [...figures.values()].find(f => f.host?.id === id);
    if (figObj && figObj.ready()) readyIds.push(id);
    else pendingIds.push(id);
  });

  readyIds.forEach(id => {
    const el = $(id);
    if (!el || !el.parentNode) return;
    const ph = document.createComment(`fr-home:${id}`);
    const origGridArea = el.style.gridArea;
    el.parentNode.insertBefore(ph, el);
    el.style.gridArea = 'auto';
    el.classList.add('fr-portaled');
    grid.appendChild(el);
    portaled.push({ el, placeholder: ph, origGridArea });
  });

  tableIds.forEach(tid => {
    const srcTable = $(tid);
    if (srcTable && srcTable.querySelector('table')) {
      const card = document.createElement('div');
      card.className = 'glass-card tablecard fr-portaled fr-table-snap';
      const title = srcTable.closest('.glass-card')?.querySelector('h3')?.textContent || 'Summary table';
      card.innerHTML = `<div class="card-head"><h3>${esc(title)}</h3><span class="note">live</span></div><div class="scroll">${srcTable.innerHTML}</div>`;
      grid.appendChild(card);
    }
  });

  if (!readyIds.length) {
    const empty = document.createElement('div');
    empty.className = 'glass-card fr-empty-layer';
    empty.innerHTML = `
      <div class="fr-empty-badge" style="--lc:${layer.color}">${layer.num} · ${esc(layer.short)}</div>
      <h3>Awaiting computed subject data for ${esc(activeEntity?.label || layer.name)}</h3>
      <p>${esc(layer.desc)}</p>
      <p class="note">Load your real recording / MRI and run <b>${esc(layer.stepLabel)}</b> — every interactive plot, spectrum, and source curve for this exact part will appear live right here.</p>
      <div class="row">
        <button class="btn primary" id="fr-jump-step">Open ${esc(layer.stepLabel)} →</button>
        <button class="btn ghost" id="fr-empty-back">← Back to 3D Head &amp; Brain</button>
      </div>`;
    grid.appendChild(empty);
    empty.querySelector('#fr-jump-step').onclick = () => { exitLayer(true); UI.showView(layer.step); };
    empty.querySelector('#fr-empty-back').onclick = () => exitLayer();
  } else if (pendingIds.length) {
    const names = pendingIds.map(id => [...figures.values()].find(x => x.host?.id === id)?.spec?.title || id.replace(/^f-/, ''));
    const note = document.createElement('div');
    note.className = 'fr-pending-strip';
    note.innerHTML = `<span>More views unlock when computed: <b>${esc(names.join(' · '))}</b></span><button class="btn tiny ghost" id="fr-run-more">Go to ${esc(layer.stepLabel)} →</button>`;
    grid.appendChild(note);
    note.querySelector('#fr-run-more').onclick = () => { exitLayer(true); UI.showView(layer.step); };
  }

  requestAnimationFrame(() => {
    window.dispatchEvent(new Event('resize'));
    readyIds.forEach(id => [...figures.values()].find(x => x.host?.id === id)?.redraw());
  });
}

// ================================================================ Fast Morph Enter & Exit
export function enterLayer(layerId, originEvent = null, entity = null) {
  const layer = LAYERS.find(l => l.id === layerId);
  if (!layer) return;

  activeLayer = layer;
  activeEntity = entity;
  activeSubTab = layer.tabs[0].id;
  autoSpin = false;

  const detail = $('fr-detail');
  if (originEvent && stageEl) {
    const sr = stageEl.getBoundingClientRect();
    const ox = Math.max(10, Math.min(90, ((originEvent.clientX - sr.left) / sr.width) * 100));
    const oy = Math.max(10, Math.min(90, ((originEvent.clientY - sr.top) / sr.height) * 100));
    detail.style.transformOrigin = `${ox}% ${oy}%`;
  } else {
    detail.style.transformOrigin = '50% 45%';
  }

  // Spotlight layer + specific clicked ROI/sensor/hub/nucleus + fly camera straight to that point!
  applyLayerSpotlight(layerId);
  highlightPickedPart(entity);

  if (entity?.point) {
    const pt = new THREE.Vector3(...entity.point);
    const dir = pt.clone().sub(heroCenter);
    if (dir.length() < 12) dir.set(-1, 0.8, 0.5);
    dir.normalize();
    const camGoal = pt.clone().addScaledVector(dir, 225);
    flyCameraTo(camGoal.toArray(), pt.toArray(), 250);
  } else {
    flyCameraTo(layer.camPos, layer.camTarget, 260);
  }

  $('fr-detail-kicker').textContent = entity ? `${entity.kind.toUpperCase()} · Layer ${layer.num} (${layer.stepLabel})` : `Layer ${layer.num} · ${layer.stepLabel}`;
  $('fr-detail-kicker').style.color = entity?.color || layer.color;
  $('fr-detail-title').textContent = entity ? entity.label : layer.name;
  $('fr-detail-metrics').innerHTML = layer.metrics()
    .map(([k, v]) => `<div class="fr-kpi"><span>${esc(k)}</span><b>${esc(v)}</b></div>`)
    .join('');

  renderEntitySpotlight(entity, layer);

  const subbar = $('fr-detail-tabs');
  subbar.innerHTML = layer.tabs.length > 1
    ? layer.tabs.map(t => `<button class="btn small${t.id === activeSubTab ? ' primary' : ' ghost'}" data-sub="${t.id}">${esc(t.label)}</button>`).join('')
    : '';
  subbar.querySelectorAll('button').forEach(b => {
    b.onclick = () => {
      activeSubTab = b.dataset.sub;
      subbar.querySelectorAll('button').forEach(x => {
        x.classList.toggle('primary', x.dataset.sub === activeSubTab);
        x.classList.toggle('ghost', x.dataset.sub !== activeSubTab);
      });
      portalFiguresInto(layer, activeSubTab);
    };
  });

  portalFiguresInto(layer, activeSubTab);
  stageEl.classList.add('is-drilled');
  detail.classList.add('open');
  requestAnimationFrame(() => resize3D());
}

export function exitLayer(instant = false) {
  if (!activeLayer) return;
  activeLayer = null;
  activeEntity = null;
  const detail = $('fr-detail');

  const finish = () => {
    restorePortals();
    detail.classList.remove('open');
    stageEl.classList.remove('is-drilled');
    clearPartHighlights();
    applyLayerSpotlight(null);
    flyCameraTo(heroPos.toArray(), heroCenter.toArray(), instant ? 1 : 280);
    autoSpin = true;
    requestAnimationFrame(() => resize3D());
  };

  if (instant) return finish();
  detail.classList.add('closing');
  setTimeout(() => { detail.classList.remove('closing'); finish(); }, 180);
}

// ================================================================ Status & Refresh
function updateStatusBanner() {
  const badge = $('fr-subject-badge');
  if (badge) {
    if (isRealSubject) {
      badge.className = 'fr-subject-badge live';
      badge.innerHTML = `<span class="dot"></span> Live Subject · ${esc(S.dataset || S.fileName || 'MRI/MEG')} · Click any ROI or sensor`;
    } else {
      badge.className = 'fr-subject-badge ref';
      badge.innerHTML = `<span class="dot"></span> Interactive 3D Head–Brain–Sensor Model · Click any ROI, sensor, hub or nucleus`;
    }
  }
  document.querySelectorAll('.fr-orb-btn').forEach(btn => {
    const l = LAYERS.find(x => x.id === btn.dataset.layer);
    if (!l) return;
    const ok = l.readyCheck();
    btn.classList.toggle('ready', ok);
    const st = btn.querySelector('.fr-orb-st');
    if (st) st.textContent = ok ? 'LIVE' : 'READY';
  });
}

function currentSignature() {
  return [
    !!S.info, !!S.surf?.head, !!S.surf?.lh, S.surf?.deep?.length || 0,
    !!S.trans, !!S.stc, S.stc?.req?.method, !!S.conn, S.conn?.req?.method,
    !!S.hmm, !!S.fmri?.info, !!S.mm?.net, paintMode,
  ].join('|');
}

let framedOnce = false;
export async function refreshResults() {
  resize3D();
  const sig = currentSignature();
  if (sig !== builtSignature) {
    builtSignature = sig;
    await buildSubjectScene();
    framedOnce = true;
  } else {
    updateStatusBanner();
    if (!framedOnce && !activeLayer) { centerAndFrameHero(false); framedOnce = true; }
  }
}

function resize3D() {
  if (!renderer || !canvasWrapEl) return;
  const w = canvasWrapEl.clientWidth || 640;
  const h = canvasWrapEl.clientHeight || 480;
  renderer.setSize(w, h, false);
  renderer.domElement.style.width = '100%';
  renderer.domElement.style.height = '100%';
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}

// ================================================================ Init
export function initResults(ui) {
  UI = ui || UI;
  stageEl = $('fr-stage');
  canvasWrapEl = $('fr-canvas-wrap');
  if (!stageEl || !canvasWrapEl) return;

  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  canvasWrapEl.appendChild(renderer.domElement);

  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(31, 1.4, 1, 4000);
  camera.up.set(0, 0, 1);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minDistance = 160;
  controls.maxDistance = 2200;

  // Studio 3-point + hemisphere rim lighting
  scene.add(new THREE.HemisphereLight(0xf6f9ff, 0x1a2342, 0.92));
  const key = new THREE.DirectionalLight(0xfff7ee, 1.55);
  key.position.set(-220, 260, 320);
  camera.add(key);
  const rim = new THREE.DirectionalLight(0xfa4616, 0.52);
  rim.position.set(220, -190, -120);
  camera.add(rim);
  const fill = new THREE.DirectionalLight(0x5284ff, 0.48);
  fill.position.set(180, 140, 120);
  camera.add(fill);
  scene.add(camera);

  // Subtle holographic polar pedestal grid underneath the centered head
  pedestalGroup = new THREE.Group();
  const grid = new THREE.PolarGridHelper(128, 12, 5, 64, 0x3b62d9, 0x1b2d66);
  grid.rotation.x = Math.PI / 2;
  grid.material.transparent = true;
  grid.material.opacity = 0.28;
  pedestalGroup.add(grid);
  scene.add(pedestalGroup);

  // Glowing 3D selection beacon (snaps onto any hovered/clicked sensor, ROI, hub, or nucleus)
  highlightBeacon = new THREE.Group();
  const bCore = new THREE.Mesh(new THREE.SphereGeometry(4.2, 16, 16), new THREE.MeshBasicMaterial({ color: 0xfa4616 }));
  const bRing = new THREE.Mesh(new THREE.RingGeometry(6.5, 8.8, 32), new THREE.MeshBasicMaterial({ color: 0xff9a6c, side: THREE.DoubleSide, transparent: true, opacity: 0.85 }));
  highlightBeacon.add(bCore, bRing);
  highlightBeacon.visible = false;
  scene.add(highlightBeacon);

  rootGroup = new THREE.Group();
  scene.add(rootGroup);

  // Subtle 3D centroid alignment guide line for brainMAT Split Modes
  const gGeo = new THREE.BufferGeometry();
  gGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(9), 3));
  splitGuideLine = new THREE.Line(gGeo, new THREE.LineBasicMaterial({ color: 0x8ea3bd, transparent: true, opacity: 0.42 }));
  splitGuideLine.visible = false;
  scene.add(splitGuideLine);

  raycaster = new THREE.Raycaster();

  // Slim translucent bottom layer tabs
  const dock = $('fr-orb-dock');
  dock.innerHTML = LAYERS.map(l => `
    <button type="button" class="fr-orb-btn" data-layer="${l.id}" style="--lc:${l.color}">
      <span class="fr-orb-dot"></span>
      <span class="fr-orb-txt"><b>${esc(l.short)}</b><small>${esc(l.stepLabel)}</small></span>
      <span class="fr-orb-st">READY</span>
    </button>
  `).join('');

  dock.querySelectorAll('.fr-orb-btn').forEach(btn => {
    btn.addEventListener('mouseenter', () => { if (!activeLayer) applyLayerSpotlight(btn.dataset.layer); });
    btn.addEventListener('mouseleave', () => { if (!activeLayer) applyLayerSpotlight(null); });
    btn.addEventListener('click', (e) => enterLayer(btn.dataset.layer, e, null));
  });

  // Per-part interactive raycast hover & click on the centered 3D head-brain-sensor model!
  const dom = renderer.domElement;
  const tip = $('fr-3d-tip');
  let downPos = null;

  dom.addEventListener('pointerdown', (e) => {
    downPos = [e.clientX, e.clientY];
    autoSpin = false;
  });

  dom.addEventListener('pointermove', (e) => {
    if (activeLayer) { tip.classList.remove('show'); return; }
    const rect = dom.getBoundingClientRect();
    const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    const ny = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    const hit = pickPartAt(nx, ny);

    const prevKey = hoveredInfo ? `${hoveredInfo.layerId}:${hoveredInfo.kind}:${hoveredInfo.label}` : '';
    const nextKey = hit ? `${hit.layerId}:${hit.kind}:${hit.label}` : '';
    hoveredInfo = hit;

    if (prevKey !== nextKey) {
      applyLayerSpotlight(hit?.layerId || null);
      highlightPickedPart(hit);
    }

    if (hit) {
      dom.style.cursor = 'pointer';
      tip.innerHTML = `
        <div class="fr-tip-h"><span style="background:${hit.color}"></span><b>${esc(hit.label)}</b></div>
        <div class="fr-tip-sub">${esc(hit.sub)}</div>
        <div class="fr-tip-cta">Click to morph into full ${esc(hit.kind)} analysis →</div>`;
      tip.style.left = `${Math.min(rect.width - 265, Math.max(12, e.clientX - rect.left + 16))}px`;
      tip.style.top = `${Math.max(12, e.clientY - rect.top - 16)}px`;
      tip.classList.add('show');
    } else {
      dom.style.cursor = 'grab';
      tip.classList.remove('show');
    }
  });

  dom.addEventListener('pointerleave', () => {
    tip.classList.remove('show');
    if (!activeLayer) { hoveredInfo = null; clearPartHighlights(); applyLayerSpotlight(null); }
  });

  dom.addEventListener('pointerup', (e) => {
    if (!downPos) return;
    const moved = Math.hypot(e.clientX - downPos[0], e.clientY - downPos[1]);
    downPos = null;
    if (moved > 6) return;
    if (activeLayer) { exitLayer(); return; }
    if (hoveredInfo) enterLayer(hoveredInfo.layerId, e, hoveredInfo);
  });

  // Back button & Esc shortcut
  $('fr-back-btn')?.addEventListener('click', () => exitLayer());
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && activeLayer && $('view-results')?.classList.contains('active')) {
      e.preventDefault();
      exitLayer();
    }
  });

  // Explode / Peel slider
  $('fr-explode')?.addEventListener('input', (e) => {
    explodeAmt = parseFloat(e.target.value) / 100;
    const lbl = $('fr-explode-val');
    if (lbl) lbl.textContent = `${Math.round(explodeAmt * 100)}%`;
    applyExplode();
  });

  // brainMAT Split Mode buttons (Stacked | Horizontal | Vertical | Triad)
  $('fr-split-mode')?.querySelectorAll('button[data-split]').forEach(btn => {
    btn.addEventListener('click', () => {
      splitMode = btn.dataset.split;
      $('fr-split-mode').querySelectorAll('button').forEach(b => b.classList.toggle('on', b === btn));
      const slider = $('fr-explode');
      const lbl = $('fr-explode-val');
      if (splitMode === 'stacked') {
        explodeAmt = 0;
        if (slider) slider.value = '0';
        if (lbl) lbl.textContent = '0%';
        flyCameraTo(heroPos.toArray(), heroCenter.toArray(), 320);
      } else {
        explodeAmt = 1;
        if (slider) slider.value = '100';
        if (lbl) lbl.textContent = '100%';
        autoSpin = false;
        document.querySelector('[data-fr-cam="spin"]')?.classList.remove('on');
        const tanV = Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5));
        const tanH = tanV * Math.max(0.65, camera.aspect);
        const dist = splitMode === 'horizontal'
          ? Math.max(780, 340 / tanH)
          : splitMode === 'vertical'
            ? Math.max(760, 320 / tanV)
            : Math.max(780, Math.max(310 / tanH, 260 / tanV));
        flyCameraTo([heroCenter.x, heroCenter.y + dist, heroCenter.z + 55], heroCenter.toArray(), 360);
      }
      applyExplode();
    });
  });

  // brainMAT Analytical Surface Lens buttons (Luminous | Contours | Glass | Thermal)
  $('fr-lens-mode')?.querySelectorAll('button[data-lens]').forEach(btn => {
    btn.addEventListener('click', () => {
      lensMode = btn.dataset.lens;
      $('fr-lens-mode').querySelectorAll('button').forEach(b => b.classList.toggle('on', b === btn));
      applyLensMode();
    });
  });

  // Camera presets
  document.querySelectorAll('[data-fr-cam]').forEach(btn => {
    btn.addEventListener('click', () => {
      autoSpin = false;
      const k = btn.dataset.frCam;
      const c = heroCenter;
      const presets = {
        hero: [heroPos.toArray(), c.toArray()],
        left: [[c.x - 420, c.y, c.z + 18], c.toArray()],
        right: [[c.x + 420, c.y, c.z + 18], c.toArray()],
        top: [[c.x, c.y - 10, c.z + 450], c.toArray()],
        front: [[c.x, c.y + 420, c.z + 24], c.toArray()],
      };
      if (k === 'spin') { autoSpin = !autoSpin; btn.classList.toggle('on', autoSpin); return; }
      const p = presets[k];
      if (p) flyCameraTo(p[0], p[1], 300);
    });
  });

  // Right-drawer controls
  document.querySelectorAll('[data-fr-vis]').forEach(cb => {
    cb.addEventListener('change', () => {
      layerVisible[cb.dataset.frVis] = cb.checked;
      if (layerGroups[cb.dataset.frVis]) layerGroups[cb.dataset.frVis].visible = cb.checked;
    });
  });
  $('fr-paint')?.addEventListener('change', (e) => { paintMode = e.target.value; builtSignature = ''; refreshResults(); });
  $('fr-sync')?.addEventListener('click', () => { builtSignature = ''; refreshResults(); });

  // Restore portaled figures cleanly when leaving Results
  document.querySelectorAll('nav#steps button').forEach(b => {
    b.addEventListener('click', () => { if (b.dataset.view !== 'results' && activeLayer) exitLayer(true); });
  });

  onLog(() => { if ($('view-results')?.classList.contains('active')) refreshResults(); });
  new ResizeObserver(() => resize3D()).observe(canvasWrapEl);

  buildReferenceScene();

  const loop = () => {
    requestAnimationFrame(loop);
    if (!$('view-results')?.classList.contains('active')) return;

    if (camAnim) {
      const u = Math.min(1, (performance.now() - camAnim.t0) / camAnim.dur);
      const ease = 1 - Math.pow(1 - u, 3);
      camera.position.lerpVectors(camAnim.p0, camAnim.p1, ease);
      controls.target.lerpVectors(camAnim.g0, camAnim.g1, ease);
      if (u >= 1) camAnim = null;
    } else if (autoSpin && !activeLayer) {
      const ang = 0.003;
      const dx = camera.position.x - controls.target.x;
      const dy = camera.position.y - controls.target.y;
      camera.position.x = controls.target.x + dx * Math.cos(ang) - dy * Math.sin(ang);
      camera.position.y = controls.target.y + dx * Math.sin(ang) + dy * Math.cos(ang);
    }

    if (layerGroups.multimodal) layerGroups.multimodal.rotation.z += 0.0035;
    if (highlightBeacon?.visible) {
      highlightBeacon.lookAt(camera.position);
      const s = 1 + 0.16 * Math.sin(performance.now() * 0.008);
      highlightBeacon.children[1].scale.setScalar(s);
    }

    controls.update();
    renderer.render(scene, camera);
    updateSplitPills();
  };
  loop();
}
