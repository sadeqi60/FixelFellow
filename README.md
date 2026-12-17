# FixelFellow

**MEG, EEG, MRI & Multimodal Neuroimaging — 100% In-Browser (Rust · WebAssembly · WebGPU · ONNX)**

FixelFellow is a rigorous, client-side neuroimaging workbench built on the Rust/WebAssembly/WebGPU computational engine of [FixelMEG](https://github.com/sadeqi60/FixelMEG), upgraded with a University of Florida Gator Blue & Orange editorial interface, zero-redundancy sub-tabbed views, real-time cross-figure synchronization, bundled WebGPU Foundation AI models (**MEGnet**, **ICLabel**, **Meta FAIR Universal Brain Model XTiny**), and an interactive 3D multimodal **Split & Lens Synthesis Studio**.

**Privacy by architecture:** Every computation—FIFF/BIDS/NIfTI/MGZ/DICOM parsing, FIR filtering, FastICA, brainchop MeshNet MRI segmentation, BEM forward modeling, MNE/dSPM/sLORETA/eLORETA/LCMV source imaging, connectivity, HMM states, fMRI GLM, WebGPU neural inference, and Typst PDF report compilation—runs locally inside your browser tab. No brain data ever leaves your device.

---

## Highlights

- **15-Step End-to-End Pipeline**: Data & BIDS → Preprocess & FastICA → Epochs & Evoked → MRI & brainchop Segmentation → Coregistration → Source Imaging → Functional Connectivity → Brain States (HMM) → Sleep → Time–Frequency / Decoding / Cluster & Group Analyses → fMRI → Multimodal Fusion → **Foundation AI** → Typst PDF Report → **Final Results 3D Studio**.
- **Bundled WebGPU Foundation AI (Step 2 & Step 13)**:
  - **MEGnet** (`web/models/megnet.onnx`, Treacher et al., *NeuroImage* 2021): 4-class MEG ICA CNN for Eye Blink, Eye Movement, Heartbeat (ECG), and Brain—without dedicated EOG/ECG leads.
  - **ICLabel** (`web/models/ICLabelNet.onnx`, Pion-Tonachini et al., *NeuroImage* 2019): 7-class EEG/MEG ICA classifier with 4-way symmetry augmentation.
  - **Meta FAIR Universal Brain Model (UBM-XTiny)** (`web/models/ubm-xtiny-meg.onnx` & `ubm-xtiny-eeg.onnx`): 512-D neural latent embeddings powering 2D PCA brain-state trajectories, Representational Similarity Matrices (RSM), `+2 SD` transient anomaly detection, and per-channel outlier triage—plus drag-and-drop support for custom `.onnx` encoders.
- **Interactive Cross-Figure Synchronization**: Every plot shares a live cross-link bus (`Time`, `Sensor`, `ROI`, `Edge`, `ICA Component`, `UBM Window`, `HMM State`) surfaced in a sticky Cross-Link Context Bar.
- **Step 15 · Final Results 3D Synthesis Studio**: Coregistered Three.js head, MEG/EEG sensor helmet, cortical surface, connectome, and deep subcortical nuclei with **Split Modes** (`Stacked` | `Horizontal` | `Vertical` | `Triad`), centroid alignment guides, floating clickable modality pills, **Analytical Lenses** (`Luminous` | `Contours` | `Glass` | `Thermal`), and animated drill-down into live plots.

---

## Run Locally

Serve `web/` with Cross-Origin Isolation headers (`COOP`/`COEP`) for multithreaded WebAssembly + WebGPU:

```bash
python serve.py 8080
# Open http://localhost:8080/
```

On static hosts such as **GitHub Pages**, `web/coi-sw.js` automatically registers a service worker to inject `COOP`/`COEP` headers.

---

## Rebuilding Rust/WASM Engines (Optional)

Prebuilt `web/pkg/` and `web/pkg-report/` WebAssembly binaries are included for instant local runs and fast GitHub Pages deployment. To rebuild from Rust source:

```bash
rustup toolchain install nightly --component rust-src --target wasm32-unknown-unknown
cargo install wasm-pack --locked
./crates/fxwasm/build.sh
./crates/fxreport/build.sh
```

To export a different Meta FAIR Universal Brain checkpoint to ONNX:

```bash
python tools/export_ubm_onnx.py --size xtiny --device meg --fp16
```

---

## GitHub Pages Deployment

The included workflow [`.github/workflows/pages.yml`](.github/workflows/pages.yml) automatically deploys `web/` to GitHub Pages on every push to `main`. In your GitHub repository:

1. Open **Settings → Pages**.
2. Under **Build and deployment → Source**, select **GitHub Actions**.
3. Push to `main` — your live site will publish at `https://<username>.github.io/FixelFellow/`.

---

## Licenses

- FixelFellow / FixelMEG code: BSD-3-Clause
- brainchop MeshNet models: MIT (`neuroneural/brainchop`)
- MEGnet & ICLabel ONNX weights: `mne-tools/mne-icalabel` (BSD-3-Clause)
- Meta FAIR Universal Brain Model (UBM-XTiny): CC BY-NC 4.0 (`facebook/universal-brain-xtiny`)
- ONNX Runtime Web, Three.js, KaTeX, Typst: respective open-source licenses
