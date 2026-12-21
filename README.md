# SideStep

**Turning handheld phone video into walkable `<10 MB` 3D Gaussian scenes in ~29 seconds — and what 110+ experiments taught us about why stepping sideways breaks 3D vision.**

<p align="center">
  <img src="docs/assets/sidestep-demo.gif" alt="SideStep 3D Gaussian scene oscillating ±20 cm sideways — real ARKitScenes living room #47204573 reconstructed in 29s into a 9.6 MB SPZ file" width="720" />
  <br />
  <sub><em>Real 3D Gaussian Splatting output (ARKitScenes blind living room #47204573 · 87.7% depth · 9.6 MB <code>.spz</code> · built in 29 s on RTX 4060 Ti · plays at 60 FPS in browser).</em></sub>
</p>

> **Project Page & 6 Walkable Live Demos:** `https://rasalas.github.io/sidestep/` *(GitHub Pages — includes zero-install browser drag-and-drop `.spz` viewing)*
>
> **Full Technical Report (with epipolar derivations & failure catalog):** [`REPORT.md`](./REPORT.md) · **Compact Experiment Ledger:** [`LEDGER.md`](./LEDGER.md)

---

## Why "SideStep"?

Most 3D reconstruction demos look impressive from the exact camera path used to record them. The moment you take a **side step** off the recording axis, flat "wallpaper" planes, melted chair backs, and sealed narrow gaps immediately give themselves away.

**SideStep** measures 3D reconstruction strictly on **independent second walkthroughs** (*Trajectory A → Trajectory B* against held-out FARO laser ground truth) — while **sidestepping** 5–20 minute COLMAP pipelines and 100–400 MB `.ply` exports to produce browser-ready **`<10 MB` `.spz`** scenes in under 30 seconds on a single consumer GPU (RTX 4060 Ti 16 GB).

---

## Headline Results (Consumer Hardware)

All reconstruction times below are measured on an **NVIDIA RTX 4060 Ti (16 GB)** with warm weights, except the starting mesh anchor on **Apple Mac M4**. Every scene is evaluated on an independent second walkthrough (*Trajectory B*) against FARO laser depth (`±5%` tolerance; missing depth counts as error).

| Stage / Method | Scope (Public ARKitScenes) | Depth `±5%` | Gaps | SSIM | Contour-F1 | Build Time | Size |
|---|---|---:|---:|---:|---:|---:|---:|
| *Anchor: Old 176³ TSDF Mesh* | 5 earlier rooms | 55.60% | 4.48% | 0.562 | 0.593 | ~47 s *(Mac M4)* | 44.8 MB GLB |
| *Anchor: Classical COLMAP + 3DGS* | Reference | — | — | — | — | ~5–20 min *(4060 Ti)* | 100–400 MB PLY |
| *Reference: LingBot-Map V1 (Apache 2.0)* | 3 hard public rooms *(9–16 GB VRAM)* | 24.25% | — | — | 0.310 | 64–98 s *(4060 Ti)* | `<10 MB` SPZ |
| **Stage 1 · Pure MP4 (`filmPi`)** | **10 rooms** *(full traj. 70.65%)* | **73.84%** | 0.52% | 0.594 | 0.501 | **28.4 s** *(4060 Ti)* | **9.61 MB** SPZ |
| **Stage 2 · Recorded Cameras (`sharedScale`)** | **20 rooms** *(5 blind #21–25: **90.97%**)* | **74.62%** | 0.76% | 0.673 | 0.661 | **29.0 s** *(4060 Ti)* | **9.61 MB** SPZ |
| **Stage 2 · Sharpness (`poseAnchor`)** | **10 rooms** *(10/10 sharper · 84.8% scale-adj.)* | 71.91% | 1.24% | 0.648 | **0.696** | **28.9 s** *(4060 Ti)* | **9.60 MB** SPZ |
| **Stage 3 · Phone + iPhone LiDAR (`rangeAtlas`)** | **10 rooms** *(room mean 85.2%)* | **84.31%** | **0.14%** | 0.653 | 0.687 | **2.15 s** *(4060 Ti)* | **4.05 MB** Atlas |
| **Stage 3 · Phone + iPhone LiDAR (`rangeOnly`)** | 3 hard pilot rooms (SPZ) | **84.75%** | 0.16% | **0.719** | 0.675 | **17.0 s** *(4060 Ti)* | **9.59 MB** SPZ |

---

## Two Core Physics Findings

1. **Why pure-MP4 multi-view stereo plateaus (~71–74%):**
   Under pinhole epipolar geometry, a relative depth shift $\varepsilon = \Delta z / z$ moves a pixel in a neighboring view by $\Delta u_{\text{depth}} \approx f \cdot (B / z) \cdot \varepsilon$. At $z = 2\text{ m}$ and $\varepsilon = 5\%$, the median depth signal is only **1.44 px**, while unposed MP4 camera error averages **5.24 px** across 42,216 projections — **3.6× larger than the depth signal** ($\text{SNR} = 0.27$).
2. **Why narrow gaps vanish even when depth "passes" ±5%:**
   On a 640 px frame, a ±5% depth error displaces foreground occlusion edges by **6.93 px** under side-stepping (±2% → 2.67 px; ±1% → 1.31 px; only **±0.5% → 0.65 px** stays subpixel). A 4-pixel-wide gap (e.g., between a shoe and a shelf) mathematically closes when stepping sideways even if every pixel satisfies ±5% depth.

---

## Quickstart (Super Easy)

### 1. View any `.spz` scene — Zero Install (Browser Drag & Drop)
- Open `viewer/index.html` (or the GitHub Pages viewer) and **drag & drop any `.spz` or `.ply` file** straight onto the browser window.
- Runs 100% locally in WebGL at up to **60 FPS** (`WASD` + drag to walk, press **`T`** for an automatic ±22 cm side-step parallax test).

### 2. Install the SideStep CLI & Epipolar Toolkit
```bash
git clone https://github.com/Rasalas/sidestep.git
cd sidestep
uv sync --extra dev          # or: pip install -e ".[dev]"
```

Run the tools immediately:
```bash
# Launch the local drag-and-drop SPZ viewer (auto-opens browser)
sidestep view docs/demos/room-48458481.spz

# Inspect compressed SPZ metadata & 3D bounds (pure NumPy, zero GPU required)
sidestep inspect docs/demos/room-48458481.spz

# Compute epipolar depth shift, pose-to-depth SNR, and minimum resolvable gap width
sidestep physics --focal 530 --baseline 0.11 --depth 2.0 --error 0.05 --pose-err 5.24

# Run the test suite
pytest
```

### 3. Turn your own video into a room — SideStep Studio
On a Linux machine with an NVIDIA GPU, drop a phone video into the browser and walk through it about a minute later:
```bash
studio/server/setup.sh   # once
studio/server/start.sh   # then open http://127.0.0.1:8750/
```
Details in [`studio/server/README.md`](./studio/server/README.md).

> **Note on Reconstruction Hardware:** *Viewing* `.spz` files is 100% browser drag-and-drop. *Reconstructing* new `.spz` scenes from raw `.mp4` videos requires a local GPU (PyTorch + neural depth backbone + 3DGS, ~6–14 GB VRAM on RTX 4060 Ti or Apple Silicon MPS) — see [`REPORT.md`](./REPORT.md) and [`THIRD_PARTY_LICENSES.md`](./THIRD_PARTY_LICENSES.md) for upstream model weights.

---

## Repository Layout

```text
sidestep/
├── README.md                 # Project overview & quickstart
├── REPORT.md                 # Full technical report (epipolar proofs, benchmarks, failure catalog)
├── LEDGER.md                 # Compact table of baselines & 35+ rejected hypotheses
├── LICENSE                   # Apache License 2.0 (Copyright 2026 Torben Buck)
├── THIRD_PARTY_LICENSES.md   # Clear Apache/MIT vs. non-commercial research weight boundaries
├── sidestep/                 # Clean Python package & CLI (SPZ inspector, epipolar physics, viewer launcher)
├── viewer/                   # Standalone zero-CDN WebGL drag-and-drop SPZ viewer (Three.js + Spark)
├── studio/                   # SideStep Studio: video upload UI + local GPU reconstruction server
├── docs/                     # GitHub Pages interactive research showcase + 3 public ARKitScenes .spz demos
└── tests/                    # Automated pytest suite
```

---

## Author & Methodology Note

- **Author:** Torben Buck
- **License:** Apache License 2.0 for all SideStep code, viewer wrappers, diagnostics, and written reports. **No third-party neural weights or private recordings are included** — see [`THIRD_PARTY_LICENSES.md`](./THIRD_PARTY_LICENSES.md) for the exact separation between commercially usable Apache/MIT models and non-commercial research models evaluated in the benchmark.
- **Research Methodology:** Problem formulation, real-world quality bar (`<10 MB`, `<60 s`, off-axis walkability), visual inspection, and strategic steering by **Torben Buck**. Implementation, automated GPU benchmarking, and iterative experiments were conducted with supervised AI research & coding agents (Codex + Antigravity in T3 Code), verified against deterministic test suites (1,214 tests in the full benchmark harness) and held-out FARO laser ground truth.
