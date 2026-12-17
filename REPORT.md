# SideStep: Fast, `<10 MB` Walkable 3D Scenes from Handheld Phone Video — and the Epipolar Limits of Stepping Sideways

**Author:** Torben Buck  
**Date:** December 2026  
**License:** Apache License 2.0 (code, viewer, evaluation, and text — see [`THIRD_PARTY_LICENSES.md`](./THIRD_PARTY_LICENSES.md) for external model weight boundaries)

> **Methodology Colophon:** Problem formulation, real-world quality bar (`<10 MB` SPZ, `<60 s`, true off-axis walkability), visual inspection, and strategic direction by Torben Buck. Code implementation, GPU benchmarking, and iterative experiments were executed with supervised AI research & coding agents (Codex and Antigravity in T3 Code), verified against 1,214 automated tests and held-out FARO laser ground truth on public Apple ARKitScenes recordings.

---

## Abstract

Turning a casual handheld smartphone video into a **freely walkable** 3D scene traditionally requires 5–20 minutes of Structure-from-Motion (COLMAP) and 3D Gaussian Splatting (3DGS), producing 100–400 MB `.ply` files that struggle in mobile web browsers. Over 110+ systematic experiments on consumer hardware (**NVIDIA RTX 4060 Ti 16 GB** and **Apple Mac M4**), **SideStep** establishes a three-tier pipeline that builds browser-ready **`<10 MB` `.spz`** scenes (60 FPS in WebGL) in **~29 seconds** — and **4.05 MB** LiDAR atlases in **2.15 seconds**.

Crucially, instead of optimizing for on-axis rendering metrics (PSNR/SSIM along the recording trajectory), every experiment is evaluated on an **independent second walkthrough (*Trajectory B*)** against held-out FARO laser depths (`±5%` and `±2%` accuracy, gap rate, multi-view stability, and narrow-gap cross-sections). Beyond practical gains (**55.6% → 73.84%** pure MP4, **74.62%** across 20 rooms with recorded cameras, **90.97%** on 5 unseen blind rooms, **84.31%** with iPhone LiDAR), we derive and empirically verify two simple epipolar physics laws explaining why **40+ popular 3D-vision fixes fail**:

1. **The Pose-to-Depth SNR Wall:** At typical indoor distances ($z = 2\text{ m}$), a 5% depth change shifts an epipolar pixel by only **1.44 px**, whereas unposed MP4 camera error averages **5.24 px** ($\text{SNR} = 0.27$).
2. **The Subpixel Gap-Collapse Law:** On a 640 px frame, a ±5% depth error shifts foreground occlusion edges by **6.93 px** under side-stepping — sealing narrow gaps (e.g., 4 px between an object and a shelf) even when every pixel satisfies the ±5% depth norm. Resolving crisp object boundaries requires **$\le 0.5\%$ local depth accuracy**.

---

## 1. The Evaluation Protocol: Why "Side-Stepping" Matters

Standard novel-view synthesis benchmarks often hold out every 8th frame from the *same* smooth camera sweep. A model can achieve high PSNR/SSIM by painting crisp RGB textures onto inaccurate geometry — a trick that collapses the instant a user takes a **side step** in VR or a browser.

SideStep enforces a strict **two-trajectory benchmark** on public Apple ARKitScenes rooms:

- **Input (*Trajectory A*):** 160 selected frames from a handheld scan (pure `.mp4`, recorded phone cameras, or recorded cameras + iPhone LiDAR).
- **Held-Out Evaluation (*Trajectory B*):** An independent walkthrough of the same room, scored against dense FARO laser ground truth (`403,570` rays on 3 hard pilot rooms; `1,165,839` rays on 10 rooms; `2,470,000` rays on 20 rooms).
- **Multi-Axis Scoreboard:** Every candidate must report **Depth `±5%`**, **Strict Depth `±2%`**, **Gaps** (missing depth counts as error), **View-Pair Stability** (two views agreeing within 2% spatial residual), **SSIM**, **Contour-F1**, **Build Time (s/room)**, and **File Size (MB/room)**.
- **3-to-10-Room Generalization Gate:** No method becomes standard based on 3 pilot rooms alone. As our late `12× MoGe-2` and `metricAnchor` experiments dramatically proved, gains of `+5` to `+17.7 pts` on 3 pilot rooms can invert into `−5` to `−25 pts` losses on 7 unseen rooms.

---

## 2. Three-Tier Performance Summary

All GPU timings below were measured on an **NVIDIA RTX 4060 Ti (16 GB)** with loaded weights; the starting mesh anchor was measured on an **Apple Mac M4**.

| Tier & Method | Hardware | Scope | Depth `±5%` | Gaps | SSIM | Contour-F1 | Time | Size |
|---|---|---|---:|---:|---:|---:|---:|---:|
| *Starting Anchor: 176³ TSDF Mesh* | Mac M4 | 5 rooms | 55.60% | 4.48% | 0.562 | 0.593 | ~47 s | 44.83 MB |
| *Reference: COLMAP + 3DGS* | RTX 4060 Ti | Typical | — | — | — | — | ~5–20 min | 100–400 MB |
| *Reference: LingBot-Map V1 (Apache 2.0)* | RTX 4060 Ti *(9–16 GB VRAM)* | 3 public rooms | 24.25% | — | — | 0.310 | 64–98 s | `<10 MB` |
| **Tier 1 · Pure MP4 (`filmPi`)** | RTX 4060 Ti | 10 rooms *(full traj. 70.65%)* | **73.84%** | 0.52% | 0.594 | 0.501 | **28.4 s** | **9.61 MB** |
| **Tier 2 · Recorded Cameras (`sharedScale`)** | RTX 4060 Ti | 20 rooms *(14 held-out 73.03%)* | **74.62%** | 0.76% | 0.673 | 0.661 | **29.0 s** | **9.61 MB** |
| **Tier 2 · Blind Validation (`sharedScale`)** | RTX 4060 Ti | 5 blind #21–#25 *(full 85.11%)* | **90.97%** | **0.05%** | 0.717 | **0.749** | **28.7 s** | **9.57 MB** |
| **Tier 2 · Edge Sharpness (`poseAnchor`)** | RTX 4060 Ti | 10 rooms *(10/10 sharper)* | 71.91% *(84.8% scale-adj.)* | 1.24% | 0.648 | **0.696** | **28.9 s** | **9.60 MB** |
| **Tier 3 · App + iPhone LiDAR (`rangeAtlas`)** | RTX 4060 Ti | 10 rooms *(room mean 85.2%)* | **84.31%** | **0.14%** | 0.653 | 0.687 | **2.15 s** | **4.05 MB** |
| **Tier 3 · App + iPhone LiDAR (`rangeOnly` SPZ)** | RTX 4060 Ti | 3 hard pilot rooms | **84.75%** | 0.16% | **0.719** | 0.675 | **17.0 s** | **9.59 MB** |

### Key Takeaways from the Three Tiers
1. **SPZ compression is not the bottleneck:** Across 20 rooms (2,442,675 laser hits), Niantic SPZ quantization (`~9.6 MB`) loses only **140 net hits (`0.007` percentage points)** compared to uncompressed floating-point Gaussians.
2. **Soft camera refinement (`poseAnchor`) is a free sharpness win:** Allowing recorded app cameras to adjust by up to `±15 mm` / `±0.6°` during 1,200-step 3DGS optimization (median shift `4.6 mm` / `0.20°`) improves Contour-F1 in **10/10 rooms** (`0.671 → 0.696`), lifts edge contrast (`43.5% → 46.6%`), and adds zero runtime overhead (`28.9 s`).
3. **Real LiDAR beats neural depth on speed, size, accuracy, and licensing:** `rangeAtlas` achieves **84.31%** in **2.15 s** and **4.05 MB** without needing any non-commercial neural depth network. On non-LiDAR phones (e.g., Android ARCore depth), sparse software depth did not help (`+0.27 pts`), whereas recorded 6-DoF camera poses + fixed intrinsics delivered the entire Tier-2 advantage.

---

## 3. Analytical Geometry: Two Hard Physical Walls

### 3.1 Why Pure-MP4 Multi-View Stereo Fails (Pose-to-Depth SNR)

Consider two pinhole cameras with focal length $f$ separated by baseline $B$, observing a 3D surface point at depth $z$. The disparity $d = f B / z$ responds to a small relative depth perturbation $\varepsilon = \Delta z / z$ by:

$$\Delta u_{\text{depth}} = \left|\frac{\partial d}{\partial z}\right| \Delta z = f \cdot \frac{B}{z} \cdot \varepsilon$$

For handheld indoor scans ($f \approx 530\text{ px}$, typical paired baseline $B \approx 0.11\text{ m}$, $z = 2.0\text{ m}$, $\varepsilon = 5\%$):

- **Median depth signal:** $\Delta u_{\text{depth}} = \mathbf{1.44\text{ px}}$
- **Measured MP4 camera reprojection error** (42,216 projections across 805 pairs): $\Delta u_{\text{pose}} = \mathbf{5.24\text{ px}}$
- **Signal-to-Noise Ratio:**
  $$\text{SNR} = \frac{\Delta u_{\text{depth}}}{\Delta u_{\text{pose}}} = \frac{1.44}{5.24} \approx \mathbf{0.27}$$

Camera pose noise from unposed MP4 video is **3.6× larger than the 5% depth signal itself**. This immediately explains why strong posed-MVS backbones collapse on MP4 poses while beating Pi3X on recorded App poses:

- **Niantic `MVSAnywhere`:** App cameras `61.53% → 62.86%` (edges `45.2% → 49.6%`, stability `55.0% → 67.0%`), but MP4 collapses `60.86% → 40.13%`.
- **`S2S-MVS` (full-resolution VGA):** App cameras `66.85% → 78.95%` (+12.1 pts, thin objects `420 → 625`, gap pixels `56 → 157`), but MP4 collapses `60.34% → 46.15%`.

### 3.2 Why Narrow Gaps Vanish Under Side-Stepping (Subpixel Edge Shift)

The same epipolar equation governs how far a foreground occlusion edge shifts in image space when the viewer steps sideways. In controlled measurements on 640 px frames (`Tiefenstrom`), relative depth error $\varepsilon$ produces a strictly linear edge displacement:

| Relative Depth Error $\varepsilon$ | Typical Edge Shift $\Delta u_{\text{edge}}$ (640 px frame) | Effect on a 4 px Gap |
|---:|---:|---|
| **±0.5%** | **0.65 px** | Subpixel — gap stays cleanly open |
| **±1.0%** | **1.31 px** | Borderline — edges begin encroaching |
| **±2.0%** | **2.67 px** | Both sides overlap (`2 × 2.67 = 5.34 px > 4 px`) |
| **±5.0%** | **6.93 px** | **Completely sealed despite passing ±5% depth!** |

Any opening narrower than $w_{\min} = 2 \cdot \Delta u_{\text{edge}}$ vanishes mathematically under off-axis viewing. Furthermore, cross-section profiling of 1,316 narrow reference openings (`Flaechenblick`) revealed a second failure mode: **curtain bridging**. On a verified 51 cm opening (Laser: `1.18 m` left edge → **`1.69 m`** gap interior → `1.17 m` right edge), standard Pi3X+3DGS reconstructions remain flat at **`~1.08 m`** straight across the gap, painting the background texture onto the foreground curtain. Even with `±6 px` spatial tolerance (where shifted laser ground truth scores **1,316 / 1,316**), both 3DGS variants scored **0 / 1,316**.

---

## 4. Major Empirical Lessons & Generalization Traps

### 4.1 30 FPS Fixes Tracking Breaks — Not 3D Geometry
In 6-FPS public videos, **NVIDIA ViPE** made **0** rotation errors `>30°` across 436 slower movements (`<120°/s`), but suffered **13** catastrophic tracking breaks across 36 fast kitchen pans (`≥120°/s`), collapsing kitchen depth to `0.02%`. Feeding the true **30-FPS** original recording (1,117 frames) eliminated **all 14/14** large rotation errors (pan error `42.87° → 0.80°`, median position error `1.47 m → 4.3 cm`). Yet tracking alone took **9.3 minutes** on the RTX 4060 Ti, and kitchen depth only recovered to `32.07%` (still far behind Pi3X's `52.70%`), proving that smooth camera tracks alone do not repair foreground depth bias.

### 4.2 Why 3-Room Pilot Benchmarks Are Dangerous
Two of our most exciting pilot breakthroughs collapsed when generalized to 7 additional unseen rooms:

1. **`12× MoGe-2` depth conditioning inside Pi3X (MP4):**
   - 3 pilot rooms: `60.51% → 65.56%` (**+5.05 pts**)
   - 7 extra rooms: `76.01% → 70.89%` (**−5.13 pts**) → 10-room total `70.65% → 69.04%`.
2. **`metricAnchor` (`Pi3X` + `MVSAnywhere` metric scale, App cameras without LiDAR):**
   - 3 pilot rooms: `65.26% → 82.96%` (**+17.70 pts!** View stability `48.7% → 85.4%`, Bathroom **93.3%**)
   - 7 extra rooms: `75.44% → 50.09%` (**−25.35 pts!** Room `47331068` dropped from `85.5% → 14.9%` from a single `0.9446` scale factor) → 10-room total `71.91% → 61.47%`.

### 4.3 Small Scratch Networks Lose to Foundation Backbones
Every small multi-view or 3D fusion network trained from scratch on 12–24 ARKitScenes rooms (`Blickrichtung` 967k MVS: `45.2%` vs `73.1%`; `Raumdichte` 96³ fusion: `71.7% → 71.0%`; `Strahlnetz`, `Weltpunkte`, `Raumform`) failed to beat pretrained foundation backbones. Even LoRA fine-tuning of Pi3X on 21 rooms with FARO laser targets (`Sichtlinien`) degraded generalization (`72.4% → 70.4%` MP4, `76.5% → 75.9%` App).

### 4.4 Hardware Reality Check: Consumer GPU vs. Server-Class Models
Streaming foundation models like **LingBot-Map V1** (Apache 2.0) look real-time in server demos, but require **9–16 GB VRAM** (unsuitable for mobile hardware), run in **64–98 s** on an RTX 4060 Ti, and scored **24.25%** on the 3 hard public rooms due to indoor pan drift.

---

## 5. What Remains Open for Reaching 90%+

Our oracle bounds quantify the remaining headroom clearly:
- **Perfect gap filling alone:** `+0.83 pts` (`70.65% → 71.48%` MP4).
- **Perfect per-room global scale:** caps at **`80.0%` (MP4)** / **`85.0%` (App)**.
- **Per-pixel oracle over Pi3X + SPZ:** caps at **`87.39%`** (63,411 points missed by all 160 Pi3X proposals despite ≥2 laser confirmations).
- **Per-20cm-voxel oracle across diverse resolutions/backbones:** reaches **`90.14%`** (up to `94.28%` point-wise).

Reaching **>90% depth with crisp subpixel gaps** in `<60 s` and `<10 MB` requires:
1. **A permissively licensed (Apache 2.0 / MIT) next-generation joint pose + subpixel-geometry foundation model** trained at high resolution with explicit occlusion/multi-layer supervision (so openings are never bridged into flat curtains).
2. **Tightly calibrated mobile capture** (recorded 6-DoF ARKit/ARCore poses + fixed intrinsics + optional LiDAR/TrueDepth, planned as a dedicated open-source companion app `sidestep-capture`).
