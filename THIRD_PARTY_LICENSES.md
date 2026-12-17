# Third-Party Licenses & Model Weight Boundaries

**SideStep's own source code, browser viewer wrapper, epipolar diagnostics, tests, and written technical report are licensed under the Apache License 2.0 (Copyright 2026 Torben Buck).**

This repository does **not** redistribute any third-party neural network weights or raw benchmark datasets. If you reproduce individual benchmarks described in [`REPORT.md`](./REPORT.md) or [`LEDGER.md`](./LEDGER.md), you must download external weights and datasets directly from their upstream authors and comply with their respective licenses.

## 1. Bundled Browser Viewer Dependencies (Permissive / Commercial-Friendly)

| Component | License | Usage in SideStep |
|---|---|---|
| [Three.js](https://github.com/mrdoob/three.js) | MIT | WebGL camera & scene graph in `viewer/` |
| [Spark (`@sparkjsdev/spark`)](https://github.com/sparkjsdev/spark) | MIT | 60 FPS browser `.spz` Gaussian Splat renderer in `viewer/` |
| [Niantic SPZ format](https://github.com/nianticlabs/spz) | MIT | Compressed `<10 MB` 3D Gaussian Splat binary specification |

## 2. Permissively Licensed External Models Benchmarked

| Model | License | Commercial Use | Notes |
|---|---|---|---|
| **Depth Anything 3 Base (`DA3-Base`)** | Apache 2.0 | Yes | Fast (18.9 s), structurally behind Pi3X (46.6% depth) |
| **MapAnything** | Apache 2.0 | Yes | Joint 160-frame inference (24.2 s), 42.0% depth |
| **LingBot-Map V1** | Apache 2.0 | Yes | Streaming SLAM; 24.3% on 3 public rooms, 9–16 GB server-class VRAM |
| **MoGe-2** | MIT | Yes | Metric monocular depth prior; complementary blind-spot hits (41.3%) |
| **gsplat / PyTorch** | Apache 2.0 / BSD-3 | Yes | Differentiable 3D Gaussian Splatting training backend |

## 3. Non-Commercial Research-Only Models & Datasets (NOT Included)

The following external models and public test datasets were evaluated strictly for non-commercial research benchmarking. **Their weights are NOT included in this repository**, and any commercial deployment must replace them with permissively licensed models (or use the LiDAR-direct `rangeAtlas` path, which requires no external neural depth backbone):

| Component | Upstream License | Scope in SideStep |
|---|---|---|
| **Pi3X / Pi4** | Non-commercial research license | Benchmarked for `sharedScale`, `filmPi`, `poseAnchor` |
| **Depth Anything 3 Large / Giant 1.1** | CC BY-NC 4.0 | Benchmarked (`tangent160`, `surfaceBundle`, `Doppelatlas`) |
| **Niantic MVSAnywhere** | Non-commercial research license | Benchmarked (`Kameratausch`, `MehrbildSPZ`, `MassvergleichZehn`) |
| **Apple Depth Pro / Depth Pro 2** | Apple Machine Learning Research Model License (non-commercial) | Benchmarked (`Kantenstudie`, `Tiefenstrom`, `Konturraum`) |
| **NVIDIA ViPE / VGG-T³ / DVLT** | NVIDIA Non-Commercial / Research licenses | Benchmarked (`Schwenk`, `Bildtakt`, `Videogedaechtnis`, `Rekurrenz`) |
| **S2S-MVS** | Upstream research repository terms | Benchmarked (`Tiefenfolge`) |
| **Apple ARKitScenes** | Apple Sample Code / Research Dataset terms | Held-out FARO laser ground-truth benchmark & 3 public demo `.spz` showcases |
