# SideStep · Experiment Ledger

*Compact empirical memory across 110+ documented experiments (public Apple ARKitScenes FARO laser ground truth, independent Trajectory A → Trajectory B walkthroughs).*

## 1. Verified Baselines (RTX 4060 Ti 16 GB, warm weights — unless noted)

| Track & Variant | Scope | Depth `±5%` | Gaps | SSIM | Contour-F1 | Time / Room | Size | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Stage 3 · `rangeAtlas`** *(Phone + iPhone LiDAR)* | 10 rooms *(7 extra: 82.5%, room mean 85.2%)* | **84.31%** | **0.14%** | 0.653 | 0.687 | **2.15 s** | **4.05 MB** | Commercial-friendly (no non-commercial depth net); oracle ceiling 93.9% |
| **Stage 3 · `rangeOnly`** *(SPZ + 160 LiDAR maps)* | 3 hard pilot rooms | **84.75%** | 0.16% | **0.719** | 0.675 | 17.0 s | 9.59 MB | Walkable `<10 MB` SPZ with full LiDAR input |
| **Stage 2 · `sharedScale` (Blind #21–#25)** | 5 unseen blind rooms *(full traj. 85.11%)* | **90.97%** | **0.05%** | 0.717 | **0.749** | 28.7 s | 9.57 MB | Upright Pi3X + global 160-camera scale graph (research license) |
| **Stage 2 · `sharedScale`** *(Recorded cameras)* | **20 rooms** *(14 held-out: 73.03%)* | **74.62%** | 0.76% | 0.673 | 0.661 | **29.0 s** | 9.61 MB | +12.5 pts over DA3 `tangent160` & 33% faster; all 20 SPZs browser-verified |
| **Stage 2 · `poseAnchor`** *(Soft camera refinement)* | 10 rooms *(scale-adj. depth **84.79%**)* | 71.91% | 1.24% | 0.648 | **0.696** | **28.9 s** | 9.60 MB | Sharpens Contour-F1 & edge contrast (`43.5→46.6%`) in **10/10 rooms** (±15 mm / ±0.6°) |
| **Stage 2 · Browser Atlas** *(WebGL 2-Pass)* | 10 rooms *(44–50 FPS on Mac M4)* | 83.4 / 72.9% | 0.7–0.9% | — | — | ~4–16 s | ~4.0 MB | Direct browser atlas without 3DGS |
| **Stage 1 · `filmPi`** *(Pure MP4, no sensors)* | **10 rooms** *(full traj. 70.65%)* | **73.84%** | 0.52% | 0.594 | 0.501 | **28.4 s** | 9.61 MB | +23.6 pts over earlier DROID+DA3 MP4 baseline & 2.4× faster |
| *Earlier · `tangent160` (DA3-Large)* | 20 rooms *(5 blind #16–#20: 66.34%)* | 62.14% | 0.72% | 0.666 | 0.647 | 43.3 s | 9.62 MB | Previous DA3-Large best standard |
| *Earlier · `surfaceBundle` (DA3-Large)* | 15 rooms *(10 known: 67.60%)* | 62.37% | 1.07% | 0.676 | 0.657 | 34.7 s | 9.47 MB | Mutual neighbor depth confirmation |
| *Earlier · Pure MP4 (`Formtreue` / `Rückweg`)* | 10 known / 15 rooms *(5 blind: 37.67%)* | 58.27 / 52.22% | 0.43 / 1.55% | 0.578 / 0.554 | 0.584 | 61–69 s | 9.47 MB | DROID-SLAM + scale preservation |
| *Anchor · Old `pointvote` 176³ TSDF Mesh* | 5 earlier rooms | 55.60% | 4.48% | 0.562 | 0.593 | ~47 s *(Mac M4)* | 44.83 MB | Starting anchor before 3DGS/SPZ pivot |

---

## 2. Rejected Hypotheses & Structural Dead Ends (Do Not Repeat)

| Hypothesis / Method | Measured Result | Structural Reason for Failure |
|---|---|---|
| **`metricAnchor` (`Pi3X + MVSAnywhere` scale, 10 rooms)** | 3 pilot rooms `65.3→83.0%`, **7 extra rooms `75.4→50.1%`** → 10 rooms `71.9→61.5%` (48.9 s) | A single bad scale factor (`0.9446` in room `47331068`) collapses an 85.5% scene to 14.9% (105k points pushed too close). Classic 3-room overfitting trap! |
| **`S2S-MVS` LCV full-res VGA (160 maps, 35–36 s, 5.4 GB)** | Pre-SPZ: App `66.9→79.0%` (thin objects `420→625`, gap pixels `56→157`), MP4 `60.3→46.2%` | App loses `−14.9 pts` in kitchen (0/209 complete gaps); MP4 collapses from pose errors already inside the MVS cost volume. |
| **`MVSAnywhere` Hero direct SPZ + `poseAnchor` (56.7 s)** | 3 App rooms `65.3→70.3%` (Wardrobe `28→74.5%`, shoe rack `39→90%`), kitchen `78→49.9%` | Kitchen collapses by `−28.5 pts` and scale-invariant local shape worsens in all 3 rooms; 0/1,316 complete narrow gaps. |
| **Multi-view Patch Homography + Normal Consistency 3DGS** | 3 App rooms `65.3→65.2%`, F1 `0.706→0.691`, gap pixels `693→611` (41 s) | Starting depth already bridges across 51 cm openings like a flat curtain (`1.08 m` vs `1.69 m` laser); photometric refinement paints the background onto that curtain. |
| **2-Sided 3D Edge Loss from Apple Depth Pro 2 in 3DGS** | 3 rooms: MP4 `60.5→60.3%`, App `65.6→65.5%`, gap pixels `605→821` (49 s) | Pre-training edge search hits only `3/1,316` gap edge pairs (vs. `258–443` with laser); 0/1,316 complete gap profiles. |
| **Apple Depth Pro 2 Video Depth (16 s / 160 frames)** | Pre-SPZ: MP4 `60.3→53.5%`, App+tracks `66.9→66.3%` (edges `54.7%`, stability `68.7%`, kitchen `−39.7 pts`) | Proved subpixel shift law: `±5%` depth shifts edges `6.93 px` at 640 px (`±0.5% = 0.65 px`). Only 8/104 valid gaps survive reprojection. |
| **12 Depth Maps inside Pi3X Depth-Conditioning Input** | MP4: 3 pilot `60.5→65.6%`, **7 extra `76.0→70.9%`** → 10 rooms `70.7→69.0%` (30.8 s); App `±2%` `39.2→44.8%`, kitchen `−6.9 pts` | Fixes 11,271 blind spots but loses 18,707 net points via overly close foreground planes. |
| **Pi4 Dense Motion Tracks + Joint Focal/Camera/Depth Opt.** | Pre-SPZ: MP4 `60.9→64.7%` (89–91 s); Pi4-448 alone `66.3%`; 12 LiDAR + Pi4 gap-fill `78.6%` (`±2%`: `47.6%`) | Lower 2D reprojection error degrades 3D kitchen depth (`80.9→61.9%`); too slow (`~90 s` pre-export). |
| **NVIDIA ViPE 30 FPS (1,117 frames) + Pi3X** | 3 MP4 rooms: 6→30 FPS `49.2→60.2%` vs Pi3X `60.9%` (Ø `337 s`, kitchen `559 s`) | Eliminates all **14/14** fast-pan rotation breaks (`≥120°/s`, max error `6.89°`), but 9 min/room and kitchen still `−20.6 pts` behind Pi3X. |
| **NVIDIA ViPE 6 FPS + Pi3X / MoGe-2** | 3 MP4 rooms: `60.9→49.1%` (Wardrobe `72.2%`, Bath `72.9%`, Kitchen `0.02%`; 125–166 s) | Zero errors on 436 slow moves (`<120°/s`), 13 catastrophic rotation breaks on 36 fast kitchen pans (`≥120°/s`). |
| **Scratch Multi-View / 3D Fusion Nets (12–24 rooms)** | `Blickrichtung` 967k MVS `45.2%` vs `73.1%`; `Raumdichte` 96³ fusion `71.7→71.0%`; `Strahlnetz`, `Weltpunkte`, `Raumform` | Training small networks from scratch on 12–24 rooms cannot beat 1B-parameter pretrained backbones; fails to generalize beyond pilot rooms. |
| **MoGe-2 & Original VGGT-1B Standalone Replacement** | 10 rooms: Pi3X `69.0%` vs VGGT-1B `50.5%` & MoGe-2 `48.4%` (VGGT MP4 `26.8%`) | Strong on Pi3X blind spots (`MoGe-2 41.3%`, `VGGT 30.6%` vs `16.2%`), but too weak standalone. |
| **Self-Supervised Holdout / Ray-Bundle / Photometric BA** | `Teilblicke` 80/80 split `60.5→59.9%`; `Messbahn` `65.6→53.0%`; `Gegenblick` `+0.01 pt`; `CoTracker3` `60.5→51.3%` | Lower 2D reprojection error on Trajectory A masks global scale/depth drift and degrades Trajectory B 3D depth. |
| **App 2-Pass Pi3X + `poseAnchor` (`replayAnchor`)** | 3 pilot `84.1→89.9%`, 7 extra `66.4→65.1%` → 10 rooms `72.5→73.6%`, stability `−2.3 pts`, `41.4 s` | Pilot gain fails to generalize across the other 7 rooms at +12 s runtime. |
| **RootSIFT + PnP Auto Camera Fix without Re-Depth** | 10 MP4 rooms: rotation errors `>30°` cut `34→8` in `+1.0 s`, but depth `70.7→67.9%` | Keeping frozen Pi3X depths from originally flipped frames causes 98.5% of loss in 6 floor views. |
| **NVIDIA `VGG-T³` (TTT, 160 frames @ 518×392)** | 3 MP4 rooms `60.5→19.8%`, F1 `0.190`, `71.4 s`, ~15 GB VRAM | ~14 cm median camera pose drift before SPZ export; 99.8% fill with wrong geometry is unusable. |
| **UFM Wide-Baseline Correspondences (`Bewegungsprobe`)** | 3 hard MP4 `60.5→67.7%`, 7 extra `76.0→73.4%` → 10 rooms `70.7→71.5%`, `59.1 s` | Pulls 54.6k points too close in 3 rooms and opens up to 23.5% holes in occluded areas at 2× runtime. |
| **Pi3X High-Res `448×336` (Grouped & Full)** | Grouped `5.08%` (46 s); Full `56.39%` (65.8 s) vs `280 px` `60.51%` | Group boundaries introduce 7/8 huge rotation jumps; full 448 px collapses Wardrobe (`54→32%`) at 2.3× time. |
| **Pi4 Direct / Pi4 Cameras + Pi3X (10 MP4 rooms)** | Pi4 alone `67.0%` (57 s); Pi4+Pi3X `65.5%` (69.5 s) vs Pi3X `70.7%` | Sharper contours (`0.587–0.592 F1`), but less reliable global depth and ~2× slower. |
| **LingBot-Map V1 (Apache 2.0 Streaming SLAM)** | 3 public rooms `24.25%` (`63.8–98 s`, 9–16 GB VRAM) | Requires server-class GPU memory (not mobile-runnable) and suffers severe kitchen drift. |
| **Apache-2.0 Backbones (`DA3-Base`, `MapAnything`, `FoundationStereo`)** | `DA3-Base` `46.6%` (18.9 s); `MapAnything` `42.0%` (24.2 s); `FoundationStereo` `22.7%` (68.6 s) | Structurally far below Pi3X (`83.5%` on the same 3-room slice); commercial open-weight gap remains open. |
| **Pi3X LoRA Fine-Tuning (v1 mobile depths & v2 FARO lasers)** | 6 val rooms: MP4 `72.4→70.4%`, App `76.5→75.9%` (21 train rooms) | 21 rooms are insufficient to stably fine-tune a foundation geometry backbone without inducing depth bias. |
| **NVIDIA DVLT (Iterative Backbone, 504×378)** | 5 rooms `45.3%` vs Pi3X `74.0%`, `49.6 s`, 7.3 GB VRAM | Severe portrait-orientation focal-length error (`13.0%` portrait vs `2.75%` landscape). |
| **2DGS (`discScale`) / Splat Splitting (`Kantenanteil`) / TSDF-Start** | `discScale` `63.6→63.8%` (60.4 s); Splat split `−0.4 to −0.5 pts`; TSDF `68.6%` | 2× slower or slight depth loss; 3DGS cannot invent depth behind a flat starting curtain. |
| **SPZ Compression (Ruled Out as Bottleneck)** | 20 rooms, 2.44M rays: net loss only **140 / 2,442,675 hits (`0.007 pts`)** | Niantic SPZ quantization (`~9.6 MB`) is virtually lossless geometrically. |
