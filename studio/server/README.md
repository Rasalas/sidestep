# SideStep Studio server

Drop a phone video into the browser and walk through it as a 3D room about a minute later. Everything runs on your own machine.

Two methods, chosen in the Studio:

- **SideStep** (default): Pi3X estimates cameras and depth from 160 frames, then depth-anchored 3D Gaussian Splatting trains 1,200 steps and writes a ~10 MB `scene.spz` plus a 150k-splat light copy. Needs one video of at least 3 seconds. About 70 s on an RTX 4060 Ti.
- **COLMAP**: classic camera solving with COLMAP, training with [Brush](https://github.com/ArthurBrussee/brush). Also takes 5+ photos.

## Requirements

Linux, an NVIDIA GPU with 16 GB (CUDA 12.4 driver or newer), `uv`, `node`/`npm`, `git`, `curl` and `ffmpeg`.

## Setup and start

```bash
studio/server/setup.sh   # once: two venvs, Brush, Pi3 + Pi3X weights (5.4 GB), depth model
studio/server/start.sh   # then open http://127.0.0.1:8750/
```

`setup.sh` checks every download against a SHA-256 and can be run again.

| Variable | Default | Meaning |
|---|---|---|
| `SIDESTEP_LISTEN` | `127.0.0.1` | Address to listen on, `0.0.0.0` for the LAN |
| `SIDESTEP_PORT` | `8750` | Port |
| `SIDESTEP_HOSTS` | | Extra host names the server answers to, e.g. its LAN or Tailscale name |
| `RAUMSPUR_LIBRARY` | `studio/server/scenes` | Where the rooms are stored |

Changes (upload, delete, cancel, rotate) are only accepted with the `x-raumspur: local` header that the Studio sends.

## Layout

```text
studio/server/
├── serve.py          # Studio UI, viewer and docs at /, reconstruction API at /api
├── job.py            # SideStep pipeline for one room, runs in .venv-gpu
├── light.py          # 150k-splat light copy
├── spz.mjs           # SPZ packing with Spark
├── raumspur/         # upload, job queue, COLMAP + Brush pipeline (from Raumspur)
├── gaussian_bench/   # filmPi: Pi3X cameras/depth, seeding, training
├── setup.sh · start.sh
└── requirements-server.txt · requirements-gpu.txt · package.json
```

The Pi3X weights are for research use. See [`THIRD_PARTY_LICENSES.md`](../../THIRD_PARTY_LICENSES.md) before any commercial use.
