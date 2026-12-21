"""Monocular video tracking on every A frame. No camera or reference files."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from . import rgb_large
from .rgb_pipeline import select
from .stereo_views import H, W, digest

DROID = "2dfd39f0dcad44012ca7bbb8aa70b55edbfa9c99"
WEIGHT = "46476ef64cde45a97504910d6f3de2eef7b398ec1c6e4e668815c29076024526"
TRACK_SIZE = (240, 320)
SAMPLE = 80
FILES = ("video_track.py", "rgb_large.py", "rgb_pipeline.py", "stereo_views.py")


def load_movie(video):
    """Match the original 80 timestamps while keeping motion between them."""
    cap = cv.VideoCapture(str(video))
    small, bgr = [], []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape != (H, W, 3):
                frame = cv.resize(frame, (W, H), interpolation=cv.INTER_AREA)
            small.append(
                cv.cvtColor(
                    cv.resize(frame, (48, 36), interpolation=cv.INTER_AREA),
                    cv.COLOR_BGR2GRAY,
                )
            )
            bgr.append(frame)
    finally:
        cap.release()
    ids = select(small, SAMPLE)
    rgb = np.stack([bgr[i][:, :, ::-1] for i in ids])
    video = np.stack(
        [cv.resize(im, TRACK_SIZE[::-1], interpolation=cv.INTER_AREA) for im in bgr]
    )
    return rgb, ids, video


def extrinsics(path):
    """DROID returns world_from_camera, with XYZW rotations."""
    if (
        path.ndim != 2
        or path.shape[1] != 7
        or not np.isfinite(path).all()
        or not np.allclose(np.linalg.norm(path[:, 3:], axis=1), 1, atol=1e-3)
    ):
        raise ValueError("Invalid monocular trajectory")
    w = np.repeat(np.eye(4)[None], len(path), axis=0)
    w[:, :3, 3] = path[:, :3]
    w[:, :3, :3] = Rotation.from_quat(path[:, 3:]).as_matrix()
    return np.linalg.inv(w)


def lens_from_images(net, rgb):
    # Estimate only the common intrinsics from 12 distributed A frames.
    sample = rgb[np.linspace(0, len(rgb) - 1, 12, dtype=int)]
    _, k, _, _ = rgb_large.infer(net, sample, 504)
    lens = np.median(k.cpu().numpy(), axis=0)
    if not np.isfinite(lens).all() or min(lens[0, 0], lens[1, 1]) <= 0:
        raise ValueError("Unusable focal length")
    return lens


def clock():
    torch.cuda.synchronize()
    return perf_counter()


def run_track(path, frames, ids, lens, sparse):
    from droid import Droid

    keep = ids if sparse else np.arange(len(frames))
    args = SimpleNamespace(
        weights=str(path),
        image_size=list(TRACK_SIZE),
        buffer=len(keep) + 32,
        stereo=False,
        disable_vis=True,
        beta=0.3,
        filter_thresh=2.4,
        warmup=8,
        keyframe_thresh=4.0,
        frontend_thresh=16.0,
        frontend_window=25,
        frontend_radius=2,
        frontend_nms=1,
        backend_thresh=22.0,
        backend_radius=2,
        backend_nms=3,
        upsample=False,
    )
    slam = Droid(args)
    images = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()
    h, w = TRACK_SIZE
    fx, fy, cx, cy = lens[[0, 1, 0, 1], [0, 1, 2, 2]]
    k = torch.tensor(
        [fx * w / W, fy * h / H, cx * w / W, cy * h / H], dtype=torch.float32
    )
    for i in keep.tolist():
        slam.track(i, images[i : i + 1], intrinsics=k)
    if not slam.frontend.is_initialized:
        raise ValueError("Insufficient motion to initialise SLAM")
    t = clock()
    count = slam.video.counter.value
    key_ids = slam.video.tstamp[:count].cpu().numpy().astype(int)
    # Optimize the global graph, then query exactly the original 80 times.
    poses = slam.terminate((i, images[i : i + 1], k) for i in ids.tolist())
    return extrinsics(poses), key_ids, t


def run(net, movie, weights, out, sparse):
    dest = out / movie.stem
    if dest.exists():
        raise FileExistsError(dest)
    tmp = dest.with_name(".pending-" + movie.stem)
    tmp.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    rgb, ids, frames = load_movie(movie)
    loaded = clock()
    lens = lens_from_images(net, rgb)
    lensed = clock()
    e, keys, tracked = run_track(weights, frames, ids, lens, sparse)
    solved = clock()
    np.savez(
        tmp / "prediction.npz",
        k=np.repeat(lens[None], SAMPLE, axis=0),
        e=e,
        ids=ids,
        keys=keys,
    )
    packed = clock()
    stats = {
        "A": movie.stem,
        "mode": "sparse" if sparse else "full",
        "movie": digest(movie),
        "pixels": hashlib.sha256(rgb).hexdigest(),
        "frames": len(frames),
        "keyframes": len(keys),
        "times": np.diff([start, loaded, lensed, tracked, solved, packed]).tolist(),
        "seconds": packed - start,
        "checkpoint": rgb_large.SHA,
        "revision": DROID,
        "weights": WEIGHT,
        "peak_mb": torch.cuda.max_memory_allocated() / 1e6,
        "prediction": digest(tmp / "prediction.npz"),
        "source": {f: digest(Path(__file__).with_name(f)) for f in FILES},
    }
    (tmp / "times.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    tmp.rename(dest)
    print(
        "TRACK",
        movie.stem,
        stats["mode"],
        len(frames),
        len(keys),
        np.round(lens.diagonal(), 2),
        round(stats["seconds"], 2),
        np.round(stats["times"], 2),
        round(stats["peak_mb"]),
        flush=True,
    )


def check_source(path):
    import droid

    root = Path(droid.__file__).resolve().parents[1]
    rev = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if rev != DROID or digest(path) != WEIGHT:
        raise ValueError("Unpinned tracking implementation")
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "diff",
            "--exit-code",
            "HEAD",
            "--",
            "droid_slam",
            "src",
        ],
        check=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("da3", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("movies", type=Path, nargs="+")
    cli.add_argument("--sparse", action="store_true")
    args = cli.parse_args()
    cv.setNumThreads(1)
    check_source(args.weights)
    net = rgb_large.load(args.da3)
    for movie in args.movies:
        run(net, movie, args.weights, args.out, args.sparse)
