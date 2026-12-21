"""Controlled A-only replay. Compare DA3 Large with and without recorded cameras."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch

from . import rgb_large
from .cloud import pack
from .rgb_pipeline import select
from .stereo_fit import train
from .stereo_scene import seed
from .stereo_views import H, W, digest

TAGS = ("capturePosed", "captureRGB")
WIDTH = 504
FILES = (
    "capture_pair.py",
    "rgb_large.py",
    "rgb_pipeline.py",
    "stereo_fit.py",
    "stereo_scene.py",
    "surfel_fit.py",
    "stereo_views.py",
    "cloud.py",
)


def decode(movie, valid, count):
    # Shared sample selection sees frame indices plus thumbnails, never pose values.
    if (
        len(valid) < 80
        or valid[0] < 0
        or valid[-1] >= count
        or not (np.diff(valid) > 0).all()
    ):
        raise ValueError("Invalid movie interval")
    small = []
    cap = cv.VideoCapture(str(movie))
    try:
        for i in range(count):
            if not cap.grab():
                raise ValueError("Truncated A movie")
            if len(small) < len(valid) and i == valid[len(small)]:
                ok, bgr = cap.retrieve()
                if not ok:
                    raise ValueError("Missing selected thumbnail")
                small.append(
                    cv.cvtColor(
                        cv.resize(bgr, (48, 36), interpolation=cv.INTER_AREA),
                        cv.COLOR_BGR2GRAY,
                    )
                )
        if cap.grab():
            raise ValueError("Longer A movie than expected")
        slots = select(small, 80)
    finally:
        cap.release()
    ids = valid[slots]
    frames = []
    cap = cv.VideoCapture(str(movie))
    try:
        for i in range(ids[-1] + 1):
            if not cap.grab():
                raise ValueError("Truncated A movie on second pass")
            if i == ids[len(frames)]:
                ok, image = cap.retrieve()
                if not ok or image.shape != (H, W, 3):
                    raise ValueError("Expected complete VGA frames")
                frames.append(cv.cvtColor(image, cv.COLOR_BGR2RGB))
    finally:
        cap.release()
    return np.stack(frames), slots


def reference_frame(e):
    local = e @ np.linalg.inv(e[0])
    radius = np.linalg.norm(np.linalg.inv(local)[:, :3, 3], axis=1)
    # Match torch.median, which takes the lower middle of an even-sized batch.
    span = max(0.1, np.sort(radius)[(len(radius) - 1) // 2])
    local[:, :3, 3] /= span
    return local


class Conditioned:
    """Supply camera tokens and recover depth in the same units as the recorded poses."""

    def __init__(self, net, k, e):
        self.net, self.k, self.e = net, k, e
        self.scale = None
        self.factor = None

    def __call__(self, x):
        from depth_anything_3.utils.pose_align import align_poses_umeyama

        def tensor(a):
            return torch.as_tensor(a[None], device=x.device, dtype=torch.float32)

        lens = self.k.copy()
        lens[:, 0] *= x.shape[-1] / W
        lens[:, 1] *= x.shape[-2] / H
        pred = self.net(x, tensor(reference_frame(self.e)), tensor(lens))
        estimated = pred.extrinsics[0].float().cpu().numpy()
        _, _, scale = align_poses_umeyama(
            estimated, self.e, ransac=True, random_state=42
        )
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("No valid predicted to recorded scale")
        self.scale = float(scale)
        depth = pred.depth.float() / scale
        self.factor = float(2 / depth.median())
        return SimpleNamespace(
            depth=depth, intrinsics=tensor(lens), extrinsics=tensor(self.e)
        )


def run(net, movie, session, root, tag):
    folder = root / tag / movie.stem
    if tag not in TAGS or folder.exists():
        raise ValueError("Unexpected arm or existing scene")
    dst = folder.with_name(".incomplete-" + movie.stem)
    dst.mkdir(parents=True, exist_ok=False)
    frames = session / "frames.json"
    meta = json.loads(frames.read_text())
    if set(meta) != {"count", "movie", "valid"} or digest(movie) != meta["movie"]:
        raise ValueError("Unexpected A inputs")
    valid = np.array(meta["valid"], dtype=int)
    torch.manual_seed(42)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    rgb, slots = decode(movie, valid, meta["count"])
    decoded = perf_counter()
    capture = {}
    model = net
    if tag == "capturePosed":
        cameras = session / "cameras.npz"
        with np.load(cameras) as data:
            if set(data.files) != {"ids", "e", "k"} or not np.array_equal(
                data["ids"], valid
            ):
                raise ValueError("Mismatched A cameras")
            model = Conditioned(net, data["k"][slots], data["e"][slots])
    images, k, e, z = rgb_large.infer(model, rgb, WIDTH)
    if tag == "capturePosed":
        capture = {
            "metadata": digest(cameras),
            "network_scale": model.scale,
            "units_per_meter": model.factor,
        }
    torch.cuda.synchronize()
    predicted = perf_counter()
    points, trust = seed(images, k, e, z)
    torch.cuda.synchronize()
    seeded = perf_counter()
    peak = torch.cuda.max_memory_allocated() / 1e6
    timings = {
        "decode": decoded - start,
        "model": predicted - decoded,
        "seed": seeded - predicted,
    }
    np.savez(
        dst / "prediction.npz",
        ids=valid[slots],
        e=e.cpu().numpy(),
        k=k.cpu().numpy(),
        sha=meta["movie"],
    )
    print(tag, movie.stem, timings, capture, flush=True)

    def source(root, idx):
        batch = tuple(torch.cat([v, v]) for v in (images, k, e, z, trust))
        return {"seconds": timings, "count": len(points), "points": tag}, points, *batch

    train(dst, "rgb", "anchored", source=source)
    fit = dst / "anchored1200"
    record = json.loads((fit / "rgb.json").read_text())
    if (
        record["views"] != 160
        or record["steps"] != 1200
        or digest(fit / "rgb.npy") != record["points"]
    ):
        raise ValueError("Incomplete fit")
    result = np.load(fit / "rgb.npy")
    writing = perf_counter()
    pack(result, dst / "scene.spz")
    packed = perf_counter()
    seconds = {**timings, "fit": record["seconds"]["fit"], "export": packed - writing}
    seconds["overhead"] = packed - start - sum(seconds.values())
    info = {
        "tag": tag,
        "checkpoint": rgb_large.SHA,
        "capture": capture,
        "movie": meta["movie"],
        "ids_source": digest(frames),
        "pixels": hashlib.sha256(rgb).hexdigest(),
        "code": {f: digest(Path(__file__).with_name(f)) for f in FILES},
        "width": WIDTH,
        "slots": record["views"],
        "steps": record["steps"],
        "count": len(result),
        "seconds": seconds,
        "total": packed - start,
        "peak_mb": max(peak, record["peak_mb"]),
        "asset": digest(dst / "scene.spz"),
        "size": (dst / "scene.spz").stat().st_size,
        "prediction": digest(dst / "prediction.npz"),
        "wall": perf_counter() - start,
    }
    (dst / "times.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    dst.rename(folder)
    print("complete", tag, movie.stem, info["total"], info["size"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("sessions", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("movies", type=Path, nargs="+")
    args = cli.parse_args()
    cv.setNumThreads(1)
    torch.set_float32_matmul_precision("high")
    net = rgb_large.load(args.weights)
    for i, movie in enumerate(args.movies):
        for tag in TAGS if i % 2 == 0 else TAGS[::-1]:
            run(net, movie, args.sessions / movie.stem, args.output, tag)
