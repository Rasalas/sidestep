"""A-only run with recorded intrinsics and poses, parallax and 160 distinct frames."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import fixed_flow, rgb_large
from .capture_pair import FILES, WIDTH, Conditioned, decode
from .cloud import pack
from .extra_rgb import read_frames
from .motion_anchor import shape_only
from .stereo_fit import train
from .stereo_scene import seed
from .stereo_views import digest
from .video_track import DROID, WEIGHT, clock

TAG = "fixedMotion"
WORKER = (
    *FILES,
    "extra_rgb.py",
    "motion_anchor.py",
    "motion_depth.py",
    "video_track.py",
    "fixed_flow.py",
    "fixed_capture.py",
)


def additional(valid, slots):
    """Take a second evenly distributed sample without repeating an anchor."""
    free = np.flatnonzero(~np.isin(np.arange(len(valid)), slots))
    if (
        len(free) < len(slots)
        or len(np.unique(slots)) != len(slots)
        or min(slots) < 0
        or max(slots) >= len(valid)
    ):
        raise ValueError("Cannot assemble distinct capture frames")
    return free[np.linspace(0, len(free) - 1, len(slots)).round().astype(int)]


def run(net, flow, movie, session, root):
    dst = root / TAG / movie.stem
    if dst.exists():
        raise FileExistsError(dst)
    tmp = dst.with_name(".pending-" + movie.stem)
    tmp.mkdir(parents=True, exist_ok=False)
    frames = session / "frames.json"
    cameras = session / "cameras.npz"
    meta = json.loads(frames.read_text())
    if set(meta) != {"count", "movie", "valid"} or digest(movie) != meta["movie"]:
        raise ValueError("Unexpected capture")
    valid = np.array(meta["valid"], dtype=int)
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    rgb, slots = decode(movie, valid, meta["count"])
    more = additional(valid, slots)
    photos = read_frames(movie, valid[more])
    with np.load(cameras) as data:
        if set(data.files) != {"ids", "e", "k"} or not np.array_equal(
            data["ids"], valid
        ):
            raise ValueError("Unexpected camera data")
        pose, lens = data["e"], data["k"]
    decoded = clock()
    model = Conditioned(net, lens[slots], pose[slots])
    primary, k, e, z = rgb_large.infer(model, rgb, WIDTH)
    inferred = clock()
    images = torch.cat([primary, primary.new_tensor(photos) / 255])
    extra = e.new_tensor(pose[more])
    extra[:, :3, 3] *= model.factor
    all_k = torch.cat([k, k.new_tensor(lens[more])])
    all_e = torch.cat([e, extra])
    target, confidence, neighbors = fixed_flow.measure(flow, images, all_k, all_e, z)
    measured = clock()
    fit, stats = shape_only(z, target, confidence)
    stats["median_ratio"] = float((fit / z).median())
    stats["mean_confidence"] = float(confidence.mean())
    del target, confidence
    corrected = clock()
    torch.manual_seed(42)
    points, trust = seed(primary, k, e, fit)
    seeded = clock()
    peak = torch.cuda.max_memory_allocated() / 1e6
    times = {
        "decode": decoded - start,
        "model": inferred - decoded,
        "parallax": measured - inferred,
        "learn": corrected - measured,
        "seed": seeded - corrected,
    }
    print("PARALLAX", movie.stem, stats, times, flush=True)

    def source(root, idx):
        depths = torch.cat([fit, torch.ones_like(fit)])
        scores = torch.cat([trust * 2, torch.zeros_like(trust)])
        return (
            {"seconds": times, "count": len(points), "points": TAG},
            points,
            images,
            all_k,
            all_e,
            depths,
            scores,
        )

    train(tmp, "rgb", "anchored", source=source)
    folder = tmp / "anchored1200"
    record = json.loads((folder / "rgb.json").read_text())
    if (
        record["views"] != 160
        or record["steps"] != 1200
        or digest(folder / "rgb.npy") != record["points"]
    ):
        raise ValueError("Incomplete fit")
    result = np.load(folder / "rgb.npy")
    trained = clock()
    pack(result, tmp / "scene.spz")
    np.savez(
        tmp / "prediction.npz",
        ids=valid[np.r_[slots, more]],
        e=all_e.cpu().numpy(),
        k=all_k.cpu().numpy(),
        neighbors=neighbors.cpu().numpy(),
    )
    (tmp / "fit.json").write_bytes((folder / "rgb.json").read_bytes())
    end = clock()
    times.update(fit=trained - seeded, export=end - trained)
    report = {
        "tag": TAG,
        "A": movie.stem,
        "movie": meta["movie"],
        "ids_source": digest(frames),
        "pixels": hashlib.sha256(rgb).hexdigest(),
        "extra_pixels": hashlib.sha256(photos).hexdigest(),
        "capture": {
            "metadata": digest(cameras),
            "network_scale": model.scale,
            "units_per_meter": model.factor,
        },
        "slots": record["views"],
        "steps": record["steps"],
        "count": len(result),
        "seconds": times,
        "total": end - start,
        "peak_mb": max(peak, record["peak_mb"]),
        "asset": digest(tmp / "scene.spz"),
        "size": (tmp / "scene.spz").stat().st_size,
        "prediction": digest(tmp / "prediction.npz"),
        "fit": stats,
        "code": {f: digest(Path(__file__).with_name(f)) for f in WORKER},
        "checkpoint": rgb_large.SHA,
        "revision": DROID,
        "weights": WEIGHT,
        "width": WIDTH,
    }
    (tmp / "times.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    tmp.rename(dst)
    print("COMPLETE", movie.stem, report["total"], report["size"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "da3", "sessions", "out"):
        cli.add_argument(key, type=Path)
    cli.add_argument("movies", type=Path, nargs="+")
    args = cli.parse_args()
    cv.setNumThreads(1)
    torch.set_float32_matmul_precision("high")
    net = rgb_large.load(args.da3)
    flow = fixed_flow.load(args.weights)
    for movie in args.movies:
        run(net, flow, movie, args.sessions / movie.stem, args.out)
