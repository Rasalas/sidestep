"""Keep the inverse depths and the observation information of the final DROID graph."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch

from . import rgb_large
from .stereo_views import H, W, digest
from .video_track import (
    DROID,
    FILES,
    TRACK_SIZE,
    WEIGHT,
    check_source,
    clock,
    extrinsics,
    lens_from_images,
    load_movie,
)

SOURCES = (*FILES, "motion_maps.py")


def information(uv, valid, jacobian, disparity, weight, target):
    """Gauss-Newton diagonal for log disparity, discounting bad flow residuals."""
    h, w = disparity.shape[-2:]
    x, y = uv.unbind(-1)
    inside = valid & (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    # DROID tracks at stride eight. One feature-grid cell is eight image pixels.
    slope = jacobian * disparity[..., None]
    residual = ((target - uv) * 8).square().sum(-1)
    energy = ((8 * slope).square() * weight).sum(-1)
    return torch.where(inside, energy / (1 + residual), 0.0)


@torch.no_grad()
def evidence(video, graph, n):
    from geom.projective_ops import projective_transform
    from lietorch import SE3

    strength = torch.zeros_like(video.disps[:n])
    for start in range(0, len(graph.ii), 64):
        block = slice(start, start + 64)
        i, j = graph.ii[block], graph.jj[block]
        uv, mask, (_, _, jac) = projective_transform(
            SE3(video.poses[None, :n]),
            video.disps[None, :n],
            video.intrinsics[None, :n],
            i,
            j,
            jacobian=True,
        )
        score = information(
            uv[0],
            mask[0, ..., 0].bool(),
            jac[0, ..., 0],
            video.disps[i],
            graph.weight[0, block],
            graph.target[0, block],
        )
        strength.index_add_(0, i, score)
    return strength.sqrt()


@torch.no_grad()
def solve(weights, images, ids, lens):
    from droid import Droid
    from factor_graph import FactorGraph
    from lietorch import SE3

    opt = SimpleNamespace(
        weights=str(weights),
        image_size=list(TRACK_SIZE),
        buffer=len(images) + 32,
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
    slam = Droid(opt)
    images = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
    h, w = TRACK_SIZE
    fx, fy, cx, cy = lens[[0, 1, 0, 1], [0, 1, 2, 2]]
    k = torch.tensor(
        [fx * w / W, fy * h / H, cx * w / W, cy * h / H], dtype=torch.float32
    )
    for i in range(len(images)):
        slam.track(i, images[i : i + 1], intrinsics=k)
    if not slam.frontend.is_initialized:
        raise ValueError("Insufficient motion to initialise SLAM")
    # Same 7+12 global updates as Droid.terminate. Retain the last graph for
    # its learned weights and convex upsampling. No longer discard the map.
    del slam.frontend
    torch.cuda.empty_cache()
    slam.backend(7)
    torch.cuda.empty_cache()
    v = slam.video
    n = v.counter.value
    v.normalize()
    graph = FactorGraph(
        v, slam.net.update, corr_impl="alt", max_factors=16 * n, upsample=True
    )
    graph.add_proximity_factors(
        rad=opt.backend_radius,
        nms=opt.backend_nms,
        thresh=opt.backend_thresh,
        beta=opt.beta,
    )
    graph.update_lowmem(steps=12)
    strength = evidence(v, graph, n)
    key_e = SE3(v.poses[:n]).matrix().cpu().numpy()
    maps = {
        "keys": v.tstamp[:n].cpu().numpy().astype(int),
        "key_e": key_e,
        "disp": v.disps[:n].cpu().numpy(),
        "strength": strength.cpu().numpy(),
        "dense": v.disps_up[:n].cpu().numpy(),
    }
    graph.clear_edges()
    del graph
    pose = slam.traj_filler((i, images[i : i + 1], k) for i in ids.tolist())
    maps["e"] = extrinsics(pose.inv().data.cpu().numpy())
    if (
        not all(np.isfinite(val).all() for val in maps.values())
        or maps["disp"].min() <= 0
    ):
        raise ValueError("Invalid tracking output")
    return maps


def run(net, movie, weights, out):
    dst = out / movie.stem
    if dst.exists():
        raise FileExistsError(dst)
    tmp = dst.with_name(".pending-" + movie.stem)
    tmp.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    rgb, ids, frames = load_movie(movie)
    k = lens_from_images(net, rgb)
    pre = clock()
    maps = solve(weights, frames, ids, k)
    solved = clock()
    np.savez(tmp / "motion.npz", ids=ids, k=k, **maps)
    saved = clock()
    rec = {
        "A": movie.stem,
        "movie": digest(movie),
        "pixels": hashlib.sha256(rgb).hexdigest(),
        "frames": len(frames),
        "keys": len(maps["keys"]),
        "track": saved - start,
        "seconds": [pre - start, solved - pre, saved - solved],
        "peak_mb": torch.cuda.max_memory_allocated() / 1e6,
        "checkpoint": rgb_large.SHA,
        "revision": DROID,
        "weights": WEIGHT,
        "maps": digest(tmp / "motion.npz"),
        "code": {f: digest(Path(__file__).with_name(f)) for f in SOURCES},
    }
    (tmp / "times.json").write_text(json.dumps(rec, indent=2, allow_nan=False))
    tmp.rename(dst)
    print(
        "MOTION",
        movie.stem,
        rec["keys"],
        round(rec["track"], 2),
        np.round(np.percentile(maps["strength"], [0, 10, 50, 90, 100]), 2),
        np.round(np.percentile(maps["dense"], [0, 50, 100]), 3),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "da3", "out"):
        cli.add_argument(key, type=Path)
    cli.add_argument("movies", type=Path, nargs="+")
    args = cli.parse_args()
    cv.setNumThreads(1)
    check_source(args.weights)
    net = rgb_large.load(args.da3)
    for movie in args.movies:
        run(net, movie, args.weights, args.out)
