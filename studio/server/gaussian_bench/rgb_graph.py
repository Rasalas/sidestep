"""Fit one scene from overlapping DA3 Large predictions of ordinary RGB movie frames."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F

from . import rgb_large
from .cloud import pack
from .motion_graph import candidates, common_units, constraints, layout, solve_poses
from .rgb_pipeline import decode
from .stereo_fit import train
from .stereo_scene import seed
from .stereo_views import H, W, digest

WORKER = (
    "motion_graph.py",
    "rgb_graph.py",
    "rgb_pipeline.py",
    "rgb_large.py",
    "stereo_fit.py",
    "stereo_scene.py",
    "surfel_fit.py",
    "stereo_views.py",
    "cloud.py",
)


def intermediate(movie, ids, anchors):
    times, groups = layout(ids)
    images = np.empty((len(times), H, W, 3), np.uint8)
    images[groups[0]] = anchors
    extra = np.flatnonzero(~np.isin(times, ids))
    if len(extra):
        capture = cv.VideoCapture(str(movie))
        try:
            j = 0
            for i in range(int(times[extra[-1]]) + 1):
                if not capture.grab():
                    raise ValueError("Movie truncated on second sampling")
                if i == times[extra[j]]:
                    ok, bgr = capture.retrieve()
                    if not ok:
                        raise ValueError("Unreadable intermediate frame")
                    images[extra[j]] = cv.resize(
                        cv.cvtColor(bgr, cv.COLOR_BGR2RGB),
                        (W, H),
                        interpolation=cv.INTER_AREA,
                    )
                    j += 1
        finally:
            capture.release()
    return images, times, groups


def edge_evidence(rgb, z, k, e, edges):
    """Fraction of jointly visible rays explaining the facing image and its depth."""
    h, w = 60, 80
    n = len(z)
    colors = F.adaptive_avg_pool2d(rgb.permute(0, 3, 1, 2), (h, w))
    d = F.interpolate(z[:, None], (h, w), mode="bilinear", align_corners=False)
    y, x = torch.meshgrid(
        torch.arange(h, device=e.device),
        torch.arange(w, device=e.device),
        indexing="ij",
    )
    uv = (
        torch.stack([8 * x + 4, 8 * y + 4, torch.ones_like(x)], -1)
        .reshape(-1, 3)
        .to(e.dtype)
    )
    projection = k @ e[:, :3]
    rays = uv @ torch.linalg.inv(projection[:, :, :3]).mT
    xyz = torch.linalg.inv(e)[:, None, :3, 3] + rays * d.reshape(n, -1, 1)
    source = torch.cat([colors, d], dim=1)
    i, j = (torch.as_tensor(v, device=e.device) for v in edges)
    values = []
    for a, b in zip(
        torch.cat([i, j]).split(96), torch.cat([j, i]).split(96), strict=True
    ):
        points = xyz[a] @ projection[b, :, :3].mT + projection[b, None, :, 3]
        depth = points[:, :, 2]
        grid = (
            2
            * points[:, :, :2]
            / depth.clamp_min(1e-6)[..., None]
            / uv.new_tensor([W, H])
            - 1
        )
        target = F.grid_sample(source[b], grid[:, None], align_corners=False)[:, :, 0]
        valid = (depth > 0) & (grid.abs() <= 1).all(-1)
        geometry = (target[:, 3] - depth).abs() <= 0.05 * depth
        photo = (target[:, :3] - colors[a].flatten(2)).abs().mean(1) <= 20 / 255
        values.append((valid & geometry & photo).float().mean(1))
    first, reverse = torch.cat(values).chunk(2)
    return torch.minimum(first, reverse), d[:, 0]


@torch.no_grad()
def reconstruct(net, movie, rgb, ids):
    images, times, groups = intermediate(movie, ids, rgb)
    anchor = groups[0]
    clips = []
    for i, group in enumerate(groups):
        views, k, e, z = rgb_large.infer(net, images[group], 504 if i == 0 else 392)
        pose = e.cpu().numpy()
        edges = candidates(pose)
        quality, d = edge_evidence(views, z, k, e, edges)
        clips.append((k, pose, z, edges, quality.cpu().numpy(), d.cpu().numpy()))
        print("clip", i, len(group), flush=True)
    factors = common_units(groups, [v[5] for v in clips])
    parts = [
        constraints(group, pose, factor, edges, quality)
        for group, (_, pose, _, edges, quality, _), factor in zip(
            groups, clips, factors, strict=True
        )
    ]
    poses = solve_poses(len(times), parts)
    k, original, z = clips[0][:3]
    e = torch.as_tensor(poses[anchor], device=k.device, dtype=k.dtype)
    # Compare depth predictions at exactly the same retained movie instants.
    # All are judged against the same solved poses and the same A neighbours.
    rgb = torch.as_tensor(rgb, device=k.device, dtype=k.dtype) / 255
    neighbours = candidates(poses[anchor])

    def support(depth):
        score, _ = edge_evidence(rgb, depth, k, e, neighbours)
        matrix = depth.new_zeros((len(e), len(e)))
        i, j = (torch.as_tensor(v, device=k.device) for v in neighbours)
        matrix[i, j] = matrix[j, i] = score
        return matrix.topk(3).values.mean(1)

    base_score = support(z)
    best_score = base_score.clone()
    best = z.clone()
    chosen = torch.zeros(len(z), device=k.device, dtype=torch.long)
    for i in range(1, len(clips)):
        _, dst, src = np.intersect1d(anchor, groups[i], return_indices=True)
        proposal = z.clone()
        proposal[dst] = F.interpolate(
            clips[i][2][src, None], z.shape[-2:], mode="bilinear", align_corners=False
        )[:, 0] * float(factors[i])
        score = support(proposal)
        eligible = torch.zeros_like(chosen, dtype=torch.bool)
        eligible[dst] = True
        take = eligible & (score > best_score)
        best_score = torch.where(take, score, best_score)
        best = torch.where(take[:, None, None], proposal, best)
        chosen = torch.where(take, i, chosen)
    trace = {
        "timeline": times,
        "anchor": anchor,
        "all_poses": poses,
        "initial": original,
        "factors": factors,
        "source": chosen.cpu().numpy(),
        "before": base_score.cpu().numpy(),
        "after": best_score.cpu().numpy(),
    }
    return rgb, k, e, best, trace


def process(net, video, output):
    output.mkdir(parents=True, exist_ok=False)
    sha = digest(video)
    torch.manual_seed(42)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    rgb, ids, n = decode(video, 80)
    decoded = perf_counter()
    images, k, e, z, trace = reconstruct(net, video, rgb, ids)
    torch.cuda.synchronize()
    predicted = perf_counter()
    points, trust = seed(images, k, e, z)
    torch.cuda.synchronize()
    seeded = perf_counter()
    peak = torch.cuda.max_memory_allocated() / 1e6
    print(
        "prediction",
        video.stem,
        len(trace["timeline"]),
        predicted - start,
        peak,
        flush=True,
    )
    timings = {
        "decode": decoded - start,
        "model": predicted - decoded,
        "seed": seeded - predicted,
    }

    def source(root, idx):
        batch = tuple(torch.cat([v, v]) for v in (images, k, e, z, trust))
        return (
            {"seconds": timings, "count": len(points), "points": "DA3 Large graph"},
            points,
            *batch,
        )

    train(output, "rgb", "anchored", source=source)
    folder = output / "anchored1200"
    record = json.loads((folder / "rgb.json").read_text())
    if (
        record["views"] != 160
        or record["steps"] != 1200
        or digest(folder / "rgb.npy") != record["points"]
    ):
        raise ValueError("Incomplete fit")
    result = np.load(folder / "rgb.npy")
    pack(result, output / "scene.spz")
    packed = perf_counter()
    np.savez(
        output / "prediction.npz",
        ids=ids,
        frames=n,
        k=k.cpu().numpy(),
        e=e.cpu().numpy(),
        width=504,
        sha=sha,
        **trace,
    )
    # Count intermediate writes and rereading the point file as well.
    seconds = {
        **timings,
        "fit": record["seconds"]["fit"],
        "export": packed - seeded - record["seconds"]["fit"],
    }
    info = {
        "seconds": seconds,
        "total": packed - start,
        "count": len(result),
        "movie": sha,
        "decoded": n,
        "used": 80,
        "input_count": len(trace["timeline"]),
        "slots": 160,
        "width": 504,
        "checkpoint": rgb_large.SHA,
        "peak_mb": max(peak, record["peak_mb"]),
        "size": (output / "scene.spz").stat().st_size,
        "asset": digest(output / "scene.spz"),
        "prediction": digest(output / "prediction.npz"),
        "code": {f: digest(Path(__file__).with_name(f)) for f in WORKER},
        "wall": perf_counter() - start,
    }
    partial = output / "times.partial"
    partial.write_text(json.dumps(info, indent=2, allow_nan=False))
    partial.replace(output / "times.json")
    print(video.stem, seconds, info["total"], info["size"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("movies", type=Path, nargs="+")
    args = cli.parse_args()
    cv.setNumThreads(1)
    torch.set_float32_matmul_precision("high")
    network = rgb_large.load(args.weights)
    for movie in args.movies:
        process(network, movie, args.output / movie.stem)
