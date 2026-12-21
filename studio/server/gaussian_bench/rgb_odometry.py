"""One Pi3X-VO pass over RGB, followed by the frozen 1,200-step Gaussian backend."""

import argparse
import json
import subprocess
from functools import partial
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F

from .cloud import save
from .rgb_graph import intermediate
from .rgb_pipeline import decode
from .stereo_fit import train
from .stereo_scene import seed
from .stereo_views import H, W, digest

REVISION = "a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99"
WEIGHTS = "69972d6e1c4492cb4d737a84fe940e357087d81c52f5c9b7c160b49c1f41669a"
SIZE = (336, 448)
CHUNK, OVERLAP = 64, 16
FILES = (
    "rgb_odometry.py",
    "rgb_graph.py",
    "motion_graph.py",
    "rgb_pipeline.py",
    "rgb_large.py",
    "stereo_fit.py",
    "stereo_scene.py",
    "surfel_fit.py",
    "stereo_views.py",
    "cloud.py",
)


def load(weights):
    from pi3.models.pi3x import Pi3X
    from pi3.pipe import pi3x_vo
    from safetensors.torch import load_file

    repo = Path(pi3x_vo.__file__).resolve().parents[2]
    version = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if version != REVISION or digest(weights) != WEIGHTS:
        raise ValueError("Unexpected Pi3X source or weights")
    subprocess.run(
        ["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", "pi3"], check=True
    )
    net = Pi3X()
    net.load_state_dict(load_file(weights), strict=True)
    # Only the per-image convolutions are batched more narrowly. All 64
    # frames still attend to each other in the sequence encoder.
    net._chunked_conv_head = partial(net._chunked_conv_head, chunk_size=8)
    return pi3x_vo.Pi3XVO(net.eval().cuda())


def unscale(c2w):
    # The upstream VO left-multiplies camera poses by a Sim(3), so later
    # rotations carry a scale. The points and centres are already in world units.
    r = c2w[:, :3, :3].double()
    if not torch.isfinite(c2w).all() or (torch.linalg.det(r) <= 0).any():
        raise ValueError("Invalid odometry orientation")
    scale = torch.linalg.det(r).pow(1 / 3)
    u, singular, vh = torch.linalg.svd(r / scale[:, None, None])
    # Project round-off back onto SO(3), rejecting shear and reflections.
    if (singular - 1).abs().max() > 0.01:
        raise ValueError("Invalid scaled camera basis")
    r = u @ vh
    e = torch.eye(4, device=r.device, dtype=r.dtype).repeat(len(r), 1, 1)
    e[:, :3, :3] = r.mT
    e[:, :3, 3:4] = -r.mT @ c2w[:, :3, 3:4].double()
    return e.to(c2w), scale.to(c2w)


@torch.no_grad()
def infer(pipe, video, rgb, ids):
    from pi3.utils.geometry import recover_intrinsic_from_rays_d

    images, times, groups = intermediate(video, ids, rgb)
    anchor = groups[0]
    full = torch.as_tensor(images, device="cuda", dtype=torch.float32) / 255
    inputs = F.interpolate(
        full.permute(0, 3, 1, 2),
        size=SIZE,
        mode="bicubic",
        antialias=True,
        align_corners=False,
    ).clamp_(0, 1)
    out = pipe(
        imgs=inputs[None], chunk_size=CHUNK, overlap=OVERLAP, dtype=torch.bfloat16
    )
    e, scales = unscale(out["camera_poses"][0].float())
    if len(e) != len(times) or not torch.isfinite(e).all():
        raise ValueError("Missing odometry estimates")
    points = out["points"][0, anchor].float()
    pose = e[anchor]
    local = points.flatten(1, 2) @ pose[:, :3, :3].mT + pose[:, None, :3, 3]
    local = local.view_as(points)
    k = recover_intrinsic_from_rays_d(local)
    # The published lens fit indexes pixel centres from zero. Our renderer
    # samples the first centre at 0.5 in both dimensions.
    k[:, :2, 2] += 0.5
    k[:, 0] *= W / SIZE[1]
    k[:, 1] *= H / SIZE[0]
    z = local[..., 2].contiguous()
    if (
        not torch.isfinite(k).all()
        or not torch.isfinite(z).all()
        or z.min() <= 0
        or (k[:, [0, 1], [0, 1]] <= 0).any()
    ):
        raise ValueError("Invalid Pi3X geometry")
    factor = 2 / z.median()
    e[:, :3, 3] *= factor
    trace = {
        "timeline": times,
        "anchor": anchor,
        "all_poses": e.cpu().numpy(),
        "sim_scale": scales.cpu().numpy(),
    }
    return full[anchor], k, e[anchor], z * factor, trace


def process(pipe, video, output):
    sha = digest(video)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    rgb, ids, n = decode(video, 80)
    decoded = perf_counter()
    torch.set_float32_matmul_precision("highest")
    images, k, e, z, trace = infer(pipe, video, rgb, ids)
    torch.set_float32_matmul_precision("high")
    torch.cuda.synchronize()
    predicted = perf_counter()
    peak = torch.cuda.max_memory_allocated() / 1e6
    points, trust = seed(images, k, e, z)
    torch.cuda.synchronize()
    seeded = perf_counter()
    print(video.stem, "model", predicted - decoded, "peak MB", peak, flush=True)
    timing = {
        "decode": decoded - start,
        "model": predicted - decoded,
        "seed": seeded - predicted,
    }
    np.savez(
        output / "prediction.npz",
        ids=ids,
        frames=n,
        sha=sha,
        k=k.cpu().numpy(),
        e=e.cpu().numpy(),
        width=SIZE[1],
        **trace,
    )

    def source(root, idx):
        batch = tuple(torch.cat([v, v]) for v in (images, k, e, z, trust))
        return (
            {"seconds": timing, "count": len(points), "points": "Pi3X-VO"},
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
    save(output, result, dict(record["seconds"]), perf_counter())
    stats = json.loads((output / "times.json").read_text())
    stats["seconds"]["other"] = perf_counter() - start - stats["total"]
    stats["total"] = sum(stats["seconds"].values())
    stats.update(
        wall=perf_counter() - start,
        decoded=n,
        used=80,
        input_count=len(trace["timeline"]),
        slots=160,
        movie=sha,
        width=SIZE[1],
        peak_mb=max(peak, record["peak_mb"]),
        checkpoint=WEIGHTS,
        upstream=REVISION,
        chunk=CHUNK,
        overlap=OVERLAP,
        asset=digest(output / "scene.spz"),
        prediction=digest(output / "prediction.npz"),
        code={f: digest(Path(__file__).with_name(f)) for f in FILES},
    )
    (output / "times.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    print("complete", video.stem, stats["total"], stats["size"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("movies", type=Path, nargs="+")
    args = cli.parse_args()
    cv.setNumThreads(1)
    torch.set_float32_matmul_precision("high")
    pipe = load(args.weights)
    for movie in args.movies:
        stage = args.output / (".building-" + movie.stem)
        process(pipe, movie, stage)
        stage.rename(args.output / movie.stem)
