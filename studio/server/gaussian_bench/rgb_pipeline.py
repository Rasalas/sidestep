"""Camera-free video to SPZ. Input to the CUDA worker is an ordinary RGB movie."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F

from .cloud import save
from .stereo_fit import train
from .stereo_scene import seed
from .stereo_views import H, W, digest

SHA = "f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e"


def select(thumbnails, count=160):
    """Mix elapsed time and RGB change. Preserve coverage during fast turns."""
    n = len(thumbnails)
    if n < count or count < 2:
        raise ValueError(f"Need at least {count} decoded frames")
    delta = np.abs(np.diff(np.asarray(thumbnails, dtype=float), axis=0)).mean(
        axis=(1, 2)
    )
    changes = np.clip(delta / max(delta.mean(), 1e-4), 0, 4)
    track = np.r_[0, np.cumsum(0.35 + 0.65 * changes)]
    # Keep one sample for each remaining target, even on a single abrupt cut.
    picks = np.searchsorted(track, np.linspace(0, track[-1], count))
    for j in range(1, len(picks)):
        picks[j] = np.clip(picks[j], picks[j - 1] + 1, n - count + j)
    return picks


def decode(video, count=160):
    cap = cv.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError("Could not open video")
    small = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            small.append(
                cv.cvtColor(
                    cv.resize(bgr, (48, 36), interpolation=cv.INTER_AREA),
                    cv.COLOR_BGR2GRAY,
                )
            )
    finally:
        cap.release()
    ids = select(small, count)
    cap = cv.VideoCapture(str(video))
    rgb = []
    try:
        for i in range(len(small)):
            if not cap.grab():
                raise ValueError("Truncated second pass")
            if i == ids[len(rgb)]:
                ok, bgr = cap.retrieve()
                if not ok:
                    raise ValueError("Failed to decode a selected frame")
                img = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
                rgb.append(cv.resize(img, (W, H), interpolation=cv.INTER_AREA))
                if len(rgb) == len(ids):
                    break
    finally:
        cap.release()
    return np.stack(rgb), ids, len(small)


def load(path):
    from safetensors.torch import load_model
    from vggt.models.vggt import VGGT

    if digest(path) != SHA:
        raise ValueError("Expected the pinned VGGT-1B checkpoint")
    model = VGGT()
    load_model(model, str(path), strict=True)
    return model.eval().cuda()


@torch.no_grad()
def infer(model, rgb, width):
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    size = (round(width * 3 / 4 / 14) * 14, width)
    images = torch.as_tensor(rgb, device="cuda", dtype=torch.float32) / 255
    inputs = F.interpolate(
        images.permute(0, 3, 1, 2),
        size=size,
        mode="bicubic" if width == 518 else "bilinear",
        align_corners=False,
        antialias=True,
    ).clamp_(0, 1)[None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tokens, start = model.aggregator(inputs)
    # VGGT predicts a shared coordinate frame for all retained images.
    tokens = [None if x is None else x.float() for x in tokens]
    enc = model.camera_head(tokens)[-1]
    pose, intr = pose_encoding_to_extri_intri(enc, size)
    z, _ = model.depth_head(
        tokens, images=inputs, patch_start_idx=start, frames_chunk_size=4
    )
    z = z[0, ..., 0].contiguous()
    e = torch.eye(4, device="cuda").repeat(len(z), 1, 1)
    e[:, :3] = pose[0]
    k = intr[0].clone()
    k[:, 0] *= W / size[1]
    k[:, 1] *= H / size[0]
    if (
        not all(torch.isfinite(t).all() for t in (z, e, k))
        or z.min() <= 0
        or (k[:, [0, 1], [0, 1]] <= 0).any()
    ):
        raise ValueError("Invalid predicted geometry")
    # Condition the splat learning rate in arbitrary scene units. The same
    # scaling is applied to cameras and geometry. No reference depth enters.
    factor = 2 / z.median()
    e[:, :3, 3] *= factor
    z = z * factor
    return images, k, e, z


def process(net, video, output, width, *, backend=None):
    movie = digest(video)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    rgb, ids, n = decode(video, 160 if width == 336 else 80)
    decoded = perf_counter()
    predict = infer if backend is None else backend.infer
    images, k, e, z = predict(net, rgb, width)
    if hasattr(backend, "selection"):
        width = 518 if backend.SHA == SHA else 504
    torch.cuda.synchronize()
    predicted = perf_counter()
    peak = torch.cuda.max_memory_allocated()
    print(
        video,
        "pose",
        round(predicted - decoded, 2),
        round(peak / 1e6),
        z.shape,
        flush=True,
    )
    points, trust = seed(images, k, e, z)
    torch.cuda.synchronize()
    seeded = perf_counter()
    timings = {
        "decode": decoded - start,
        "model": predicted - decoded,
        "seed": seeded - predicted,
    }
    # Camera outputs are separate from the distributable SPZ. No pose
    # sidecar, manifest, input depth, calibration or reference is opened.
    np.savez(
        output / "prediction.npz",
        ids=ids,
        frames=n,
        k=k.cpu().numpy(),
        e=e.cpu().numpy(),
        width=width,
        sha=movie,
    )

    def source(root, idx):
        # The frozen trainer shuffles eight passes of 160 slots. Use two
        # slots per view in the 80-view run to keep all 1,200 updates.
        batch = (images, k, e, z, trust)
        if len(images) == 80:
            batch = tuple(torch.cat([x, x]) for x in batch)
        return (
            {
                "seconds": timings,
                "count": len(points),
                "points": "VGGT"
                if backend is None or backend.SHA == SHA
                else "DA3 Large",
            },
            points,
            *batch,
        )

    train(output, "rgb", "anchored", source=source)
    folder = output / "anchored1200"
    record = json.loads((folder / "rgb.json").read_text())
    if (
        record["views"] != 160
        or len(record["history"]) == 0
        or digest(folder / "rgb.npy") != record["points"]
    ):
        raise ValueError("Incomplete optimisation")
    result = np.load(folder / "rgb.npy")
    save(output, result, dict(record["seconds"]), perf_counter())
    stats = json.loads((output / "times.json").read_text())
    scripts = [
        "rgb_pipeline.py",
        "stereo_fit.py",
        "stereo_scene.py",
        "surfel_fit.py",
        "cloud.py",
        "stereo_views.py",
    ]
    if backend is not None:
        scripts.append("rgb_large.py")
    if hasattr(backend, "selection"):
        scripts.append("rgb_choice.py")
        stats.update(selection=backend.selection)
    stats.update(
        wall=perf_counter() - start,
        decoded=n,
        used=len(ids),
        slots=record["views"],
        movie=movie,
        width=width,
        peak_mb=max(peak / 1e6, record["peak_mb"]),
        checkpoint=SHA if backend is None else backend.SHA,
        asset=digest(output / "scene.spz"),
        prediction=digest(output / "prediction.npz"),
        code={file: digest(Path(__file__).with_name(file)) for file in scripts},
    )
    (output / "times.json").write_text(json.dumps(stats, indent=2))


def main():
    from gsplat.cuda._backend import _C

    if _C is None:
        raise RuntimeError("CUDA gsplat unavailable")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("videos", nargs="+", type=Path)
    choice = cli.add_mutually_exclusive_group()
    choice.add_argument(
        "--choose",
        type=Path,
        metavar="LARGE_DIRECTORY",
        help="Compare the VGGT weights to DA3 Large from the same decoded frames",
    )
    choice.add_argument("--width", type=int, default=518, choices=(336, 518))
    choice.add_argument(
        "--large",
        action="store_true",
        help="Use DA3 Large from the weights directory at width 504",
    )
    opt = cli.parse_args()
    cv.setNumThreads(1)
    torch.set_float32_matmul_precision("high")
    backend = None
    if opt.large:
        from . import rgb_large as backend

        opt.width = 504
    if opt.choose:
        from .rgb_choice import Choice

        backend = Choice(opt.weights, opt.choose)
        net = None
    else:
        net = (load if backend is None else backend.load)(opt.weights)
    for video in opt.videos:
        process(net, video, opt.output / video.stem, opt.width, backend=backend)


if __name__ == "__main__":
    main()
