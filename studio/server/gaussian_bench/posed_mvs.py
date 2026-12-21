"""Direct five-view DepthSplat depth from A images and recorded A cameras.

No depth prior, optical flow, pose correction or cross-view depth fitting.
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F

from .capture_pair import decode
from .extra_rgb import read_frames
from .fixed_capture import additional
from .stereo_views import WEIGHTS, digest, load, turn_cameras

SOURCE = "2dad25a7b9ba7c5537aba08463ef88d8511a06be"
DINO = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
VIEWS = 5
RASTER = (384, 512)
GATE = ("47430038", "45663113", "42897501")


def groups(e):
    """Cover every A image once as a target. Reuse other outputs of good groups."""
    n = len(e)
    if n < VIEWS:
        raise ValueError("Too few views")
    xyz = np.linalg.inv(e)[:, :3, 3]
    rays = e[:, 2, :3]
    delta = xyz[None] - xyz[:, None]
    along = (delta * rays[:, None]).sum(-1)
    lateral = delta - along[:, :, None] * rays[:, None]
    baseline = np.linalg.norm(lateral, axis=-1)
    theta = np.arccos(np.clip(rays @ rays.T, -1, 1))
    # Prefer overlap and a sideways component. Only use recorded cameras.
    quality = np.exp(
        -theta * 2.7 - abs(along) * 1.1 - abs(baseline - 0.25) * 1.65
    ) * np.minimum(baseline / 0.17, 1)
    np.fill_diagonal(quality, 0)
    rank = quality.copy()
    ii = np.arange(n)
    rank[ii, ii] = -1
    picks = [ii]
    for _ in range(VIEWS - 1):
        chosen = rank.argmax(1)
        picks.append(chosen)
        sep = np.linalg.norm(lateral - lateral[ii, chosen][:, None], axis=-1)
        rank *= 0.52 + 0.48 * np.minimum(sep / 0.25, 1)
        rank[ii, chosen] = -1
    proposals = np.stack(picks, 1)
    # Select overlapping groups. A reused view needs comparable support to
    # what it would get with its own four best partners.
    strength = quality[proposals[:, :, None], proposals[:, None, :]].sum(2)
    relative = strength / strength[:, 0][proposals].clip(min=1e-6)
    allowed = relative >= 0.77
    allowed[:, 0] = True
    pending = np.ones(n, bool)
    result = []
    owner = np.full(n, -1)
    while pending.any():
        weight = (1 + 0.2 * relative.clip(max=1)) * allowed * pending[proposals]
        j = weight.sum(1).argmax()
        use = proposals[j, weight[j] > 0]
        if not len(use):
            raise RuntimeError("No camera group available")
        owner[use] = len(result)
        pending[use] = False
        result.append(proposals[j])
    return np.stack(result), owner


def warp(images, src, dst):
    """Resample between calibrated rasters with the same optical centre and rotation."""
    _, _, h, w = images.shape
    y, x = torch.meshgrid(
        torch.arange(h, device=images.device),
        torch.arange(w, device=images.device),
        indexing="ij",
    )
    uv = torch.stack(((x + 0.5) / w, (y + 0.5) / h, torch.ones_like(x)), dim=-1).to(src)
    q = uv.view(1, -1, 3) @ (src @ torch.linalg.inv(dst)).mT
    grid = (q[..., :2] / q[..., 2:]).view(-1, h, w, 2)
    return F.grid_sample(
        images,
        grid * 2 - 1,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )


def input_frames(movie, session):
    meta = json.loads((session / "frames.json").read_text())
    valid = np.array(meta["valid"], dtype=int)
    first, slots = decode(movie, valid, meta["count"])
    more = additional(valid, slots)
    photos = read_frames(movie, valid[more])
    ix = np.r_[slots, more]
    with np.load(session / "cameras.npz") as f:
        if (
            set(f.files) != {"ids", "e", "k"}
            or not np.array_equal(f["ids"], valid)
            or len(np.unique(ix)) != 160
        ):
            raise ValueError("Different capture")
        return np.concatenate([first, photos]), f["k"][ix], f["e"][ix], valid[ix]


@torch.inference_mode()
def predict(net, rgb, k, e):
    sample, owner = groups(e)
    x, y = e[:, :2, 2].mean(0)
    turns = int(np.argmax([-y, x, y, -x])) if np.hypot(x, y) > 0.4 else 0
    intr, poses = turn_cameras(k, e, turns)
    device = "cuda"
    images = torch.as_tensor(rgb, device=device).permute(0, 3, 1, 2).float() / 255
    colors = torch.rot90(
        F.interpolate(images, size=RASTER, mode="area"), turns, (-2, -1)
    )
    intr, poses = [
        torch.as_tensor(m, dtype=torch.float32, device=device) for m in (intr, poses)
    ]
    # In this implementation the depth sweep uses one lens for source and
    # target. Correct autofocus changes explicitly and restore each original lens.
    common = intr.median(0).values.expand_as(intr).contiguous()
    colors = warp(colors, intr, common)
    result = torch.empty_like(colors[:, 0])
    far = intr.new_full((1, VIEWS), 1 / 12)
    near = intr.new_full((1, VIEWS), 1 / 0.4)
    for i, subset in enumerate(sample):
        idx = torch.as_tensor(subset, device=device)
        output = net(
            colors[idx][None],
            attn_splits_list=[2],
            min_depth=far,
            max_depth=near,
            intrinsics=common[idx][None],
            extrinsics=poses[idx][None],
            nn_matrix=None,
        )
        use = torch.as_tensor(np.where(owner[subset] == i)[0], device=device)
        result[idx[use]] = output["depth_preds"][-1][0, use]
        del output
    z = torch.rot90(
        warp(result[:, None], common, intr)[:, 0], -turns, (-2, -1)
    ).contiguous()
    if z.shape != (len(rgb), *RASTER) or not torch.isfinite(z).all() or z.min() <= 0:
        raise ValueError("Bad predicted depths")
    return z, sample, owner, turns


def run(net, movie, sessions, out):
    a = movie.stem
    dst = out / a
    session = sessions / a
    if dst.exists():
        raise FileExistsError(dst)
    movie_sha = digest(movie)
    if json.loads((session / "frames.json").read_text())["movie"] != movie_sha:
        raise ValueError("Unexpected video")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = perf_counter()
    rgb, k, e, ids = input_frames(movie, session)
    decoded = perf_counter()
    z, sample, owner, turns = predict(net, rgb, k, e)
    torch.cuda.synchronize()
    end = perf_counter()
    with TemporaryDirectory(dir=out, prefix=".work-") as tmp:
        path = Path(tmp) / "mvs.npz"
        np.savez(
            path, depth=z.cpu().numpy(), k=k, e=e, ids=ids, groups=sample, owner=owner
        )
        info = {
            "A": a,
            "movie": movie_sha,
            "capture": digest(session / "cameras.npz"),
            "pixels": hashlib.sha256(rgb[:80]).hexdigest(),
            "extra_pixels": hashlib.sha256(rgb[80:]).hexdigest(),
            "code": {
                f: digest(Path(__file__).with_name(f))
                for f in (
                    "posed_mvs.py",
                    "stereo_views.py",
                    "fixed_capture.py",
                    "extra_rgb.py",
                    "capture_pair.py",
                    "rgb_pipeline.py",
                )
            },
            "prediction": digest(path),
            "checkpoint": WEIGHTS,
            "revision": SOURCE,
            "dino": DINO,
            "turns": turns,
            "groups": len(sample),
            "decode": decoded - start,
            "model": end - decoded,
            "seconds": end - start,
            "peak_mb": torch.cuda.max_memory_allocated() / 1e6,
        }
        (path.parent / "run.json").write_text(
            json.dumps(info, indent=2, allow_nan=False)
        )
        path.parent.rename(dst)
        print(a, len(sample), turns, info["seconds"], info["peak_mb"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "src", "out"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cv.setNumThreads(1)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    model = load(args.weights)
    for a in GATE:
        run(model, args.src / "movies" / (a + ".mp4"), args.src / "capture", args.out)
