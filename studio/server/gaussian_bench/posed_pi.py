"""One calibrated Pi3X forward pass per A movie. No depth or external tracking."""

import argparse
import hashlib
import json
import subprocess
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F

from .posed_mvs import GATE, input_frames
from .stereo_views import digest

REVISION = "a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99"
WEIGHTS = "69972d6e1c4492cb4d737a84fe940e357087d81c52f5c9b7c160b49c1f41669a"
SIZE = (210, 280)
FILES = (
    "posed_pi.py",
    "posed_mvs.py",
    "stereo_views.py",
    "fixed_capture.py",
    "extra_rgb.py",
    "capture_pair.py",
    "rgb_pipeline.py",
)


def load(weights):
    from pi3.models import pi3x
    from safetensors.torch import load_file

    repo = Path(pi3x.__file__).resolve().parents[2]
    version = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if version != REVISION or digest(weights) != WEIGHTS:
        raise ValueError("Unexpected Pi3X source or weights")
    subprocess.run(
        ["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", "pi3"], check=True
    )
    net = pi3x.Pi3X()
    net.load_state_dict(load_file(str(weights)), strict=True)
    # Only the per-image upsampler is chunked. Attention spans the whole clip.
    net._chunked_conv_head = partial(net._chunked_conv_head, chunk_size=4)
    return net.eval().cuda()


def units(actual, predicted):
    """Metres per model unit. Prefer long baselines, independent of world axes."""
    if actual.shape != predicted.shape or actual.shape[1:] != (3,) or len(actual) < 2:
        raise ValueError("Invalid camera centres")
    i, j = np.triu_indices(len(actual), 1)
    a, b = (np.linalg.norm(c[i] - c[j], axis=-1) for c in (actual, predicted))
    if not (np.isfinite(a).all() and np.isfinite(b).all()) or np.max(a) < 0.02:
        raise ValueError("No reliable baseline")
    keep = (a >= np.median(a)) & (a > 0.01)
    if np.count_nonzero(b[keep] > 1e-8) <= keep.sum() / 2:
        raise ValueError("Collapsed estimated cameras")
    return float(np.median(a[keep] / np.maximum(b[keep], 1e-8)))


def ordered(k, e, ids):
    perm = np.argsort(ids)
    if not (np.diff(ids[perm]) > 0).all():
        raise ValueError("Nonunique cameras")
    c2w = e[perm[0]].astype(np.float64) @ np.linalg.inv(e[perm].astype(np.float64))
    lens = k[perm].copy()
    lens[:, 0] *= SIZE[1] / 640
    lens[:, 1] *= SIZE[0] / 480
    return perm, lens, c2w.astype(np.float32)


@torch.inference_mode()
def predict(net, rgb, k, e, ids):
    if rgb.shape != (160, 480, 640, 3):
        raise ValueError("Expected 160 VGA images")
    perm, lens, poses = ordered(k, e, ids)
    pixels = torch.as_tensor(rgb[perm], device="cuda").permute(0, 3, 1, 2)
    imgs = F.interpolate(pixels.float() / 255, size=SIZE, mode="area")
    valid = torch.ones((1, len(ids)), device="cuda", dtype=torch.bool)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(
            imgs=imgs[None],
            with_prior=True,
            intrinsics=torch.as_tensor(lens[None], device="cuda", dtype=torch.float32),
            poses=torch.as_tensor(poses[None], device="cuda"),
            mask_add_ray=valid,
            mask_add_pose=valid,
            mask_add_depth=~valid,
        )
    inv = np.argsort(perm)
    centres = out["camera_poses"][0, :, :3, 3].cpu().numpy()[inv]
    scale = units(np.linalg.inv(e.astype(np.float64))[:, :3, 3], centres)
    depth = out["local_points"][0, ..., 2].cpu().numpy()[inv]
    conf = out["conf"][0, ..., 0].cpu().numpy()[inv]
    if not (np.isfinite(depth).all() and depth.min() > 0 and np.isfinite(conf).all()):
        raise ValueError("Invalid model prediction")
    return depth * scale, centres, scale, conf


def run(net, src, out, a):
    dst = out / a
    if dst.exists():
        raise FileExistsError(dst)
    movie = src / "movies" / (a + ".mp4")
    session = src / "capture" / a
    movie_sha = digest(movie)
    if json.loads((session / "frames.json").read_text())["movie"] != movie_sha:
        raise ValueError("Unexpected video")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = perf_counter()
    rgb, k, e, ids = input_frames(movie, session)
    decoded = perf_counter()
    z, centres, scale, conf = predict(net, rgb, k, e, ids)
    torch.cuda.synchronize()
    end = perf_counter()
    with TemporaryDirectory(dir=out, prefix=".work-") as tmp:
        path = Path(tmp) / "pi.npz"
        np.savez(
            path,
            depth=z,
            centres=centres,
            conf=conf.astype(np.float16),
            ids=ids,
            k=k,
            e=e,
        )
        info = {
            "A": a,
            "movie": movie_sha,
            "capture": digest(session / "cameras.npz"),
            "pixels": hashlib.sha256(rgb[:80]).hexdigest(),
            "extra_pixels": hashlib.sha256(rgb[80:]).hexdigest(),
            "code": {f: digest(Path(__file__).with_name(f)) for f in FILES},
            "prediction": digest(path),
            "checkpoint": WEIGHTS,
            "revision": REVISION,
            "size": SIZE,
            "scale": scale,
            "decode": decoded - start,
            "model": end - decoded,
            "seconds": end - start,
            "peak_mb": torch.cuda.max_memory_allocated() / 1e6,
        }
        (path.parent / "run.json").write_text(
            json.dumps(info, indent=2, allow_nan=False)
        )
        path.parent.rename(dst)
        print(a, scale, info["seconds"], info["peak_mb"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "src", "out"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cv.setNumThreads(1)
    torch.manual_seed(42)
    model = load(args.weights)
    for a in GATE:
        run(model, args.src, args.out, a)
