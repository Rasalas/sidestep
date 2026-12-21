"""Run DepthSplat's pretrained multiview depth model on calibrated A triplets only.

Standalone GPU worker. Needs the pinned unimatch and dinov2 source trees on PYTHONPATH.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

WEIGHTS = "65a892c5be940563aed5b44c3e667260df45bc0f2be71634a67761b3acaba9ae"
W, H = 640, 480


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def read(root, idx):
    manifest = json.loads((root / "free-sha256.json").read_text())[idx]
    folder = root / "free-training" / idx / "dataset"

    def verified(name):
        p = folder / name
        if digest(p) != manifest[name]:
            raise ValueError(f"Different input {name}")
        return p

    cameras = verified("sparse/0/cameras.txt").read_text().splitlines()
    poses = verified("sparse/0/images.txt").read_text().splitlines()[::2]
    k = np.tile(np.eye(3), (160, 1, 1))
    e = np.tile(np.eye(4), (160, 1, 1))
    rgb = []
    if len(cameras) != 160:
        raise ValueError("Requires 160 A cameras")
    for i, (lens, pose) in enumerate(zip(cameras, poses, strict=True)):
        n, kind, w, h, fx, fy, cx, cy = lens.split()
        pic, *vals, cam, name = pose.split()
        if (n, kind, w, h, pic, cam, name) != (
            str(i + 1),
            "PINHOLE",
            "640",
            "480",
            str(i + 1),
            str(i + 1),
            f"{i + 1:04d}.jpg",
        ):
            raise ValueError("Camera order")
        e[i, :3, :3] = Rotation.from_quat(
            np.roll(np.asarray(vals[:4], float), -1)
        ).as_matrix()
        e[i, :3, 3] = np.asarray(vals[4:], float)
        k[i, 0, 0], k[i, 1, 1], k[i, 0, 2], k[i, 1, 2] = map(float, (fx, fy, cx, cy))
        rgb.append(
            cv.cvtColor(cv.imread(str(verified("images/" + name))), cv.COLOR_BGR2RGB)
        )
    if np.shape(rgb) != (160, H, W, 3):
        raise ValueError("Expected 160 VGA images")
    return np.stack(rgb), k, e


def turn_cameras(k, e, turns):
    """Match torch.rot90 with half-pixel camera centres. Z remains unchanged."""
    k, e = k.copy(), e.copy()
    w, h = W, H
    for _ in range(turns % 4):
        k[:, 0, 0], k[:, 1, 1] = k[:, 1, 1].copy(), k[:, 0, 0].copy()
        k[:, 0, 2], k[:, 1, 2] = k[:, 1, 2].copy(), w - k[:, 0, 2].copy()
        e[:, 0], e[:, 1] = e[:, 1].copy(), -e[:, 0].copy()
        w, h = h, w
    k[:, 0] /= w
    k[:, 1] /= h
    return k, np.linalg.inv(e)


def triplets(e):
    """Two distinct support views, preferring baselines on opposite sides."""
    if len(e) < 3:
        raise ValueError("Need three views")
    xyz = np.linalg.inv(e)[:, :3, 3]
    ray = e[:, 2, :3]
    delta = xyz[None] - xyz[:, None]
    along = (delta * ray[:, None]).sum(-1)
    lateral = delta - along[:, :, None] * ray[:, None]
    base = np.linalg.norm(lateral, axis=-1)
    angle = np.arccos(np.clip(ray @ ray.T, -1, 1))
    cost = (
        angle * 1.6
        + np.abs(along) * 0.45
        + np.abs(base - 0.18)
        + 0.027 / (base + 0.012)
    )
    np.fill_diagonal(cost, np.inf)
    first = cost.argmin(1)
    i = np.arange(len(e))
    cost[i, first] = np.inf
    separation = np.linalg.norm(lateral - lateral[i, first][:, None], axis=-1)
    second = (cost + 0.025 / (separation + 0.015)).argmin(1)
    return np.column_stack((i, first, second))


def load(weights):
    from dinov2.hub.backbones import dinov2_vitb14
    from unimatch.mv_unimatch import MultiViewUniMatch

    if digest(weights) != WEIGHTS:
        raise ValueError("Unexpected DepthSplat checkpoint")

    def backbone(repo, name):
        if (repo, name) != ("facebookresearch/dinov2", "dinov2_vitb14"):
            raise ValueError("Unexpected backbone")
        return dinov2_vitb14(pretrained=False)

    # This checkpoint includes the backbone. Never fetch unpinned code from torch.hub.
    with patch("torch.hub.load", backbone):
        model = MultiViewUniMatch(
            num_scales=2,
            upsample_factor=4,
            lowest_feature_resolution=8,
            vit_type="vitb",
        )
    model.load_state_dict(
        torch.load(weights, map_location="cpu", weights_only=True)["model"], strict=True
    )
    return model.eval().cuda()


@torch.inference_mode()
def predict(net, rgb, k, e):
    x, y = e[:, :2, 2].mean(0)
    turns = int(np.argmax([-y, x, y, -x])) if np.hypot(x, y) > 0.4 else 0
    intr, poses = turn_cameras(k, e, turns)
    samples = triplets(e)
    colors = torch.as_tensor(rgb, device="cuda").permute(0, 3, 1, 2).float() / 255
    colors = F.interpolate(
        torch.rot90(colors, turns, (-2, -1)),
        scale_factor=0.8,
        mode="bilinear",
        align_corners=False,
    )

    def tensor(v):
        return torch.as_tensor(v, dtype=torch.float32, device="cuda")

    intr, poses = tensor(intr), tensor(poses)
    far, near = tensor(np.full((1, 3), 1 / 12)), tensor(np.full((1, 3), 1 / 0.4))
    depths = []
    for ids in torch.as_tensor(samples, device="cuda"):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = net(
                colors[ids][None],
                attn_splits_list=[2],
                min_depth=far,
                max_depth=near,
                intrinsics=intr[ids][None],
                extrinsics=poses[ids][None],
                nn_matrix=None,
            )
        depths.append(out["depth_preds"][-1][0, 0].float().clone())
        del out
    z = torch.rot90(torch.stack(depths), -turns, (-2, -1)).contiguous().cpu().numpy()
    if z.shape != (160, 384, 512) or not np.isfinite(z).all() or z.min() <= 0:
        raise ValueError("Invalid depth")
    return z, turns, samples


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("weights", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    cv.setNumThreads(1)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    model = load(args.weights)
    idxs = sorted(json.loads((args.root / "free-sha256.json").read_text()))
    if len(idxs) != 5:
        raise ValueError("Expected five rooms")
    for idx in idxs:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        z, turns, samples = predict(model, *read(args.root, idx))
        secs = perf_counter() - start
        args.dest.mkdir(exist_ok=True, parents=True)
        path = args.dest / (idx + ".npy")
        np.save(path, z)
        report = {
            "id": idx,
            "seconds": secs,
            "turns": turns,
            "depth": digest(path),
            "indices": samples.tolist(),
            "code": digest(Path(__file__)),
            "manifest": digest(args.root / "free-sha256.json"),
            "peak_mb": torch.cuda.max_memory_allocated() / 1e6,
        }
        (args.dest / (idx + ".json")).write_text(json.dumps(report))
        print(
            idx,
            turns,
            round(secs, 2),
            np.percentile(z, [5, 50, 95]),
            round(report["peak_mb"]),
        )
