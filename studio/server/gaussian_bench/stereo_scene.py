"""Construct a fixed-budget 3DGS scene, plus multiview targets from A depth predictions."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

if __package__:
    from .stereo_views import H, W, digest, read
else:
    from stereo_views import H, W, digest, read

BUDGET = 425000


def metadata(root, idx):
    views = Path(__file__).with_name("stereo_views.py")
    report = json.loads((root / "maps" / (idx + ".json")).read_text())
    if (
        report["id"] != idx
        or report["manifest"] != digest(root / "free-sha256.json")
        or report["code"] != digest(views)
        or report["depth"] != digest(root / "maps" / (idx + ".npy"))
    ):
        raise ValueError("Different depth or input")
    return report


def matching_views(e, num=12):
    centre = torch.linalg.inv(e)[:, :3, 3]
    axes = e[:, 2, :3]
    cost = torch.cdist(centre, centre) + 1.2 * (1 - axes @ axes.T).clamp_min(0).sqrt()
    cost.fill_diagonal_(torch.inf)
    return cost.topk(num, largest=False).indices


def support(z, k, e, others):
    """Check all projections at once for each source rank, skipping behind-camera rays.

    Each source ray either agrees, contradicts because it sees farther, or
    abstains (out of image or occluded). The target distance remains an A estimate.
    """
    n, h, w = z.shape
    y, x = torch.meshgrid(
        torch.arange(h, device=z.device),
        torch.arange(w, device=z.device),
        indexing="ij",
    )
    uv = torch.stack([x + 0.5, y + 0.5, torch.ones_like(x)], -1).float().reshape(-1, 3)
    p = k @ e[:, :3]
    rays = uv @ torch.linalg.inv(p[:, :, :3]).mT
    xyz = torch.linalg.inv(e)[:, None, :3, 3] + rays * z.flatten(1)[..., None]
    agree = torch.zeros((n, h * w), device=z.device)
    free = torch.zeros_like(agree)
    for ids in others.T:
        q = xyz @ p[ids, :, :3].mT + p[ids, None, :, 3]
        u, v, d = q.unbind(-1)
        ix = (u / d.clamp_min(0.01)).floor().long()
        iy = (v / d.clamp_min(0.01)).floor().long()
        inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h) & (d > 0.01)
        other = z[ids].flatten(1).gather(1, (iy * w + ix).clamp(0, h * w - 1))
        err = d / other - 1
        agree += inside & (err.abs() < 0.04)
        free += inside & (err < -0.06)
    return xyz, agree, free


def seed(images, k, e, depth, budget=BUDGET):
    n = len(k)
    # A sub-grid gives about five candidates per exported Gaussian.
    h, w = H // 5, W // 5
    k = k.clone()
    k[:, :2] /= 5
    z = F.interpolate(depth[:, None], (h, w), mode="bilinear", align_corners=False)[
        :, 0
    ]
    xyz, agree, free = support(z, k, e, matching_views(e))
    trust = (1 + agree) / (2 + agree + free * 2)
    trust = trust * (0.35 + 0.65 * agree.clamp(max=2) / 2)
    # Favour confirmed points without spending the whole budget in overlapping views.
    weights = (trust.square() / (agree + 1).sqrt()).flatten()
    ids = torch.multinomial(weights, budget, replacement=False).sort().values
    which = ids // (h * w)
    rgb = images[:, 2::5, 2::5].reshape(-1, 3)[ids]
    radius = (
        z.flatten()[ids]
        * ((n * h * w / budget) ** 0.5)
        * 0.8
        / (agree.flatten()[ids] + 1).sqrt()
    )
    sigma = radius[:, None] / torch.stack((k[:, 0, 0], k[:, 1, 1]), 1)[which]
    scale = torch.cat((sigma, sigma.min(-1, keepdim=True).values * 0.26), 1)
    alpha = (0.32 + 0.54 * trust.flatten()[ids]).unsqueeze(1)
    q = Rotation.from_matrix(e[:, :3, :3].mT.cpu().numpy()).as_quat()
    quaternion = torch.as_tensor(np.roll(q, 1, axis=-1), device=k.device, dtype=k.dtype)
    points = torch.cat(
        [xyz.reshape(-1, 3)[ids], scale, rgb, alpha, quaternion[which]], 1
    )
    return points, trust.reshape(n, h, w)


def build(root, idx):
    src = metadata(root, idx)
    torch.manual_seed(42)
    torch.cuda.synchronize()
    start = perf_counter()
    rgb, k, e = read(root, idx)

    def gpu(data):
        return torch.as_tensor(data, device="cuda", dtype=torch.float32)

    images = gpu(rgb) / 255
    z = gpu(np.load(root / "maps" / (idx + ".npy")))
    params, weight = seed(images, gpu(k), gpu(e), z)
    points = params.cpu().numpy()
    trust = weight.cpu().numpy()
    secs = perf_counter() - start
    if not np.isfinite(points).all() or len(points) != BUDGET:
        raise ValueError("Bad seed")
    out = root / "stereo"
    out.mkdir(exist_ok=True)
    file = out / (idx + ".npy")
    np.save(file, points)
    np.save(out / (idx + "-trust.npy"), trust)
    record = {
        "id": idx,
        "seconds": {"depth": src["seconds"], "seed": secs},
        "points": digest(file),
        "trust": digest(out / (idx + "-trust.npy")),
        "builder": digest(Path(__file__)),
        "depth": src["depth"],
        "count": len(points),
    }
    (out / (idx + ".json")).write_text(json.dumps(record))
    print(idx, round(secs, 2), np.percentile(trust, [10, 50, 90]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    for idx in sorted(json.loads((args.root / "free-sha256.json").read_text())):
        build(args.root, idx)
