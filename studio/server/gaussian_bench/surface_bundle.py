"""Learn one coupled set of depth corrections from A images and fixed A cameras."""

import argparse
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import torch
import torch.nn.functional as F

from . import fixed_capture, fixed_flow, rgb_large
from .motion_depth import agreement, resize

TAG = "surfaceBundle"
WORKER = (*fixed_capture.WORKER, "surface_bundle.py")


def graph(k, e, z, count=12):
    """Select overlapping anchor views. Keep nearby as well as translated views."""
    n, h, w = z.shape
    if count % 2 or n <= count:
        raise ValueError("Need distinct neighbours")
    rot, trans = fixed_flow.projection(k, e, n, h, w)
    grid = fixed_flow.pixels(h, w, k)
    grid[..., :2] += 0.5
    ids = fixed_flow.neighbors(rot, trans, grid, z.reciprocal(), count=count)
    src = torch.arange(n, device=k.device)[:, None]
    ray = torch.einsum("nmij,hwj->nmhwi", rot[src, ids], grid)
    return ids, ray, trans[src, ids, None, None, :]


def link(z, edges, roughness):
    """Warp differentiably in both cameras. Exclude boundaries and depth discontinuities."""
    ids, ray, shift = edges
    n, h, w = z.shape
    p = ray * z[:, None, :, :, None] + shift
    d = p[..., 2].clamp_min(1e-4)
    xy = p[..., :2] / d[..., None]
    grid = xy * xy.new_tensor([2 / w, 2 / h]) - 1
    inside = (
        (xy[..., 0] >= 0.5)
        & (xy[..., 0] <= w - 0.5)
        & (xy[..., 1] >= 0.5)
        & (xy[..., 1] <= h - 0.5)
        & (p[..., 2] > 1e-4)
    )
    stack = torch.stack((z.log(), roughness), dim=1)[ids.flatten()]
    linked = F.grid_sample(
        stack,
        grid.flatten(0, 1),
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    depth, edge = linked.view(n, -1, 2, h, w).unbind(2)
    weight = (inside * roughness[:, None] * edge.detach()).detach()
    return d.log() - depth, weight


def smoothness(logz):
    # Avoid differencing across a silhouette, even when depths happen to agree
    # at an interpolated location.
    local = F.max_pool2d(logz[:, None], 3, 1, 1) + F.max_pool2d(-logz[:, None], 3, 1, 1)
    return 1 / (1 + (local[:, 0] / 0.12).square())


def learn(depth, target, weights, k, e, steps=96):
    """Projective consistency plus triangulated observations and deformation energy.

    The raw estimate is a shape prior. A depth residual is shared across the
    views that see the same surface, not across unrelated image coordinates.
    No poses are estimated. The global component is learned in the recorded
    coordinate system, including for weakly textured surfaces.
    """
    n, _, h, w = target.shape
    if len(depth) != n or target.shape != weights.shape or len(k) != n or len(e) != n:
        raise ValueError("Mismatched A measurements")
    prior = resize(depth, (h, w)).detach()
    logz = prior.log()
    edges = graph(k, e, prior)
    quality = smoothness(logz)
    raw, valid = link(prior, edges, quality)
    # Independent agreement in other cameras makes an anchor locally rigid.
    support = (valid / (1 + (raw / 0.03).square())).sum(1)
    rigid = (support / (support + 2)).detach()
    delta = (target / prior[:, None]).log().detach()
    # Suppress single weak image pairs while preserving absolute triangulation.
    info = weights.detach().square()
    scene = torch.nn.Parameter(prior.new_zeros(()))
    views = torch.nn.Parameter(prior.new_zeros(n, 1, 1))
    field = torch.nn.Parameter(prior.new_zeros(n, 12, 16))
    opt = torch.optim.Adam([scene, views, field], lr=0.018)
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = 0.018 * 0.035 ** (i / steps)
        offset = scene + views + resize(field, (h, w))
        error = offset[:, None] - delta
        flow = (info * (error.square() + 0.02**2).sqrt()).sum() / info.sum().clamp_min(
            1
        )
        dist, valid = link((logz + offset).exp(), edges, quality)
        # Iteratively reweight visible surfaces. The stop-gradient keeps the
        # optimiser from reducing a loss merely by hiding a difficult match.
        width = 0.12 * 0.25 ** (i / steps)
        confidence = valid / (1 + (dist.detach() / width).square())
        align = (
            confidence * (dist.square() + 0.01**2).sqrt()
        ).sum() / confidence.sum().clamp_min(1)
        bend = sum(field.diff(dim=d).square().mean() for d in (1, 2))
        anchor = ((0.6 + 6 * rigid) * offset.square()).mean()
        loss = flow + 1.6 * align + anchor + 2 * bend + 1.5 * field.square().mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        final = scene + views + resize(field, depth.shape[1:])
        pred = depth * final.exp()
        if not (torch.isfinite(pred).all() and (pred > 0).all()):
            raise ValueError("Nonfinite surface solution")
        return pred, {
            "agreement_before": agreement(prior, target, weights),
            "agreement_after": agreement(resize(pred, (h, w)), target, weights),
            "rigid": float(rigid.mean()),
            "correction": float(final.abs().mean()),
            "bundle_loss": float(align),
            "views": int(n),
            "iterations": steps,
        }


def run(net, flow, movie, session, root):
    # Keep decoding, correspondences, seeding, optimisation, timing and SPZ
    # export identical to the comparison. Change only the depth solver.
    cameras = {}
    original = fixed_flow.measure

    def correspond(model, images, k, e, z):
        cameras.update(k=k[: len(z)], e=e[: len(z)])
        return original(model, images, k, e, z)

    def solve(z, target, weights):
        return learn(z, target, weights, **cameras)

    with (
        patch.object(fixed_capture, "TAG", TAG),
        patch.object(fixed_capture, "WORKER", WORKER),
        patch.object(fixed_flow, "measure", correspond),
        patch.object(fixed_capture, "shape_only", solve),
    ):
        fixed_capture.run(net, flow, movie, session, root)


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
