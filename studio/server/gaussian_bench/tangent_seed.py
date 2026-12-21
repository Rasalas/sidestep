"""Cross-camera surface intersections and oriented Gaussian initialisation."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from .fixed_flow import pixels
from .motion_depth import resize
from .stereo_scene import BUDGET
from .stereo_views import H, W


def tangents(xyz, rays):
    """Estimate a tangent in each direction without crossing a depth step."""

    def derivative(axis):
        before = xyz - xyz.roll(1, axis)
        after = xyz.roll(-1, axis) - xyz
        a = before.square().sum(-1)
        b = after.square().sum(-1)
        # Exclude wrap-around samples even when their depth happens to agree.
        a.select(axis, 0).fill_(torch.inf)
        b.select(axis, -1).fill_(torch.inf)
        return torch.where((a < b)[..., None], before, after)

    n = F.normalize(torch.linalg.cross(derivative(2), derivative(1)), dim=-1)
    view = F.normalize(rays, dim=-1)
    cosine = (n * view).sum(-1)
    # A degenerate derivative gets a round footprint and no normal vote.
    valid = cosine > 0.2
    return torch.where(valid[..., None], n, view), valid


def fuse(z, k, e, views):
    """Estimate one surface per ray using intersections with visible local planes.

    A nearer observation can occlude the proposed patch, so it only abstains.
    A farther observation sees free space at the proposal. This lowers trust
    but is not a request to average the foreground with the background.
    """
    n, h, w = z.shape
    lens = k.clone()
    lens[:, 0] *= w / W
    lens[:, 1] *= h / H
    p = lens @ e[:, :3]
    screen = pixels(h, w, k)
    screen[..., :2] += 0.5
    ray = screen.reshape(1, -1, 3) @ torch.linalg.inv(p[:, :, :3]).mT
    center = torch.linalg.inv(e)[:, None, :3, 3]
    depth = z.flatten(1)
    xyz = center + ray * depth[..., None]
    normal, good = tangents(xyz.view(n, h, w, 3), ray.view(n, h, w, 3))
    normal = normal.flatten(1, 2)
    good = good.flatten(1)
    sum_w = torch.zeros_like(depth)
    update = torch.zeros_like(depth)
    free = torch.zeros_like(depth)
    for ids in views.T:
        q = xyz @ p[ids, :, :3].mT + p[ids, None, :, 3]
        u, v, d = q.unbind(-1)
        ix = (u / d.clamp_min(0.01)).floor().long()
        iy = (v / d.clamp_min(0.01)).floor().long()
        inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h) & (d > 0.01)
        other = ids[:, None] * (h * w) + (iy * w + ix).clamp(0, h * w - 1)
        obs = depth.reshape(-1)[other]
        residual = d / obs - 1
        free += inside & (residual < -0.06)
        m = normal.reshape(-1, 3)[other]
        point = xyz.reshape(-1, 3)[other]
        # n · (P + delta * ray - Q) = 0
        dot = (ray * m).sum(-1)
        offset = ((point - xyz) * m).sum(-1) / dot.clamp_min(0.2)
        similarity = (normal * m).sum(-1).clamp(0, 1)
        visible = (
            inside
            & good
            & good.reshape(-1)[other]
            & (dot > 0.2)
            & (residual.abs() < 0.08)
        )
        wgt = visible * similarity.square() / (1 + (offset / (0.03 * depth)).square())
        sum_w += wgt
        update += wgt * offset
    merged = depth + update / (1 + sum_w)
    trust = (1 + sum_w) / (2 + sum_w + 2 * free)
    return (
        merged.view_as(z),
        center + ray * merged[..., None],
        normal,
        ray,
        trust.view_as(z),
        sum_w,
        lens,
    )


def footprint(normal, ray):
    """Orthonormal axes. Expand a tilted patch along its foreshortened axis."""
    view = F.normalize(ray, dim=-1)
    transverse = torch.linalg.cross(normal, view)
    # Pick a stable tangent for frontoparallel rays.
    basis = F.one_hot(normal.abs().argmin(-1), num_classes=3).to(normal)
    fallback = torch.linalg.cross(normal, basis)
    t = F.normalize(
        torch.where(
            (transverse.square().sum(-1) < 1e-6)[:, None], fallback, transverse
        ),
        dim=-1,
    )
    s = torch.linalg.cross(normal, t)
    rotation = torch.stack((t, s, normal), -1)
    stretch = (normal * view).sum(-1).clamp(0.35, 1).reciprocal()
    return rotation, stretch


@torch.no_grad()
def seed(images, k, e, depth, views, budget=BUDGET):
    """Draw a bounded shared cloud. Each depth-bearing camera also supervises fitting."""
    n = len(k)
    h, w = H // 5, W // 5
    z = resize(depth, (h, w))
    fused, xyz, normal, ray, trust, count, lens = fuse(z, k, e, views)
    # A confirmed surface needs fewer seeds per individual camera. Use the
    # expected local sampling density also for the initial footprint.
    weights = (trust.flatten(1).square() / (1 + count).sqrt()).flatten()
    ids = torch.multinomial(weights, budget, replacement=False).sort().values
    which = ids // (h * w)
    axes, stretch = footprint(normal.reshape(-1, 3)[ids], ray.reshape(-1, 3)[ids])
    quat = Rotation.from_matrix(axes.cpu().numpy()).as_quat()
    quaternion = torch.as_tensor(
        np.roll(quat, 1, axis=-1), device=k.device, dtype=k.dtype
    )
    focal = (lens[which, 0, 0] * lens[which, 1, 1]).sqrt()
    density = budget * weights[ids] / weights.sum()
    radius = (
        0.8
        * fused.flatten()[ids]
        / (focal * (density * (1 + count.flatten()[ids])).clamp_min(0.08).sqrt())
    )
    scale = torch.stack((radius, radius * stretch, radius * 0.18), -1)
    rgb = images[:, 2::5, 2::5].reshape(-1, 3)[ids]
    alpha = (0.32 + 0.54 * trust.flatten()[ids])[:, None]
    points = torch.cat([xyz.reshape(-1, 3)[ids], scale, rgb, alpha, quaternion], 1)
    # Keep the original depth resolution. Transfer the sub-cell plane correction.
    target = depth * resize(fused / z, depth.shape[1:])
    if not torch.isfinite(points).all() or not (target > 0).all():
        raise ValueError("Invalid surface intersections")
    stats = {
        "views_seeded": int(which.unique().numel()),
        "extra_fraction": float((which >= n // 2).float().mean()),
        "support": float(count.mean()),
        "median_plane_shift": float((fused / z - 1).abs().median()),
    }
    return points, target, trust, stats
