"""DROID image correspondences with immutable calibrated cameras. No camera solver."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .motion_depth import resize
from .stereo_views import H, W
from .video_track import check_source

SIZE = (384, 512)
NEIGHBORS = 8


def load(weights):
    from droid import Droid

    check_source(weights)
    holder = SimpleNamespace()
    Droid.load_weights(holder, str(weights))
    return holder.net


def projection(k, e, n, h, w):
    """For each anchor point, q(z) = H_ji @ pixel + b_ji / z in feature pixels."""
    lens = k.clone()
    lens[:, 0] *= w / W
    lens[:, 1] *= h / H
    rel = e[None, :, :3] @ torch.linalg.inv(e[:n])[:, None]
    p = lens[None] @ rel
    return p[..., :3] @ torch.linalg.inv(lens[:n])[:, None], p[..., 3]


def pixels(h, w, k):
    y, x = torch.meshgrid(
        torch.arange(h, device=k.device),
        torch.arange(w, device=k.device),
        indexing="ij",
    )
    return torch.stack((x, y, torch.ones_like(x)), dim=-1).to(k)


def project(base, shift, inv):
    xyz = base + shift * inv[:, None, :, :, None]
    d = xyz[..., 2:]
    coord = xyz[..., :2] / d.clamp_min(0.2)
    slope = (shift[..., :2] - coord * shift[..., 2:]) / d.clamp_min(0.2)
    h, w = inv.shape[-2:]
    inside = (
        (d > 0.2)
        & (coord[..., :1] >= 0)
        & (coord[..., :1] <= w - 1)
        & (coord[..., 1:] >= 0)
        & (coord[..., 1:] <= h - 1)
    )
    return coord, slope, inside


def neighbors(rot, trans, grid, inv, count=NEIGHBORS):
    """Score common image area and displacement due to translation only."""
    n = len(inv)
    sparse = grid[2::4, 2::4]
    base = torch.einsum("nmij,hwj->nmhwi", rot, sparse)
    disp = inv[:, 2::4, 2::4]
    delta = trans[:, :, None, None] * disp[:, None, :, :, None]
    p = base + delta
    uv = p[..., :2] / p[..., 2:].clamp_min(0.2)
    rot_only = base[..., :2] / base[..., 2:].clamp_min(0.2)
    h, w = inv.shape[-2:]
    valid = (
        (p[..., 2] > 0.2)
        & (base[..., 2] > 0.2)
        & (uv[..., 0] >= 0)
        & (uv[..., 0] < w)
        & (uv[..., 1] >= 0)
        & (uv[..., 1] < h)
    )
    shift = torch.linalg.vector_norm(uv - rot_only, dim=-1)
    # 6 cells ~48 px at matching resolution. Favour different directions
    # by taking both temporally close frames and wider-baseline views.
    wide = (valid * shift.clamp(max=6) / 6).mean((-1, -2))
    nearby = (
        valid / (1 + torch.linalg.vector_norm(uv - sparse[..., :2], dim=-1) / 4)
    ).mean((-1, -2))
    i = torch.arange(n, device=inv.device)
    nearby[i, i] = wide[i, i] = -1
    short = nearby.topk(count // 2, dim=1).indices
    wide.scatter_(1, short, -1)
    return torch.cat([short, wide.topk(count - count // 2, dim=1).indices], 1)


def solve_flow(inv, delta, slope, weight, valid):
    """One Gauss-Newton depth step and individual triangulations for the final fit."""
    slope = slope * inv[:, None, :, :, None]
    w = weight * valid
    hessian = (w * slope.square()).sum(-1)
    rhs = (w * slope * delta).sum(-1)
    step = rhs.sum(1) / (hessian.sum(1) + 0.01)
    updated = inv * (1 + step.clamp(-0.25, 0.25))
    single = rhs / hessian.clamp_min(1e-8)
    residual = ((delta - slope * single[..., None]) * 8).square().sum(-1)
    energy = 64 * hessian / (1 + residual)
    confidence = energy / (energy + 20**2) * (single.abs() < 0.5)
    targets = (inv[:, None] * (1 + single.clamp(-0.5, 0.5))).reciprocal()
    return updated, targets, confidence


@torch.no_grad()
def measure(net, images, k, e, z):
    from modules.corr import AltCorrBlock

    n = len(z)
    h, w = (s // 8 for s in SIZE)
    grid = pixels(h, w, k)
    inv = resize(z, (h, w)).reciprocal()
    mat, shift = projection(k, e, n, h, w)
    support = neighbors(mat, shift, grid, inv)
    x = F.interpolate(images.permute(0, 3, 1, 2), size=SIZE, mode="area")
    x = (x - x.new_tensor([0.485, 0.456, 0.406])[:, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225]
    )[:, None, None]
    with torch.autocast("cuda"):
        features = torch.cat([net.fnet(chunk[None]) for chunk in x.split(8)], dim=1)
    corr = AltCorrBlock(features.contiguous())
    out, confidence = [], []
    for start in range(0, n, 8):
        src = torch.arange(start, min(start + 8, n), device=k.device)
        ii = src.repeat_interleave(NEIGHBORS).contiguous()
        jj = support[src].flatten().contiguous()
        base = torch.einsum("bij,hwj->bhwi", mat[ii, jj], grid).view(
            len(src), NEIGHBORS, h, w, 3
        )
        vec = shift[ii, jj].view(len(src), NEIGHBORS, 1, 1, 3)
        with torch.autocast("cuda"):
            hidden, context = net.cnet(x[src][None]).split(128, dim=2)
            hidden = hidden.tanh().repeat_interleave(NEIGHBORS, dim=1)
            context = context.relu().repeat_interleave(NEIGHBORS, dim=1)
        disparity = inv[src]
        target = None
        for _ in range(12):
            uv, jac, valid = project(base, vec, disparity)
            if target is None:
                target = uv
            flow = (
                torch.cat([uv - grid[..., :2], target - uv], dim=-1)
                .view(1, -1, h, w, 4)
                .permute(0, 1, 4, 2, 3)
                .clamp(-64, 64)
            )
            with torch.autocast("cuda"):
                patch = corr(uv.reshape(1, -1, h, w, 2), ii, jj)
                hidden, delta, weight = net.update(hidden, context, patch, flow)
            delta = delta.float().reshape_as(uv)
            weight = weight.float().reshape_as(uv)
            target = uv + delta
            disparity, obs, strength = solve_flow(disparity, delta, jac, weight, valid)
        out.append(obs)
        confidence.append(strength)
    return torch.cat(out), torch.cat(confidence), support
