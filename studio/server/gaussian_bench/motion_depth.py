"""Learn a scene-local depth correction from motion, without metric reference data."""

import numpy as np
import torch
import torch.nn.functional as F

from .stereo_views import H, W


def crossing(key_e, disp):
    """Travel per keyframe in units of the median visible depth at departure."""
    centres = np.linalg.inv(key_e.astype(float))[:, :3, 3]
    stride = np.linalg.norm(np.diff(centres, axis=0), axis=-1)
    return stride * np.median(disp[:-1], axis=(1, 2))


def resize(t, shape):
    return F.interpolate(t[:, None], shape, mode="bilinear", align_corners=False)[:, 0]


@torch.no_grad()
def observations(maps, units, k, e):
    """Reproject five nearby motion keyframes per target, with a separate z-buffer each."""

    def tensor(a):
        return torch.as_tensor(a, device=k.device, dtype=k.dtype)

    disp = tensor(maps["dense"])
    strength = tensor(maps["strength"])
    keys, ids = tensor(maps["keys"]), tensor(maps["ids"])
    support = (ids[:, None] - keys).abs().topk(5, largest=False).indices
    v = tensor(maps["key_e"]).clone()
    v[:, :3, 3] *= units
    h, w = disp.shape[1:]
    src = tensor(maps["k"]).clone()
    src[0] *= w / W
    src[1] *= h / H
    y, x = torch.meshgrid(
        torch.arange(h, device=k.device),
        torch.arange(w, device=k.device),
        indexing="ij",
    )
    uv = torch.stack((x + 0.5, y + 0.5, torch.ones_like(x)), dim=-1).reshape(-1, 3)
    ray = uv @ torch.linalg.inv(src).T
    # Keep measured detail when the learned upsampler extrapolates zero at borders.
    fallback = resize(tensor(maps["disp"]), (h, w))
    z = units / torch.where(disp > 0, disp, fallback)
    info = resize(strength, (h, w)).square()
    confidence = info / (info + 20**2)
    oh, ow = H // 4, W // 4
    dest = k.clone()
    dest[:, :2] /= 4
    rel = e[:, None] @ torch.linalg.inv(v)[support]
    out = []
    for j in range(support.shape[1]):
        ix = support[:, j]
        p = dest @ rel[:, j, :3]
        uvz = (ray @ p[:, :, :3].mT) * z[ix].flatten(1)[..., None] + p[:, None, :, 3]
        u, r, d = uvz.unbind(-1)
        x = (u / d.clamp_min(1e-6)).floor().long()
        y = (r / d.clamp_min(1e-6)).floor().long()
        valid = (x >= 0) & (x < ow) & (y >= 0) & (y < oh) & (d > 0.03) & (d < 100)
        idx = (y * ow + x).clamp(0, oh * ow - 1)
        nearest = d.new_full((len(k), oh * ow), torch.inf)
        nearest.scatter_reduce_(1, idx, torch.where(valid, d, torch.inf), reduce="amin")
        accepted = valid & (d <= nearest.gather(1, idx) * 1.02)
        strength_map = torch.zeros_like(nearest)
        strength_map.scatter_reduce_(
            1, idx, confidence[ix].flatten(1) * accepted, reduce="amax"
        )
        out.append(torch.stack((nearest.nan_to_num(posinf=1), strength_map)))
    return torch.stack(out, 2).reshape(2, len(k), -1, oh, ow).unbind(0)


def learn(depth, target, weights, steps=96):
    """Robust log-depth fit with shared scene, view and local degrees of freedom."""
    n, _, h, w = target.shape
    if weights.shape != target.shape or len(depth) != n or (weights < 0).any():
        raise ValueError("Invalid motion observation grid")
    prior = resize(depth, (h, w))
    delta = (target / prior[:, None]).log().detach()
    # Initialise the global scale on informative rays only. Keep the prior
    # on a rotation-only sequence with no useful parallax.
    data = delta[weights > 0.5]
    start = data.median() if data.numel() else depth.new_zeros(())
    bias = torch.nn.Parameter(start.clone())
    views = torch.nn.Parameter(depth.new_zeros(n, 1, 1))
    field = torch.nn.Parameter(depth.new_zeros(n, 12, 16))
    opt = torch.optim.Adam([bias, views, field], lr=0.024)
    residual = weights.detach()
    for i in range(steps):
        opt.param_groups[0]["lr"] = 0.024 * 0.05 ** (i / steps)
        opt.zero_grad(set_to_none=True)
        correction = bias + views + resize(field, (h, w))
        error = correction[:, None] - delta
        loss = (residual * (error.square() + 0.02**2).sqrt()).mean()
        smooth = sum(field.diff(dim=d).square().mean() for d in (1, 2))
        cost = (
            loss
            + 0.18 * smooth
            + 0.08 * field.square().mean()
            + 0.04 * views.square().mean()
        )
        cost.backward()
        opt.step()
    with torch.no_grad():
        final = bias + views + resize(field, depth.shape[1:])
        pred = depth * final.exp()
        if not torch.isfinite(pred).all() or pred.min() <= 0:
            raise ValueError("Invalid fitted depth")
        stats = {
            "scale": float(bias.exp()),
            "correction": float(final.abs().mean()),
            "observed": float((weights.amax(1) > 0.5).float().mean()),
            "agreement_before": agreement(prior, target, weights),
            "agreement_after": agreement(resize(pred, (h, w)), target, weights),
        }
        return pred, stats


def agreement(z, target, weight):
    error = (z[:, None] / target - 1).abs()
    return float((weight * (error <= 0.05)).sum() / weight.sum().clamp_min(1e-6))
