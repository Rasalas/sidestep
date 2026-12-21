"""Choose one whole camera/depth reconstruction by explaining consecutive RGB frames.

No test images, rays, room identity, IMU or calibration are available here. Count
all rays including the ones that project behind the camera or outside the image.
"""

import torch
import torch.nn.functional as F

from . import rgb_large, rgb_pipeline


@torch.no_grad()
def agreement(images, k, e, z):
    n, h, w, _ = images.shape
    if n < 2 or w % 4 or h % 4:
        raise ValueError("Expected multiple RGB frames and a 4x downsampling grid")
    shape = (h // 4, w // 4)
    colors = F.interpolate(images.permute(0, 3, 1, 2), size=shape, mode="area")
    depth = F.interpolate(z[:, None], size=shape, mode="bilinear", align_corners=False)
    y, x = torch.meshgrid(
        torch.arange(shape[0], device=e.device),
        torch.arange(shape[1], device=e.device),
        indexing="ij",
    )
    uv = (
        torch.stack([4 * x + 2, 4 * y + 2, torch.ones_like(x)], dim=-1)
        .to(e.dtype)
        .reshape(-1, 3)
    )
    p = k @ e[:, :3]
    rays = uv @ torch.linalg.inv(p[:, :, :3]).mT
    world = torch.linalg.inv(e)[:, None, :3, 3] + rays * depth.flatten(1)[..., None]
    refs = torch.cat((colors, depth), dim=1)

    def count(source, target):
        q = world[source] @ p[target, :, :3].mT + p[target, None, :, 3]
        d = q[..., 2]
        grid = 2 * q[..., :2] / d.clamp_min(1e-5)[..., None] / q.new_tensor([w, h]) - 1
        sample = F.grid_sample(refs[target], grid[:, None], align_corners=False)[
            :, :, 0
        ]
        overlap = (d > 0) & (grid.abs() <= 1).all(-1)
        geometry = overlap & ((sample[:, 3] - d).abs() <= 0.05 * d)
        color = (sample[:, :3] - colors[source].flatten(2)).abs().mean(1) <= 20 / 255
        return torch.stack(
            [mask.float().mean() for mask in (overlap, geometry, geometry & color)]
        )

    a, b = slice(None, -1), slice(1, None)
    values = ((count(a, b) + count(b, a)) / 2).tolist()
    return dict(zip(("overlap", "geometry", "both"), values, strict=True))


class Choice:
    def __init__(self, weights, large):
        self.vggt = rgb_pipeline.load(weights).cpu()
        self.large = rgb_large.load(large).cpu()

    def infer(self, unused, rgb, width):
        # The timer includes both host/device transfers for both models.
        first = rgb_large.infer(self.large.cuda(), rgb, 504)
        self.large.cpu()
        second = rgb_pipeline.infer(self.vggt.cuda(), rgb, 518)
        self.vggt.cpu()
        a, b = agreement(*first), agreement(*second)
        self.selection = {
            "large": a,
            "vggt": b,
            "models": [rgb_large.SHA, rgb_pipeline.SHA],
        }
        print("CHOICE", self.selection, flush=True)
        if a["both"] >= b["both"]:
            self.SHA = rgb_large.SHA
            return first
        self.SHA = rgb_pipeline.SHA
        return second
