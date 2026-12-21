"""Controlled A input orientation ablation on the unchanged Pi3X forward pass."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
import torch

from .posed_pi import GATE, digest, load, run


def gravity(e):
    x, y = e[:, :2, 2].mean(0)
    return int(np.argmax([-y, x, y, -x])) if np.hypot(x, y) > 0.4 else 0


def rotate_inputs(imgs, intrinsics, poses, turns):
    k = intrinsics.clone()
    h, w = imgs.shape[-2:]
    r = torch.eye(4, dtype=poses.dtype, device=poses.device)
    for _ in range(turns % 4):
        k[..., 0, 0], k[..., 1, 1] = k[..., 1, 1].clone(), k[..., 0, 0].clone()
        k[..., 0, 2], k[..., 1, 2] = k[..., 1, 2].clone(), w - k[..., 0, 2]
        r[0], r[1] = r[1].clone(), -r[0]
        w, h = h, w
    return torch.rot90(imgs, turns, (-2, -1)), k, r @ poses @ r.T


class Upright:
    def __init__(self, net, turns):
        self.net, self.turns = net, turns

    def __call__(self, imgs, intrinsics, poses, **kwargs):
        if not self.turns:
            return self.net(imgs=imgs, intrinsics=intrinsics, poses=poses, **kwargs)
        with torch.autocast("cuda", enabled=False):
            rgb, k, c = rotate_inputs(imgs, intrinsics, poses, self.turns)
        out = self.net(imgs=rgb, intrinsics=k, poses=c, **kwargs)
        # Only axial z, confidence and pairwise centre distances are consumed.
        for key in ("local_points", "conf"):
            out[key] = torch.rot90(out[key], -self.turns, (-3, -2))
        return out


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
        with np.load(args.src / "capture" / a / "cameras.npz") as f:
            turns = gravity(f["e"])
        print(a, turns, flush=True)
        with TemporaryDirectory(dir=args.out, prefix=".temp-") as tmp:
            run(Upright(model, turns), args.src, Path(tmp), a)
            file = Path(tmp) / a / "run.json"
            info = json.loads(file.read_text())
            info["turns"] = turns
            info["code"]["pi_upright.py"] = digest(Path(__file__))
            file.write_text(json.dumps(info, indent=2, allow_nan=False))
            file.parent.rename(args.out / a)
