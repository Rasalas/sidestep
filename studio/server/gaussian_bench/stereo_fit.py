"""Train calibrated 3DGS on A with explicit, per-contributor depth targets from A.

No laser measurements, DA3 weights or B camera data. The RGB control uses exactly
the same initial points, rendering channels, update schedule and camera order.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from .stereo_scene import metadata
    from .stereo_views import H, W, digest, read
    from .surfel_fit import refine, ssim_loss
else:
    from stereo_scene import metadata
    from stereo_views import H, W, digest, read
    from surfel_fit import refine, ssim_loss

STEPS = 1200
RATES = {
    "means": 0.0005,
    "scales": 0.013,
    "quats": 0.009,
    "opacities": 0.068,
    "colors": 0.047,
}


def moments(value):
    return torch.stack([value, value.square()], dim=-1)


def depth_energy(rendered, alpha, target):
    # Sum_i w_i * (log(z_i) - log(z_target))^2. The renderer gives the first
    # two unnormalised moments. Opposite errors can never cancel each other.
    return (
        rendered[..., 1] - 2 * target * rendered[..., 0] + alpha * target.square()
    ).clamp_min(0)


def make_params(points):
    values = {
        "means": points[:, :3],
        "scales": points[:, 3:6].log(),
        "quats": points[:, 10:],
        "opacities": torch.logit(points[:, 9] * 0.15),
        "colors": torch.logit(points[:, 6:9].clamp(0.004, 0.996)),
    }
    return {name: torch.nn.Parameter(x.contiguous()) for name, x in values.items()}


def export(params):
    return (
        torch.cat(
            (
                params["means"],
                params["scales"].exp(),
                params["colors"].sigmoid(),
                params["opacities"].sigmoid()[:, None],
                F.normalize(params["quats"], dim=-1),
            ),
            dim=-1,
        )
        .detach()
        .cpu()
        .numpy()
    )


def prepare(root, idx):
    md = metadata(root, idx)
    folder = root / "stereo"
    record = json.loads((folder / (idx + ".json")).read_text())
    if (
        record["id"] != idx
        or record["depth"] != md["depth"]
        or record["points"] != digest(folder / (idx + ".npy"))
        or record["trust"] != digest(folder / (idx + "-trust.npy"))
        or record["builder"] != digest(Path(__file__).with_name("stereo_scene.py"))
    ):
        raise ValueError("Wrong depth sources")

    def gpu(a):
        return torch.as_tensor(a, device="cuda", dtype=torch.float32)

    rgb, k, e = read(root, idx)
    z = gpu(np.load(root / "maps" / (idx + ".npy")))
    trust = gpu(np.load(folder / (idx + "-trust.npy")))
    points = gpu(np.load(folder / (idx + ".npy")))
    return record, points, gpu(rgb) / 255, gpu(k), gpu(e), z, trust


def draw(params, k, e):
    from gsplat import rasterization

    z = (params["means"] @ e[2, :3] + e[2, 3]).clamp_min(0.03)
    features = torch.cat([params["colors"].sigmoid(), moments(z.log())], dim=1)
    image, a, meta = rasterization(
        params["means"],
        F.normalize(params["quats"], dim=-1),
        params["scales"].exp(),
        params["opacities"].sigmoid(),
        features,
        e[None],
        k[None],
        W,
        H,
        near_plane=0.03,
        far_plane=100,
        packed=False,
        render_mode="RGB",
    )
    return image[0], a[0, :, :, 0], meta


def supervision(z, trust):
    def resize(v):
        return F.interpolate(
            v[None, None], size=(H, W), mode="bilinear", align_corners=False
        )[0, 0]

    return resize(z).log(), resize(trust)


def da3_points(root, idx, device):
    """Use exactly the original PLY (before training or compression)."""
    from plyfile import PlyData

    seed = root / "free-training" / idx / "dataset/init.ply"
    checksum = digest(seed)
    if checksum != json.loads((root / "free-sha256.json").read_text())[idx]["init.ply"]:
        raise ValueError("DA3 initialization changed")
    vertices = PlyData.read(seed)["vertex"]

    def values(prefix, n):
        return torch.as_tensor(
            np.column_stack([vertices[prefix + str(j)] for j in range(n)]),
            device=device,
        )

    xyz = torch.as_tensor(np.column_stack([vertices[c] for c in "xyz"]), device=device)
    opacity = torch.as_tensor(vertices["opacity"].copy(), device=device).sigmoid()
    result = torch.cat(
        (
            xyz,
            values("scale_", 3).exp(),
            0.5 + 0.28209479177 * values("f_dc_", 3),
            opacity[:, None],
            values("rot_", 4),
        ),
        1,
    )
    return result, checksum


def train(root, idx, mode, strategy=None, *, source=prepare):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    record, points, images, k, e, z, trust = source(root, idx)
    if strategy is not None and not hasattr(strategy, "register"):
        z, trust = strategy.start(images, k, e, z, trust)
    if mode in ("joint", "jointphoto") or strategy is not None:
        points, checksum = da3_points(root, idx, points.device)
        record = {**record, "points": checksum, "count": len(points)}
        if strategy is not None and hasattr(strategy, "register"):
            points, z, trust = strategy.register(points, images, k, e, z, trust)
    params = make_params(points)
    optim = {
        name: torch.optim.Adam([p], lr=RATES[name], eps=1e-12, fused=True)
        for name, p in params.items()
    }
    stats = {key: points.new_zeros(len(points)) for key in ("mass", "views")}
    batch = np.concatenate(
        [rng.permutation(len(images)) for _ in range((STEPS + 159) // 160)]
    )[:STEPS]
    removed = added = 0
    history = []
    track = points.new_zeros(3)
    for step, frame in enumerate(batch, 1):
        i = int(frame)
        for key, o in optim.items():
            o.zero_grad(set_to_none=True)
            decay = 0.06 if key == "means" else 0.45
            o.param_groups[0]["lr"] = RATES[key] * decay ** (step / STEPS)
        rendered, alpha, aux = draw(params, k[i], e[i])
        if step <= 960:
            aux["means2d"].retain_grad()
        rgb = rendered[..., :3]
        photo = 0.8 * (rgb - images[i]).abs().mean() + 0.2 * ssim_loss(rgb, images[i])
        empty = (1 - alpha).mean()
        target, confidence = supervision(z[i], trust[i])
        sq = depth_energy(rendered[..., 3:5], alpha, target)
        # Charge a bounded cost to an empty ray. Otherwise deleting the scene
        # would have zero energy. The square root limits isolated bad targets.
        anchor = (
            confidence * ((sq + 0.04 * (1 - alpha).clamp_min(0) + 1e-5).sqrt())
        ).mean()
        loss = photo + 0.14 * empty
        if mode in ("anchored", "joint") or strategy is not None:
            loss = loss + 1.5 * anchor
        loss.backward()
        with torch.no_grad():
            track += torch.stack([photo, empty, anchor])
            if step <= 960:
                stats["mass"] += aux["means2d"].grad[0].norm(dim=1)
                stats["views"] += (aux["radii"][0] > 0).all(dim=1)
                if strategy is not None:
                    strategy.observe(i, rendered, alpha)
        for o in optim.values():
            o.step()
        if step in (240, 480, 720, 960):
            if strategy is not None:
                added += strategy.grow(step, params, optim, stats)
            pruned, grown = refine(params, optim, stats)
            removed += pruned
            added += grown
        if step % 240 == 0:
            current = (track / 240).tolist()
            if not np.isfinite(current).all():
                raise ValueError("Invalid training loss")
            history.append([step, *current])
            print(
                idx,
                mode,
                step,
                len(params["means"]),
                np.round(current, 5),
                round(perf_counter() - start, 2),
            )
            track.zero_()
    points = export(params)
    elapsed = perf_counter() - start
    if (
        not np.isfinite(points).all()
        or len(points) != record["count"] + added - removed
    ):
        raise ValueError("Invalid optimized points")
    dest = root / (mode + str(STEPS))
    dest.mkdir(exist_ok=True)
    path = dest / (idx + ".npy")
    np.save(path, points)
    info = {
        "id": idx,
        "mode": mode,
        "steps": STEPS,
        "seconds": {**record["seconds"], "fit": elapsed},
        "points": digest(path),
        "count": len(points),
        "seed": record["points"],
        "views": len(set(batch)),
        "min_views": int(np.bincount(batch).min()),
        "added": added,
        "removed": removed,
        "peak_mb": torch.cuda.max_memory_allocated() / 1e6,
        "history": history,
        "trainer": digest(Path(__file__)),
        "helpers": digest(Path(__file__).with_name("surfel_fit.py")),
    }
    if strategy is not None:
        info["strategy"] = strategy.report()
    if "provider" in record:
        info["provider"] = record["provider"]
    (dest / (idx + ".json")).write_text(json.dumps(info))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument(
        "modes", nargs="+", choices=["anchored", "appearance", "joint", "jointphoto"]
    )
    args = cli.parse_args()
    from gsplat.cuda._backend import _C

    if _C is None:
        raise ValueError("Requires CUDA gsplat")
    cv.setNumThreads(1)
    for mode in args.modes:
        for idx in sorted(json.loads((args.root / "free-sha256.json").read_text())):
            train(args.root, idx, mode)
