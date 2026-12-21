"""One global Pi3X prediction from a movie. No camera, lens, gravity or depth input."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F

from . import posed_pi, surface_bundle, tangent_seed
from .cloud import pack
from .motion_depth import resize
from .pi_capture import WORKER as BASE
from .rgb_odometry import unscale
from .rgb_pipeline import decode
from .stereo_fit import train
from .stereo_views import H, W, digest
from .video_track import clock

TAG = "filmPi"
WORKER = (*BASE, "rgb_odometry.py", "film_pi.py")
COUNT = 160


def restore_axes(points, e, turns):
    """Undo an image-space quarter-turn in both camera rays and camera basis."""
    r = e.new_tensor([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    r = torch.linalg.matrix_power(r, turns % 4)
    restored = e.clone()
    restored[:, :3] = r.T @ e[:, :3]
    local = torch.rot90(points, -turns, (1, 2)) @ r
    return local, restored


def forward(net, frames):
    disabled = torch.zeros((1, len(frames)), device=frames.device, dtype=torch.bool)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return net(
            imgs=frames[None],
            with_prior=False,
            mask_add_ray=disabled,
            mask_add_depth=disabled,
            mask_add_pose=disabled,
        )


@torch.inference_mode()
def predict(net, images):
    from pi3.utils.geometry import recover_intrinsic_from_rays_d

    small = F.interpolate(images.permute(0, 3, 1, 2), size=posed_pi.SIZE, mode="area")
    # Some MP4 exports lack an orientation tag. Use 12 RGB frames to score
    # rotations by model confidence. Never read a recorded camera trajectory.
    probe = small[
        torch.linspace(0, len(small) - 1, 12, device=images.device).round().long()
    ]
    scores = torch.stack(
        [
            forward(net, torch.rot90(probe, t, (-2, -1)))["conf"]
            .float()
            .sigmoid()
            .mean()
            for t in range(4)
        ]
    )
    turns = int(scores.argmax())
    result = forward(net, torch.rot90(small, turns, (-2, -1)))
    e, scales = unscale(result["camera_poses"][0].float())
    if (scales - 1).abs().max() > 1e-4:
        raise ValueError("Non-rigid single-pass cameras")
    local, e = restore_axes(result["local_points"][0].float(), e, turns)
    k = recover_intrinsic_from_rays_d(local)
    k[:, :2, 2] += 0.5
    k[:, 0] *= W / posed_pi.SIZE[1]
    k[:, 1] *= H / posed_pi.SIZE[0]
    z = local[..., 2].contiguous()
    if not (
        torch.isfinite(k).all()
        and torch.isfinite(z).all()
        and z.min() > 0
        and (k[:, [0, 1], [0, 1]] > 0).all()
    ):
        raise ValueError("Invalid depth or intrinsics")
    factor = 2 / z.median()
    e[:, :3, 3] *= factor
    return (
        k,
        e,
        z * factor,
        {"turns": turns, "scores": scores.tolist(), "factor": float(factor)},
    )


def run(net, movie, root, *, variant=None):
    tag = TAG if variant is None else variant.TAG
    files = WORKER if variant is None else (*WORKER, *variant.FILES)
    dst = root / tag / movie.stem
    if dst.exists():
        raise FileExistsError(dst)
    dst.parent.mkdir(exist_ok=True, parents=True)
    sha = digest(movie)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    rgb, ids, n = decode(movie, COUNT)
    images = torch.as_tensor(rgb, device="cuda", dtype=torch.float32) / 255
    decoded = clock()
    k, e, z, details = predict(net, images)
    # Leave inference mode before these constants enter the gradient-based renderer.
    k, e, z = (x.clone() for x in (k, e, z))
    inferred = clock()
    initial = {"k0": k.clone(), "e0": e.clone(), "z0": z.clone()}
    if variant is not None:
        k, e, z, details["adapt"] = variant.fit(images, k, e, z)
    adapted = clock()
    torch.set_float32_matmul_precision("high")
    graph = surface_bundle.graph(k, e, resize(z, (48, 64)))[0]
    points, target, trust, stats = tangent_seed.seed(images, k, e, z, graph)
    seeded = clock()
    peak = torch.cuda.max_memory_allocated() / 1e6
    times = {
        "decode": decoded - start,
        "model": inferred - decoded,
        "adapt": adapted - inferred,
        "seed": seeded - adapted,
    }
    print("GLOBAL", movie.stem, details["turns"], times, peak, flush=True)

    def source(root, idx):
        return (
            {"seconds": times, "count": len(points), "points": tag},
            points,
            images,
            k,
            e,
            target,
            trust,
        )

    with TemporaryDirectory(prefix=".build-", dir=dst.parent) as temp:
        tmp = Path(temp)
        train(tmp, "rgb", "anchored", source=source)
        folder = tmp / "anchored1200"
        fit = json.loads((folder / "rgb.json").read_text())
        if (
            fit["views"] != COUNT
            or fit["steps"] != 1200
            or digest(folder / "rgb.npy") != fit["points"]
        ):
            raise ValueError("Incomplete fit")
        result = np.load(folder / "rgb.npy")
        trained = clock()
        pack(result, tmp / "scene.spz")
        end = clock()
        times.update(fit=trained - seeded, export=end - trained)
        np.savez(
            tmp / "prediction.npz",
            ids=ids,
            planes=graph.cpu().numpy(),
            **{
                key: x.cpu().numpy()
                for key, x in dict(k=k, e=e, z=z, **initial).items()
            },
        )
        (tmp / "fit.json").write_bytes((folder / "rgb.json").read_bytes())
        rec = {
            "tag": tag,
            "A": movie.stem,
            "frames": n,
            "movie": sha,
            "pixels": hashlib.sha256(rgb).hexdigest(),
            "model": details,
            "seed": stats,
            "count": len(result),
            "seconds": times,
            "total": end - start,
            "peak_mb": max(peak, fit["peak_mb"]),
            "asset": digest(tmp / "scene.spz"),
            "size": (tmp / "scene.spz").stat().st_size,
            "prediction": digest(tmp / "prediction.npz"),
            "code": {f: digest(Path(__file__).with_name(f)) for f in files},
            "revision": posed_pi.REVISION,
            "checkpoint": posed_pi.WEIGHTS,
        }
        (tmp / "times.json").write_text(json.dumps(rec, indent=2, allow_nan=False))
        tmp.rename(dst)
        print("COMPLETE", movie.stem, rec["total"], rec["size"], flush=True)


def main(variant=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("rooms", nargs="+")
    args = cli.parse_args()
    cv.setNumThreads(1)
    net = posed_pi.load(args.weights)
    for a in args.rooms:
        if not a.isdigit():
            raise ValueError("Invalid A ID")
        run(net, args.root / "movies" / (a + ".mp4"), args.root, variant=variant)


if __name__ == "__main__":
    main()
