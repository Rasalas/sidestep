"""Pi3X-posed A cameras, with the same 160-view seed, fitting budget and SPZ as tangent160."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
import torch

from . import posed_pi, surface_bundle, tangent_seed
from .cloud import pack
from .motion_depth import resize
from .pi_upright import Upright, gravity
from .stereo_fit import train
from .stereo_views import digest
from .video_track import clock

TAG = "piSurface"
WIDTH = posed_pi.SIZE[1]
WORKER = (
    *posed_pi.FILES,
    "pi_upright.py",
    "stereo_fit.py",
    "stereo_scene.py",
    "surfel_fit.py",
    "cloud.py",
    "motion_depth.py",
    "video_track.py",
    "fixed_flow.py",
    "surface_bundle.py",
    "tangent_seed.py",
    "pi_capture.py",
)


def run(net, movie, session, root):
    dst = root / TAG / movie.stem
    if dst.exists():
        raise FileExistsError(dst)
    dst.parent.mkdir(exist_ok=True, parents=True)
    frames = session / "frames.json"
    cameras = session / "cameras.npz"
    meta = json.loads(frames.read_text())
    if set(meta) != {"count", "movie", "valid"} or digest(movie) != meta["movie"]:
        raise ValueError("Unexpected capture")
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    rgb, lens, pose, ids = posed_pi.input_frames(movie, session)
    with np.load(cameras) as data:
        turns = gravity(data["e"])
    decoded = clock()
    raw, _, scale, _ = posed_pi.predict(Upright(net, turns), rgb, lens, pose, ids)
    inferred = clock()
    torch.set_float32_matmul_precision("high")
    images, k, e, z = [
        torch.as_tensor(x, device="cuda", dtype=torch.float32)
        for x in (rgb, lens, pose, raw)
    ]
    images = images / 255
    factor = 2 / z.median()
    e[:, :3, 3] *= factor
    fitted = z * factor
    stats = {
        "turns": turns,
        "views": len(k),
        "raw_sha": hashlib.sha256(np.ascontiguousarray(raw)).hexdigest(),
    }
    torch.manual_seed(42)
    graph = surface_bundle.graph(k, e, resize(fitted, (48, 64)))[0]
    points, depth, trust, details = tangent_seed.seed(images, k, e, fitted, graph)
    stats.update(details)
    stats["min_trust"] = float(trust.mean((1, 2)).min())
    seeded = clock()
    peak = torch.cuda.max_memory_allocated() / 1e6
    times = {
        "decode": decoded - start,
        "model": inferred - decoded,
        "seed": seeded - inferred,
    }
    print("SEED", movie.stem, stats, times, flush=True)

    def source(root, idx):
        # Same aggregate supervision budget as 80 maps with doubled trust.
        return (
            {"seconds": times, "count": len(points), "points": TAG},
            points,
            images,
            k,
            e,
            depth,
            trust,
        )

    with TemporaryDirectory(prefix=".build-", dir=dst.parent) as temp:
        tmp = Path(temp)
        train(tmp, "rgb", "anchored", source=source)
        folder = tmp / "anchored1200"
        record = json.loads((folder / "rgb.json").read_text())
        if (
            record["views"] != 160
            or record["steps"] != 1200
            or digest(folder / "rgb.npy") != record["points"]
        ):
            raise ValueError("Incomplete fit")
        result = np.load(folder / "rgb.npy")
        trained = clock()
        pack(result, tmp / "scene.spz")
        np.savez(
            tmp / "prediction.npz",
            ids=ids,
            e=e.cpu().numpy(),
            k=k.cpu().numpy(),
            planes=graph.cpu().numpy(),
        )
        (tmp / "fit.json").write_bytes((folder / "rgb.json").read_bytes())
        end = clock()
        times.update(fit=trained - seeded, export=end - trained)
        rec = {
            "tag": TAG,
            "A": movie.stem,
            "movie": meta["movie"],
            "ids_source": digest(frames),
            "pixels": hashlib.sha256(rgb[:80]).hexdigest(),
            "extra_pixels": hashlib.sha256(rgb[80:]).hexdigest(),
            "capture": {
                "metadata": digest(cameras),
                "network_scale": scale,
                "units_per_meter": float(factor),
            },
            "slots": record["views"],
            "steps": record["steps"],
            "count": len(result),
            "seconds": times,
            "total": end - start,
            "peak_mb": max(peak, record["peak_mb"]),
            "asset": digest(tmp / "scene.spz"),
            "size": (tmp / "scene.spz").stat().st_size,
            "prediction": digest(tmp / "prediction.npz"),
            "fit": stats,
            "code": {f: digest(Path(__file__).with_name(f)) for f in WORKER},
            "checkpoint": posed_pi.WEIGHTS,
            "revision": posed_pi.REVISION,
            "width": WIDTH,
        }
        (tmp / "times.json").write_text(json.dumps(rec, indent=2, allow_nan=False))
        tmp.rename(dst)
        print("COMPLETE", movie.stem, rec["total"], rec["size"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "src", "out"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    cv.setNumThreads(1)
    torch.manual_seed(42)
    model = posed_pi.load(args.weights)
    for a in posed_pi.GATE:
        run(
            model,
            args.src / "movies" / (a + ".mp4"),
            args.src / "capture" / a,
            args.out,
        )
