"""Two paired 3DGS builds per movie. Only the motion branch may learn from the map."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import rgb_large
from .capture_pair import FILES, WIDTH, Conditioned
from .cloud import pack
from .motion_depth import crossing, learn, observations
from .motion_maps import SOURCES
from .rgb_pipeline import decode
from .stereo_fit import train
from .stereo_scene import seed
from .stereo_views import digest
from .video_track import clock

WORKER = (*FILES, *SOURCES, "motion_scene.py", "motion_depth.py")
TAGS = ("motionPrior", "motionFit")


def run(net, movie, root, tag):
    dst = root / tag / movie.stem
    if dst.exists() or tag not in TAGS:
        raise ValueError(f"Unknown variant or occupied destination {dst}")
    tmp = dst.with_name(".pending-" + movie.stem)
    tmp.mkdir(parents=True, exist_ok=False)
    src = root / "motion" / movie.stem
    rec = json.loads((src / "times.json").read_text())
    if rec["movie"] != digest(movie) or rec["maps"] != digest(src / "motion.npz"):
        raise ValueError("Invalid input map")
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    with np.load(src / "motion.npz") as file:
        maps = {key: file[key] for key in file.files}
    rgb, ids, count = decode(movie, 80)
    if (
        count != rec["frames"]
        or not np.array_equal(ids, maps["ids"])
        or hashlib.sha256(rgb).hexdigest() != rec["pixels"]
    ):
        raise ValueError("Frame selection changed")
    travel = float(crossing(maps["key_e"], maps["disp"]).max())
    fallback = tag == TAGS[1] and travel > 1
    decoded = clock()
    model = (
        net
        if fallback
        else Conditioned(net, np.repeat(maps["k"][None], len(ids), 0), maps["e"])
    )
    images, k, e, z = rgb_large.infer(model, rgb, WIDTH)
    inferred = clock()
    stats = None
    units = None if fallback else model.factor
    if tag == TAGS[1] and not fallback:
        target, confidence = observations(maps, units, k, e)
        z, stats = learn(z, target, confidence)
        del target, confidence
    corrected = clock()
    torch.manual_seed(42)
    points, trust = seed(images, k, e, z)
    prepared = clock()
    peak = torch.cuda.max_memory_allocated() / 1e6
    times = {
        "track": rec["track"],
        "decode": decoded - start,
        "model": inferred - decoded,
        "learn": corrected - inferred,
        "seed": prepared - corrected,
    }

    def source(root, idx):
        batch = tuple(torch.cat([v, v]) for v in (images, k, e, z, trust))
        return {"seconds": times, "count": len(points), "points": tag}, points, *batch

    train(tmp, "rgb", "anchored", source=source)
    fit = tmp / "anchored1200"
    record = json.loads((fit / "rgb.json").read_text())
    if (
        record["views"] != 160
        or record["steps"] != 1200
        or digest(fit / "rgb.npy") != record["points"]
    ):
        raise ValueError("Incomplete fit")
    result = np.load(fit / "rgb.npy")
    trained = clock()
    pack(result, tmp / "scene.spz")
    np.savez(tmp / "prediction.npz", ids=ids, k=k.cpu().numpy(), e=e.cpu().numpy())
    (tmp / "fit.json").write_bytes((fit / "rgb.json").read_bytes())
    end = clock()
    times.update(fit=trained - prepared, export=end - trained)
    report = {
        "A": movie.stem,
        "movie": rec["movie"],
        "tag": tag,
        "track": digest(src / "times.json"),
        "code": {f: digest(Path(__file__).with_name(f)) for f in WORKER},
        "seconds": times,
        "total": sum(times.values()),
        "peak_mb": max(rec["peak_mb"], peak, record["peak_mb"]),
        "steps": record["steps"],
        "count": len(result),
        "size": (tmp / "scene.spz").stat().st_size,
        "asset": digest(tmp / "scene.spz"),
        "prediction": digest(tmp / "prediction.npz"),
        "units": units,
        "travel": travel,
        "fallback": fallback,
        "fit": stats,
        "checkpoint": rgb_large.SHA,
        "width": WIDTH,
    }
    (tmp / "times.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    tmp.rename(dst)
    print(
        "FIT",
        movie.stem,
        tag,
        round(travel, 2),
        round(report["total"], 2),
        stats,
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("movies", type=Path, nargs="+")
    cli.add_argument("--tags", nargs="+", choices=TAGS, default=TAGS)
    args = cli.parse_args()
    cv.setNumThreads(1)
    torch.set_float32_matmul_precision("high")
    net = rgb_large.load(args.weights)
    for movie in args.movies:
        for tag in args.tags:
            run(net, movie, args.root, tag)
