"""Evaluate additional keyframe RGBs from A. These images influenced tracking, but not the original 3DGS colour loss."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .cloud import unpack
from .stereo_views import H, W, digest
from .surfel_fit import ssim_loss


def partition(keys, ids):
    if any(v.ndim != 1 or len(v) < 1 or (np.diff(v) <= 0).any() for v in (keys, ids)):
        raise ValueError("Invalid timeline")
    extra = np.flatnonzero(~np.isin(keys, ids))
    audit = np.arange(len(extra)) % 4 == 0
    return extra[~audit], extra[audit]


def read_frames(movie, ids):
    if not len(ids) or ids[0] < 0 or (np.diff(ids) <= 0).any():
        raise ValueError("Invalid RGB frame request")
    cap = cv.VideoCapture(str(movie))
    result = np.empty((len(ids), H, W, 3), np.uint8)
    try:
        index = 0
        for slot, selected in enumerate(ids):
            while index <= selected:
                if not cap.grab():
                    raise ValueError("Truncated MP4")
                index += 1
            ok, bgr = cap.retrieve()
            if not ok:
                raise ValueError("Missing MP4 image")
            result[slot] = cv.resize(
                cv.cvtColor(bgr, cv.COLOR_BGR2RGB), (W, H), interpolation=cv.INTER_AREA
            )
    finally:
        cap.release()
    return result


def cameras(maps, idx, units):
    pose = maps["key_e"][idx].copy()
    pose[:, :3, 3] *= units
    lens = np.repeat(maps["k"][None], len(idx), axis=0)
    return tuple(
        torch.as_tensor(elem, device="cuda", dtype=torch.float32)
        for elem in (lens, pose)
    )


@torch.no_grad()
def measure(folder, record, maps, audit, photos):
    from gsplat import rasterization

    if digest(folder / "scene.spz") != record["asset"]:
        raise ValueError("Different SPZ asset")
    pts = torch.as_tensor(
        unpack(folder / "scene.spz"), device="cuda", dtype=torch.float32
    )
    xyz, scales, colors, opacity, quat = [
        v.contiguous() for v in pts.split((3, 3, 3, 1, 4), dim=1)
    ]
    k, e = cameras(maps, audit, record["units"])
    vals = []
    for i, photo in enumerate(photos):
        image, a, _ = rasterization(
            xyz,
            quat,
            scales,
            opacity[:, 0],
            colors,
            e[i : i + 1],
            k[i : i + 1],
            W,
            H,
            near_plane=0.03,
            far_plane=100,
            packed=False,
        )
        error = (photo - image[0]).abs().mean()
        structural = ssim_loss(photo, image[0])
        vals.append(
            torch.stack(
                [
                    error,
                    1 - structural,
                    (a < 0.5).float().mean(),
                    0.8 * error + 0.2 * structural,
                ]
            )
        )
    return torch.stack(vals).cpu().numpy()


def evaluate(root, out, movie, tags):
    a = movie.stem
    src = root / "motion" / a
    rec = json.loads((src / "times.json").read_text())
    if digest(movie) != rec["movie"] or digest(src / "motion.npz") != rec["maps"]:
        raise ValueError("Invalid motion record")
    with np.load(src / "motion.npz") as data:
        maps = {key: data[key] for key in ("keys", "ids", "key_e", "k")}
    train, audit = partition(maps["keys"], maps["ids"])
    chosen = maps["keys"][audit]
    result = {
        "A": a,
        "movie": rec["movie"],
        "code": digest(Path(__file__)),
        "train": maps["keys"][train].tolist(),
        "audit": chosen.tolist(),
        "models": {},
    }
    photos = (
        torch.tensor(read_frames(movie, chosen), device="cuda", dtype=torch.float32)
        / 255
    )
    for tag in tags:
        folder = root / tag / a
        info = json.loads((folder / "times.json").read_text())
        if info["movie"] != rec["movie"] or info["track"] != digest(src / "times.json"):
            raise ValueError("Changed source or tracker")
        if info["fallback"]:
            print("FALLBACK", a, flush=True)
            result["models"] = {}
            break
        scores = measure(folder, info, maps, audit, photos)
        result["models"][tag] = {"asset": info["asset"], "scores": scores.tolist()}
        print("CHECK", a, tag, scores.mean(0).round(5), flush=True)
    out.mkdir(exist_ok=True, parents=True)
    (out / (a + ".json")).write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("movies", nargs="+", type=Path)
    cli.add_argument("--tags", nargs="+", default=("motionFit", "motionPrior", "shape"))
    opt = cli.parse_args()
    cv.setNumThreads(1)
    for movie in opt.movies:
        evaluate(opt.root, opt.out, movie, opt.tags)
