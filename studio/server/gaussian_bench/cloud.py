"""Direct oriented Gaussian scene from native DA3 maps. A-only visibility pruning."""

import argparse
import gzip
import json
import struct
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from . import PAIRS


def subsample(points, count):
    """Uniform, repeatable thinning without replacement for a fixed point budget."""
    if not 0 < count <= len(points):
        raise ValueError("Invalid starting point budget")
    indices = np.random.default_rng(42).choice(len(points), count, replace=False)
    return points[np.sort(indices)]


def seed(data):
    """Use one sample per 3x3 cell, keeping a subpixel footprint in depth."""
    z, lens, pose, rgb, cf = (data[key] for key in ("z", "lens", "pose", "rgb", "cf"))
    _n, h, w = z.shape
    y, x = np.mgrid[1:h:3, 1:w:3]
    uv = np.c_[x.ravel() + 0.5, y.ravel() + 0.5, np.ones(x.size)]
    cloud = []
    transforms = (lens @ pose[:, :3]).astype("f")
    for i, extr in enumerate(pose):
        depth = z[i, y, x].ravel()
        # z is distance along camera Z, not Euclidean range.
        xyz = (
            ((uv @ np.linalg.inv(lens[i]).T) * depth[:, None] - extr[:3, 3])
            @ extr[:3, :3]
        ).astype("f")
        conf = cf[i, y, x].ravel()
        match = np.zeros(len(depth), np.int32)
        free = np.zeros_like(match)
        for j, q in enumerate(transforms):
            if i == j:
                continue
            u, v, d = (xyz @ q[:, :3].T + q[:, 3]).T
            u = u / d.clip(1e-6)
            v = v / d.clip(1e-6)
            ix = np.flatnonzero((d > 0) & (u >= 0) & (v >= 0) & (u < w) & (v < h))
            other = z[j, v[ix].astype(int), u[ix].astype(int)]
            ratio = d[ix] / other
            match[ix] += abs(ratio - 1) < 0.04
            free[ix] += ratio < 0.92
        # Other cameras looking at nearer objects have no vote on this ray.
        keep = (free <= match) & ((match > 0) | (conf >= np.quantile(conf, 0.2)))
        scale = (
            depth[:, None]
            * (3 / np.array([lens[i, 0, 0], lens[i, 1, 1], lens[i, 0, 0]]))
            * np.array([0.82, 0.82, 0.32])
        )
        quat = np.roll(Rotation.from_matrix(extr[:3, :3].T).as_quat(), 1)
        alpha = np.where(match > 0, 0.81, 0.68)
        cloud.append(
            np.column_stack(
                (
                    xyz,
                    scale,
                    rgb[i, y, x].reshape(-1, 3) / 255,
                    alpha,
                    np.broadcast_to(quat, (len(xyz), 4)),
                )
            )[keep].astype("f")
        )
    points = np.concatenate(cloud)
    if "point_budget" in data:
        return subsample(points, int(data["point_budget"]))
    return points


def pack(points, file):
    """Scene format in memory: XYZ,sigmaXYZ,RGB,alpha,quaternion WXYZ."""
    if (
        points.ndim != 2
        or points.shape[1] != 14
        or not len(points)
        or not np.isfinite(points).all()
        or np.any(points[:, 3:6] <= 0)
    ):
        raise ValueError("Invalid splats")
    bits = 14
    while bits > 0 and abs(points[:, :3]).max() * (1 << bits) > 8388607:
        bits -= 1
    if abs(points[:, :3]).max() * (1 << bits) > 8388607:
        raise ValueError("Outside SPZ range")
    raw = np.empty((len(points), 32), np.uint8)
    raw[:, :24] = np.ascontiguousarray(points[:, :6], dtype="<f4").view(np.uint8)
    raw[:, 24:28] = np.rint(points[:, 6:10] * 255).clip(0, 255)
    raw[:, 28:] = np.rint(points[:, 10:] * 128 + 128).clip(0, 255)
    script = Path(__file__).resolve().parents[1] / "spz.mjs"
    data = subprocess.run(
        ["node", str(script), str(bits)],
        input=raw.tobytes(),
        capture_output=True,
        check=True,
    )
    file.write_bytes(data.stdout)


def unpack(file):
    """Read back the actual gzipped SPZ v2 asset. Only SH degree zero."""
    raw = gzip.decompress(file.read_bytes())
    magic, version, n, degree, bits, flags, _ = struct.unpack_from("<4sIIBBBB", raw)
    if (
        magic != b"NGSP"
        or version != 2
        or not n
        or degree != 0
        or bits > 23
        or flags & ~1
        or len(raw) != 16 + 19 * n
    ):
        raise ValueError("Expected unextended SPZ v2, SH0")
    pos = np.frombuffer(raw, "B", 9 * n, 16).reshape(n, 3, 3).astype(np.int32)
    xyz = (pos @ np.array([1, 256, 65536], np.int32)) << 8 >> 8
    alpha = np.frombuffer(raw, "B", n, 16 + 9 * n) / 255
    color = np.frombuffer(raw, "B", 3 * n, 16 + 10 * n).reshape(n, 3)
    rgb = ((color / 255 - 0.5) * (0.28209479177 / 0.15) + 0.5).clip(0, 1)
    scale = np.exp(np.frombuffer(raw, "B", 3 * n, 16 + 13 * n).reshape(n, 3) / 16 - 10)
    r = np.frombuffer(raw, "B", 3 * n, 16 + 16 * n).reshape(n, 3) / 127.5 - 1
    quat = np.column_stack((np.sqrt((1 - (r * r).sum(1)).clip(0)), r))
    quat /= np.linalg.norm(quat, axis=1)[:, None]
    return np.column_stack((xyz / (1 << bits), scale, rgb, alpha, quat)).astype("f")


def save(dst, points, seconds, start):
    pack(points, dst / "scene.spz")
    seconds["export"] = perf_counter() - start
    stats = {
        "seconds": seconds,
        "total": sum(seconds.values()),
        "count": len(points),
        "size": (dst / "scene.spz").stat().st_size,
    }
    (dst / "times.json").write_text(json.dumps(stats, indent=2))
    print(dst, stats, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dense", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    for idx, _ in PAIRS:
        dst = args.out / idx
        dst.mkdir(parents=True, exist_ok=False)
        with np.load(args.dense / (idx + ".npz")) as f:
            data = dict(f)
        if str(data["idx"]) != idx:
            raise ValueError("Wrong A")
        start = perf_counter()
        points = seed(data)
        elapsed = perf_counter() - start
        save(
            dst,
            points,
            {"infer": float(data["seconds"]), "seed": elapsed},
            perf_counter(),
        )


if __name__ == "__main__":
    main()
