"""Light SPZ for weak GPUs (Quest, phones): a 150k-splat sample of the full scene."""
import sys
from pathlib import Path

import numpy as np

from gaussian_bench.cloud import pack, unpack

LIGHT = 150_000


def thin(points, count=LIGHT):
    """Columns: XYZ, sigma XYZ, RGB, alpha, quaternion. Opacity-weighted random sample.
    Ranking by footprint kept the big streaky splats and lost ~5 dB PSNR; this matches the full scene."""
    if len(points) <= count:
        return points
    alpha = points[:, 9].astype(np.float64) + 1e-6
    keep = np.random.default_rng(42).choice(len(points), count, replace=False, p=alpha / alpha.sum())
    return points[np.sort(keep)]


def write(points, dst):
    tmp = dst.with_suffix(".tmp")
    pack(thin(points), tmp)
    tmp.replace(dst)


if __name__ == "__main__":
    write(unpack(Path(sys.argv[1])), Path(sys.argv[2]))
