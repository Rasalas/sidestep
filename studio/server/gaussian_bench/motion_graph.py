"""Camera graph for shared RGB frames from differently scaled reconstruction windows.

Pose convention is world to camera. Relative constraints are invariant to a
window's arbitrary origin, orientation and units. No reference data here.
"""

import numpy as np
from scipy.linalg import solve
from scipy.spatial.transform import Rotation


def layout(anchors):
    """Cover 80 ordered source frames in five overlapping 24-frame clips."""
    a = np.asarray(anchors)
    if (
        a.shape != (80,)
        or a[0] != 0
        or not np.issubdtype(a.dtype, np.integer)
        or (np.diff(a) <= 0).any()
    ):
        raise ValueError("Expected 80 monotonically increasing movie indices")
    mid = a[:-1] + np.diff(a) // 2
    frames = np.union1d(a, mid)
    slots = np.searchsorted(frames, a)
    windows = [slots] + [
        np.arange(slots[j], slots[j + 23] + 1) for j in range(0, 57, 14)
    ]
    return frames, windows


def difference_fit(n, i, j, delta, weight):
    """Weighted graph least squares x[j]-x[i] ≈ delta, x[0] fixed to zero."""
    if len(i) == 0 or not np.isfinite(weight).all() or np.min(weight) <= 0:
        raise ValueError("Invalid graph weight")
    h = np.zeros((n, n))
    rhs = np.zeros((n, delta.shape[1]))
    for p, q, sign in [(i, j, -1), (j, i, 1)]:
        np.add.at(h, (p, p), weight)
        np.add.at(h, (p, q), -weight)
        np.add.at(rhs, p, sign * weight[:, None] * delta)
    rhs[1:] = solve(h[1:, 1:], rhs[1:], assume_a="pos")
    rhs[0] = 0
    return rhs


def common_units(groups, depth):
    """Solve log-scale offsets via shared rays, including clip-to-clip overlaps."""
    if len(groups) != len(depth) or len(groups) < 2:
        raise ValueError("Missing depth group")
    pairs = []
    for a, ids in enumerate(groups):
        for b in range(a + 1, len(groups)):
            overlap, x, y = np.intersect1d(ids, groups[b], return_indices=True)
            if not len(overlap):
                continue
            za, zb = depth[a][x], depth[b][y]
            if not np.all(np.isfinite(za) & np.isfinite(zb) & (za > 0) & (zb > 0)):
                raise ValueError("Nonpositive or nonfinite overlapping depths")
            ratios = np.median(np.log(za / zb).reshape(len(x), -1), axis=1)
            pairs.extend((a, b, r) for r in ratios)
    i, j, y = np.asarray(pairs).T
    i, j = i.astype(int), j.astype(int)
    weights = np.ones(len(y))
    for _ in range(6):
        result = difference_fit(len(groups), i, j, y[:, None], weights)[:, 0]
        weights = 1 / (1 + ((result[j] - result[i] - y) / 0.04) ** 2)
    return np.exp(result)


def candidates(poses):
    """Temporal edges and plausible revisits. Never drop a temporal vertex."""
    n = len(poses)
    center = np.linalg.inv(poses)[:, :3, 3]
    axes = poses[:, 2, :3]
    cost = np.linalg.norm(center[:, None] - center[None, :], axis=2) + np.sqrt(
        np.maximum(0, 2 - 2 * (axes @ axes.T))
    )
    gap = np.abs(np.arange(n)[:, None] - np.arange(n))
    nearest = np.argsort(np.where(gap > 4, cost, np.inf), axis=1)[:, : min(6, n)]
    keep = (gap <= 4) | (gap == 8)
    keep[np.arange(n)[:, None], nearest] = True
    return np.nonzero(np.triu(keep | keep.T, k=1))


def constraints(ids, pose, factor, edges, agreement):
    """Map j in camera i's local frame, carrying translation in common units."""
    i, j = edges
    rot = pose[:, :3, :3].astype(float)
    center = np.linalg.inv(pose.astype(float))[:, :3, 3] * factor
    rel = rot[i] @ rot[j].transpose(0, 2, 1)
    move = np.einsum("nij,nj->ni", rot[i], center[j] - center[i])
    # Adjacent edges maintain connectivity even in regions without texture.
    # A distant pair must have positive symmetric RGB+depth evidence.
    score = np.asarray(agreement, dtype=float)
    if (
        score.shape != i.shape
        or not np.isfinite(score).all()
        or np.any((score < 0) | (score > 1))
    ):
        raise ValueError("Invalid edge evidence")
    weight = score**1.5 + np.where(j - i == 1, 0.002, 0.0)
    keep = weight > 0
    return tuple(value[keep] for value in (ids[i], ids[j], rel, move, weight))


def solve_poses(n, parts):
    """Synchronise rotations in SO(3), then solve positions from both endpoints."""
    i, j, rel, move, weights = [
        np.concatenate(values) for values in zip(*parts, strict=True)
    ]
    rel = Rotation.from_matrix(rel).as_matrix()
    # Initialise from the strongest shortest links so a failed global pass
    # cannot force an entire connected section of the movie upside down.
    rotations = [np.eye(3)]
    for k in range(n - 1):
        ids = np.flatnonzero((i == k) & (j == k + 1))
        if not len(ids):
            raise ValueError("Missing consecutive edge")
        rotations.append(rotations[-1] @ rel[ids[np.argmax(weights[ids])]])
    r = np.asarray(rotations)
    for angle in [30, 20, 12, 8, 5, 4, 3, 3, 3, 3]:
        residual = Rotation.from_matrix(
            (r[i] @ rel) @ r[j].transpose(0, 2, 1)
        ).as_rotvec()
        w = weights / (1 + np.sum(residual**2, axis=1) / np.deg2rad(angle) ** 2)
        update = difference_fit(n, i, j, residual, w)
        r = Rotation.from_rotvec(update).as_matrix() @ r
    axes = (r[i] + r[j] @ rel.transpose(0, 2, 1)) * 0.5
    displacement = np.einsum("nij,nj->ni", axes, move)
    trust = w
    for radius in [0.2, 0.1, 0.06, 0.04, 0.03, 0.03]:
        center = difference_fit(n, i, j, displacement, trust)
        error = np.linalg.norm(center[j] - center[i] - displacement, axis=1)
        trust = w / (1 + (error / radius) ** 2)
    poses = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    poses[:, :3, :3] = r.transpose(0, 2, 1)
    poses[:, :3, 3] = -np.einsum("nji,nj->ni", r, center)
    return poses
